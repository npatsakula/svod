// Host runner for the native Ascend C Cube reference (cube_matmul.cpp).
//
// Loads the standalone fatbin through aclrtBinaryLoadFromFile and launches it
// with the CANN-managed argument handles, the same direct route Svod uses
// (runtime/src/ascend/compile.rs, device/src/ascend/program.rs). No GE, aclnn
// or OPP is involved.
//
// Per shape it validates two input sets against an f64 host reference over the
// rounded inputs with a sentinel-filled output, replays them under stress
// against the first native result, writes raw outputs for numeric analysis, and times replay
// (launch + stream sync, no copy), enqueue-only, and every copy separately.
// By default GM has exactly the logical M/N/K extents and device-local padding
// is exercised. --host-pad-k retains the old host-zero-padded comparison mode.
// M/N tails use each tile's valid extents directly; neither the logical shape
// nor the GM output allocation is padded.

#include <acl/acl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#ifndef CUBE_TILE_M
#define CUBE_TILE_M 16
#endif
#ifndef CUBE_TILE_N
#define CUBE_TILE_N 16
#endif
#ifndef CUBE_TILE_K
#define CUBE_TILE_K 8
#endif
#ifndef CUBE_MMAD_K_DIV
#define CUBE_MMAD_K_DIV 1
#endif
#ifndef CUBE_B_BLOCKS_PER_REPEAT
#define CUBE_B_BLOCKS_PER_REPEAT 1
#endif
#ifndef CUBE_LD_STRIDE_UNIT_BLOCKS
#define CUBE_LD_STRIDE_UNIT_BLOCKS 0
#endif
#ifndef CUBE_INPUT_KIND
#define CUBE_INPUT_KIND 0
#endif

namespace {

using Storage = std::conditional_t<CUBE_INPUT_KIND == 0, float, uint16_t>;
constexpr size_t kElementBytes = sizeof(Storage);
constexpr uint32_t kTileM = CUBE_TILE_M;
constexpr uint32_t kTileN = CUBE_TILE_N;
constexpr uint32_t kTileK = CUBE_TILE_K;
constexpr uint32_t kFractalMn = 16;
// Every byte of the sentinel is 0xCD, so aclrtMemsetAsync can plant it and an
// unwritten element retains 0xCDCDCDCD (f32) or 0xCDCD (16-bit). The default
// test inputs are positive, so no correct default result is negative.
constexpr uint8_t kSentinelByte = 0xCD;
constexpr uint32_t kSentinelBits = 0xCDCDCDCDu;
constexpr uint32_t kInputSets = 2;

#define ACL_CHECK(call)                                                                  \
    do {                                                                                 \
        const aclError acl_error = (call);                                               \
        if (acl_error != ACL_SUCCESS) {                                                  \
            std::fprintf(stderr, "%s:%d: %s failed with ACL error %d\n", __FILE__,       \
                __LINE__, #call, static_cast<int>(acl_error));                           \
            return false;                                                                \
        }                                                                                \
    } while (false)

struct Shape {
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
};

struct Options {
    std::vector<Shape> shapes;
    std::string fatbin;
    std::string outDir = "out";
    int32_t deviceId = 0;
    int warmup = 5;
    int iters = 50;
    int stress = 20;
    bool hostPadK = false;
};

struct Stats {
    double min = 0.0;
    double median = 0.0;
    double mean = 0.0;
    double max = 0.0;
};

struct Numeric {
    size_t mismatches = 0;
    size_t sentinels = 0;
    double maxAbs = 0.0;
    double maxRel = 0.0;
    uint32_t maxUlp = 0;
};

using Clock = std::chrono::steady_clock;

Storage Encode(float value)
{
    if constexpr (CUBE_INPUT_KIND == 0) {
        return value;
    } else {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
        const uint32_t exponent = (bits >> 23) & 0xffu;
        const uint32_t mantissa = bits & 0x7fffffu;
        if constexpr (CUBE_INPUT_KIND == 2) {
            if (exponent == 0xffu) {
                return static_cast<Storage>(sign | 0x7f80u | (mantissa != 0 ? 0x0040u : 0));
            }
            const uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
            return static_cast<Storage>(rounded >> 16);
        } else {
            if (exponent == 0xffu) {
                return static_cast<Storage>(sign | 0x7c00u | (mantissa != 0 ? 0x0200u : 0));
            }
            int outputExponent = static_cast<int>(exponent) - 127 + 15;
            if (outputExponent >= 31) {
                return static_cast<Storage>(sign | 0x7c00u);
            }
            if (outputExponent <= 0) {
                if (outputExponent < -10) {
                    return static_cast<Storage>(sign);
                }
                const uint32_t significand = mantissa | 0x800000u;
                const uint32_t shift = static_cast<uint32_t>(14 - outputExponent);
                uint32_t rounded = significand >> shift;
                const uint32_t remainder = significand & ((1u << shift) - 1u);
                const uint32_t halfway = 1u << (shift - 1);
                rounded += remainder > halfway || (remainder == halfway && (rounded & 1u) != 0);
                return static_cast<Storage>(sign | rounded);
            }
            uint32_t rounded = (static_cast<uint32_t>(outputExponent) << 10) | (mantissa >> 13);
            const uint32_t remainder = mantissa & 0x1fffu;
            rounded += remainder > 0x1000u || (remainder == 0x1000u && (rounded & 1u) != 0);
            return static_cast<Storage>(sign | rounded);
        }
    }
}

float Decode(Storage value)
{
    if constexpr (CUBE_INPUT_KIND == 0) {
        return value;
    } else if constexpr (CUBE_INPUT_KIND == 2) {
        const uint32_t bits = static_cast<uint32_t>(value) << 16;
        float decoded = 0.0f;
        std::memcpy(&decoded, &bits, sizeof(decoded));
        return decoded;
    } else {
        const uint32_t bits = value;
        const uint32_t sign = bits & 0x8000u;
        const uint32_t exponent = (bits >> 10) & 0x1fu;
        const uint32_t mantissa = bits & 0x03ffu;
        float decoded = 0.0f;
        if (exponent == 0) {
            decoded = std::ldexp(static_cast<float>(mantissa), -24);
        } else if (exponent == 31) {
            decoded = mantissa == 0 ? std::numeric_limits<float>::infinity()
                                    : std::numeric_limits<float>::quiet_NaN();
        } else {
            decoded = std::ldexp(static_cast<float>(1024u + mantissa), static_cast<int>(exponent) - 25);
        }
        return sign == 0 ? decoded : -decoded;
    }
}

uint32_t StorageBits(Storage value)
{
    if constexpr (CUBE_INPUT_KIND == 0) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    } else {
        return value;
    }
}

double Micros(Clock::time_point start)
{
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

Stats Summarize(std::vector<double> samples)
{
    Stats stats;
    if (samples.empty()) {
        return stats;
    }
    std::sort(samples.begin(), samples.end());
    stats.min = samples.front();
    stats.max = samples.back();
    stats.median = samples.size() % 2 == 1 ? samples[samples.size() / 2]
                                            : (samples[samples.size() / 2 - 1] + samples[samples.size() / 2]) / 2;
    double sum = 0.0;
    for (double sample : samples) {
        sum += sample;
    }
    stats.mean = sum / static_cast<double>(samples.size());
    return stats;
}

template <typename Body>
std::vector<double> Sample(int iters, Body &&body, bool *ok)
{
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const Clock::time_point start = Clock::now();
        if (!body()) {
            *ok = false;
            return samples;
        }
        samples.push_back(Micros(start));
    }
    return samples;
}

std::string StatsLine(const Stats &stats)
{
    std::ostringstream out;
    out.precision(3);
    out << "min " << stats.min << " us, median " << stats.median << " us, mean " << stats.mean << " us, max "
        << stats.max << " us";
    return out.str();
}

bool ParseU32(const std::string &text, uint32_t *value)
{
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(text.c_str(), &end, 10);
    if (text.empty() || end == nullptr || *end != '\0' || parsed > UINT32_MAX) {
        return false;
    }
    *value = static_cast<uint32_t>(parsed);
    return true;
}

// `MxNxK` (also `*` or `X` as the separator).
bool ParseShape(const std::string &text, Shape *shape)
{
    uint32_t dims[3];
    size_t count = 0;
    size_t start = 0;
    for (size_t i = 0; i <= text.size(); ++i) {
        if (i == text.size() || text[i] == 'x' || text[i] == 'X' || text[i] == '*') {
            if (count >= 3 || !ParseU32(text.substr(start, i - start), &dims[count])) {
                return false;
            }
            ++count;
            start = i + 1;
        }
    }
    if (count != 3) {
        return false;
    }
    shape->m = dims[0];
    shape->n = dims[1];
    shape->k = dims[2];
    return true;
}

void PrintHelp(const char *argv0)
{
    std::printf(
        "usage: %s [options] [MxNxK ...]\n"
        "  MxNxK        C[M,N] = A[M,K] @ B[K,N]; positive M/N/K. f32/f16/bf16\n"
        "               is selected at build time with CUBE_INPUT_KIND=0/1/2.\n"
        "               Default suite when no shape is given:\n"
        "                 128x128x16 256x256x1 256x256x32 256x512x256 272x400x336 1024x768x512\n"
        "  -b FILE      fatbin (default: <runner dir>/../fatbin/cube_matmul/cube_matmul.o)\n"
        "  -o DIR       output directory for raw results and results.csv (default: out)\n"
        "  -d N         ACL device id (default 0)\n"
        "  -w N         warm-up launches before timing (default 5)\n"
        "  -i N         timed iterations per measurement (default 50)\n"
        "  -s N         stress replays per shape (default 20)\n"
        "  --host-pad-k zero-pad K in GM instead of exercising device-local padding\n"
        "  -h           this help\n",
        argv0);
}

bool ParseOptions(int argc, char **argv, Options *options)
{
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            PrintHelp(argv[0]);
            return false;
        }
        const auto value = [&](std::string *out) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", arg.c_str());
                return false;
            }
            *out = argv[++i];
            return true;
        };
        std::string text;
        if (arg == "--host-pad-k") {
            options->hostPadK = true;
        } else if (arg == "-b") {
            if (!value(&options->fatbin)) return false;
        } else if (arg == "-o") {
            if (!value(&options->outDir)) return false;
        } else if (arg == "-d" || arg == "-w" || arg == "-i" || arg == "-s") {
            if (!value(&text)) return false;
            uint32_t number = 0;
            if (!ParseU32(text, &number)) {
                std::fprintf(stderr, "%s expects a non-negative integer, got %s\n", arg.c_str(), text.c_str());
                return false;
            }
            if (arg == "-d") {
                options->deviceId = static_cast<int32_t>(number);
            } else if (arg == "-w") {
                options->warmup = static_cast<int>(number);
            } else if (arg == "-i") {
                options->iters = static_cast<int>(number);
            } else {
                options->stress = static_cast<int>(number);
            }
        } else if (arg.size() > 1 && arg[0] == '-') {
            std::fprintf(stderr, "unknown option %s\n", arg.c_str());
            return false;
        } else {
            positional.push_back(arg);
        }
    }
    for (const std::string &text : positional) {
        Shape shape;
        if (!ParseShape(text, &shape)) {
            std::fprintf(stderr, "bad shape %s: expected MxNxK\n", text.c_str());
            return false;
        }
        options->shapes.push_back(shape);
    }
    if (options->shapes.empty()) {
        for (const char *text : { "128x128x16", "256x256x1", "256x256x32", "256x512x256", "272x400x336", "1024x768x512" }) {
            Shape shape;
            if (!ParseShape(text, &shape)) {
                return false;
            }
            options->shapes.push_back(shape);
        }
    }
    if (options->fatbin.empty()) {
        const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe");
        options->fatbin = (exe.parent_path() / ".." / "fatbin" / "cube_matmul" / "cube_matmul.o").string();
    }
    if (options->iters == 0) {
        std::fprintf(stderr, "-i must be positive\n");
        return false;
    }
    return true;
}

bool DefaultFatbinExists(const std::string &path)
{
    return std::filesystem::is_regular_file(path);
}

// Positive values in [0, 0.5], the same construction as tensor/benches/ascend.rs.
std::vector<float> Values(size_t count, float step)
{
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = 0.25f + 0.25f * std::sin(static_cast<float>(i) * step);
    }
    return values;
}

struct Inputs {
    std::vector<float> a;
    std::vector<float> b;
};

// C[i, j] = sum_k A[i, k] * B[k, j] in f64, K innermost per row for locality.
std::vector<double> Reference(const Shape &shape, const Inputs &inputs)
{
    const size_t m = shape.m;
    const size_t n = shape.n;
    const size_t k = shape.k;
    std::vector<double> c(m * n, 0.0);
    for (size_t i = 0; i < m; ++i) {
        double *row = &c[i * n];
        for (size_t l = 0; l < k; ++l) {
            const double aik = static_cast<double>(Decode(Encode(inputs.a[i * k + l])));
            const float *brow = &inputs.b[l * n];
            for (size_t j = 0; j < n; ++j) {
                row[j] += aik * static_cast<double>(Decode(Encode(brow[j])));
            }
        }
    }
    return c;
}

int64_t OrderedBits(uint32_t bits)
{
    const uint32_t sign = CUBE_INPUT_KIND == 0 ? 0x80000000u : 0x8000u;
    const uint32_t magnitude = CUBE_INPUT_KIND == 0 ? 0x7fffffffu : 0x7fffu;
    return (bits & sign) != 0 ? -static_cast<int64_t>(bits & magnitude) : static_cast<int64_t>(bits);
}

Numeric Analyze(const std::vector<Storage> &got, const std::vector<double> &reference, double tolerance)
{
    Numeric numeric;
    for (size_t i = 0; i < got.size(); ++i) {
        const uint32_t bits = StorageBits(got[i]);
        const uint32_t sentinel = CUBE_INPUT_KIND == 0 ? kSentinelBits : 0xcdcd;
        if (bits == sentinel) {
            ++numeric.sentinels;
            continue;
        }
        const double want = reference[i];
        const double error = std::fabs(static_cast<double>(Decode(got[i])) - want);
        const double relative = error / std::max(std::fabs(want), 1e-6);
        if (!(error <= tolerance)) {
            ++numeric.mismatches;
        }
        numeric.maxAbs = std::max(numeric.maxAbs, error);
        numeric.maxRel = std::max(numeric.maxRel, relative);
        const Storage rounded = Encode(static_cast<float>(want));
        const uint32_t wantBits = StorageBits(rounded);
        const uint32_t ulp = static_cast<uint32_t>(
            std::llabs(OrderedBits(bits) - OrderedBits(wantBits)));
        numeric.maxUlp = std::max(numeric.maxUlp, ulp);
    }
    return numeric;
}

bool WriteFile(const std::string &path, const void *data, size_t bytes)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "cannot open %s for writing\n", path.c_str());
        return false;
    }
    out.write(static_cast<const char *>(data), static_cast<std::streamsize>(bytes));
    return out.good();
}

std::string Tag(const Shape &shape)
{
    std::ostringstream tag;
    tag << shape.m << "x" << shape.n << "x" << shape.k;
    return tag.str();
}

// One opened device, stream and loaded kernel function.
struct Session {
    aclrtStream stream = nullptr;
    aclrtBinHandle binary = nullptr;
    aclrtFuncHandle function = nullptr;
    int32_t deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;
    bool streamCreated = false;
    bool binaryLoaded = false;
};

bool OpenSession(Session *session, int32_t deviceId, const std::string &fatbin)
{
    ACL_CHECK(aclInit(nullptr));
    session->initialized = true;
    session->deviceId = deviceId;
    ACL_CHECK(aclrtSetDevice(deviceId));
    session->deviceSet = true;
    ACL_CHECK(aclrtCreateStream(&session->stream));
    session->streamCreated = true;
    ACL_CHECK(aclrtBinaryLoadFromFile(fatbin.c_str(), nullptr, &session->binary));
    session->binaryLoaded = true;
    ACL_CHECK(aclrtBinaryGetFunction(session->binary, "svod_cube_matmul", &session->function));
    return true;
}

void CloseSession(Session *session)
{
    if (session->binaryLoaded) {
        (void)aclrtBinaryUnLoad(session->binary);
    }
    if (session->streamCreated) {
        (void)aclrtSynchronizeStream(session->stream);
        (void)aclrtDestroyStream(session->stream);
    }
    if (session->deviceSet) {
        (void)aclrtResetDevice(session->deviceId);
    }
    if (session->initialized) {
        (void)aclFinalize();
    }
}

// Device buffers of one shape plus their pinned host staging.
struct Buffers {
    void *a = nullptr;
    void *b = nullptr;
    void *c = nullptr;
    Storage *aHost = nullptr;
    Storage *bHost = nullptr;
    Storage *cHost = nullptr;
    size_t aBytes = 0;
    size_t bBytes = 0;
    size_t cBytes = 0;
    bool ok = false;
};

bool Allocate(Buffers *buffers, const Shape &shape, uint32_t launchK)
{
    buffers->aBytes = static_cast<size_t>(shape.m) * launchK * kElementBytes;
    buffers->bBytes = static_cast<size_t>(launchK) * shape.n * kElementBytes;
    buffers->cBytes = static_cast<size_t>(shape.m) * shape.n * kElementBytes;
    ACL_CHECK(aclrtMalloc(&buffers->a, buffers->aBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&buffers->b, buffers->bBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&buffers->c, buffers->cBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(&buffers->aHost), buffers->aBytes));
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(&buffers->bHost), buffers->bBytes));
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(&buffers->cHost), buffers->cBytes));
    buffers->ok = true;
    return true;
}

void Release(Buffers *buffers)
{
    if (buffers->cHost != nullptr) {
        (void)aclrtFreeHost(buffers->cHost);
    }
    if (buffers->bHost != nullptr) {
        (void)aclrtFreeHost(buffers->bHost);
    }
    if (buffers->aHost != nullptr) {
        (void)aclrtFreeHost(buffers->aHost);
    }
    if (buffers->c != nullptr) {
        (void)aclrtFree(buffers->c);
    }
    if (buffers->b != nullptr) {
        (void)aclrtFree(buffers->b);
    }
    if (buffers->a != nullptr) {
        (void)aclrtFree(buffers->a);
    }
    *buffers = Buffers{};
}

// Stage the logical rows, zeroing only the optional host-padded K region.
// Device-local padding is never initialized here.
double StageInputs(Buffers *buffers, const Shape &shape, uint32_t launchK, const Inputs &inputs)
{
    const Clock::time_point start = Clock::now();
    std::memset(buffers->aHost, 0, buffers->aBytes);
    std::memset(buffers->bHost, 0, buffers->bBytes);
    for (size_t i = 0; i < inputs.a.size(); ++i) {
        const size_t row = i / shape.k;
        const size_t column = i % shape.k;
        buffers->aHost[row * launchK + column] = Encode(inputs.a[i]);
    }
    for (size_t i = 0; i < inputs.b.size(); ++i) {
        buffers->bHost[i] = Encode(inputs.b[i]);
    }
    return Micros(start);
}

struct Runtime {
    Session *session = nullptr;
    Buffers *buffers = nullptr;
    Shape shape{};
    uint32_t launchK = 0;
    uint32_t blocks = 1;
};

bool Upload(const Runtime &runtime)
{
    ACL_CHECK(aclrtMemcpyAsync(runtime.buffers->a, runtime.buffers->aBytes, runtime.buffers->aHost,
        runtime.buffers->aBytes, ACL_MEMCPY_HOST_TO_DEVICE, runtime.session->stream));
    ACL_CHECK(aclrtMemcpyAsync(runtime.buffers->b, runtime.buffers->bBytes, runtime.buffers->bHost,
        runtime.buffers->bBytes, ACL_MEMCPY_HOST_TO_DEVICE, runtime.session->stream));
    ACL_CHECK(aclrtSynchronizeStream(runtime.session->stream));
    return true;
}

bool FillSentinel(const Runtime &runtime)
{
    ACL_CHECK(aclrtMemsetAsync(runtime.buffers->c, runtime.buffers->cBytes, kSentinelByte, runtime.buffers->cBytes,
        runtime.session->stream));
    ACL_CHECK(aclrtSynchronizeStream(runtime.session->stream));
    return true;
}

bool Launch(const Runtime &runtime)
{
    aclrtArgsHandle args = nullptr;
    ACL_CHECK(aclrtKernelArgsInit(runtime.session->function, &args));
    void *a = runtime.buffers->a;
    void *b = runtime.buffers->b;
    void *c = runtime.buffers->c;
    uint64_t m = runtime.shape.m;
    uint64_t n = runtime.shape.n;
    uint64_t k = runtime.launchK;
    uint64_t lda = runtime.launchK;
    uint64_t ldb = runtime.shape.n;
    aclrtParamHandle handle = nullptr;
    ACL_CHECK(aclrtKernelArgsAppend(args, &a, sizeof(a), &handle));
    ACL_CHECK(aclrtKernelArgsAppend(args, &b, sizeof(b), &handle));
    ACL_CHECK(aclrtKernelArgsAppend(args, &c, sizeof(c), &handle));
    ACL_CHECK(aclrtKernelArgsAppend(args, &m, sizeof(m), &handle));
    ACL_CHECK(aclrtKernelArgsAppend(args, &n, sizeof(n), &handle));
    ACL_CHECK(aclrtKernelArgsAppend(args, &k, sizeof(k), &handle));
    ACL_CHECK(aclrtKernelArgsAppend(args, &lda, sizeof(lda), &handle));
    ACL_CHECK(aclrtKernelArgsAppend(args, &ldb, sizeof(ldb), &handle));
    ACL_CHECK(aclrtKernelArgsFinalize(args));
    ACL_CHECK(aclrtLaunchKernelWithConfig(runtime.session->function, runtime.blocks, runtime.session->stream, nullptr,
        args, nullptr));
    return true;
}

bool Readback(const Runtime &runtime)
{
    ACL_CHECK(aclrtMemcpyAsync(runtime.buffers->cHost, runtime.buffers->cBytes, runtime.buffers->c,
        runtime.buffers->cBytes, ACL_MEMCPY_DEVICE_TO_HOST, runtime.session->stream));
    ACL_CHECK(aclrtSynchronizeStream(runtime.session->stream));
    return true;
}

bool LaunchSynced(const Runtime &runtime)
{
    if (!Launch(runtime)) {
        return false;
    }
    const aclError error = aclrtSynchronizeStream(runtime.session->stream);
    if (error != ACL_SUCCESS) {
        std::fprintf(stderr, "%s: stream synchronization failed with ACL error %d\n", Tag(runtime.shape).c_str(), error);
        return false;
    }
    return true;
}

std::string Gflops(const Shape &shape, uint32_t launchK, double micros)
{
    const double logical = 2.0 * shape.m * shape.n * shape.k / (micros * 1e3);
    const double launched = 2.0 * shape.m * shape.n * launchK / (micros * 1e3);
    std::ostringstream out;
    out.precision(2);
    out << logical << " GFLOP/s logical (" << launched << " on launch K)";
    return out.str();
}

bool RunShape(const Runtime &runtime, const Options &options, const std::string &outDir, std::ostringstream *csv)
{
    const Shape &shape = runtime.shape;
    const std::string tag = Tag(shape);
    const size_t outputs = static_cast<size_t>(shape.m) * shape.n;
    // The reference uses the rounded inputs and f64 accumulation. Allow the
    // final dtype conversion and hardware accumulation order without requiring
    // f64-level equality from a 16-bit output.
    const double relative = CUBE_INPUT_KIND == 2 ? 1e-2 : 1e-3;
    const double tolerance = relative * shape.k * 0.25 + (CUBE_INPUT_KIND == 0 ? 1e-6 : 1e-5);
    const uint64_t logicalBytes =
        (static_cast<uint64_t>(shape.m) * shape.k + static_cast<uint64_t>(shape.k) * shape.n + outputs) *
        kElementBytes;
    const uint64_t launchBytes = (runtime.buffers->aBytes + runtime.buffers->bBytes + runtime.buffers->cBytes);

    std::printf("== %s: launch K %u (host padding %s), tiles %ux%u, blocks %u, tolerance %.3g\n", tag.c_str(),
        runtime.launchK, options.hostPadK ? "enabled" : "disabled", (shape.m + kTileM - 1) / kTileM,
        (shape.n + kTileN - 1) / kTileN, runtime.blocks, tolerance);
    std::printf("   GM touched per launch: %llu bytes logical, %llu bytes with launch-layout operands\n",
        static_cast<unsigned long long>(logicalBytes), static_cast<unsigned long long>(launchBytes));

    Inputs inputs[kInputSets] = {
        { Values(static_cast<size_t>(shape.m) * shape.k, 0.01f), Values(static_cast<size_t>(shape.k) * shape.n, 0.013f) },
        { Values(static_cast<size_t>(shape.m) * shape.k, 0.02f), Values(static_cast<size_t>(shape.k) * shape.n, 0.021f) },
    };
    std::vector<Storage> native[kInputSets];
    Numeric numeric[kInputSets];
    double stagingMicros = 0.0;
    bool ok = true;
    for (uint32_t set = 0; set < kInputSets && ok; ++set) {
        const Clock::time_point refStart = Clock::now();
        const std::vector<double> reference = Reference(shape, inputs[set]);
        const double refMicros = Micros(refStart);
        stagingMicros += StageInputs(runtime.buffers, shape, runtime.launchK, inputs[set]);
        ok = Upload(runtime) && FillSentinel(runtime) && LaunchSynced(runtime) && Readback(runtime);
        if (!ok) {
            break;
        }
        native[set].assign(runtime.buffers->cHost, runtime.buffers->cHost + outputs);
        numeric[set] = Analyze(native[set], reference, tolerance);
        std::printf("   set%u%s: mismatches %zu/%zu, sentinel %zu, max_abs %.3g, max_rel %.3g, max_ulp %u (f64 host "
                    "reference %.0f us)\n",
            set, set == 1 ? " (changed)" : "", numeric[set].mismatches, outputs, numeric[set].sentinels,
            numeric[set].maxAbs, numeric[set].maxRel, numeric[set].maxUlp, refMicros);
        if (numeric[set].mismatches != 0 || numeric[set].sentinels != 0) {
            ok = false;
        }
        std::vector<float> nativeF32(outputs);
        std::vector<float> rounded(outputs);
        for (size_t i = 0; i < outputs; ++i) {
            nativeF32[i] = Decode(native[set][i]);
            rounded[i] = Decode(Encode(static_cast<float>(reference[i])));
        }
        const char *suffix = CUBE_INPUT_KIND == 0 ? "f32" : CUBE_INPUT_KIND == 1 ? "f16" : "bf16";
        if (!WriteFile(outDir + "/" + tag + (set == 0 ? "_native_f32.bin" : "_native_changed_f32.bin"),
                nativeF32.data(), outputs * sizeof(float)) ||
            !WriteFile(outDir + "/" + tag + (set == 0 ? "_native_" : "_native_changed_") + suffix + ".bin",
                native[set].data(), outputs * sizeof(Storage)) ||
            !WriteFile(outDir + "/" + tag + (set == 0 ? "_host_f32.bin" : "_host_changed_f32.bin"), rounded.data(),
                outputs * sizeof(float)) ||
            !WriteFile(outDir + "/" + tag + (set == 0 ? "_host_f64.bin" : "_host_changed_f64.bin"), reference.data(),
                outputs * sizeof(double))) {
            return false;
        }
    }
    if (!ok) {
        std::printf("   FAILED: outputs above identify the first wrong case\n");
        return false;
    }

    // Stress: alternate the input sets, plant the sentinel before every launch,
    // and require every replay to reproduce its set's first native result
    // exactly and to overwrite the whole output.
    size_t stressFailures = 0;
    for (int i = 0; i < options.stress; ++i) {
        const uint32_t set = static_cast<uint32_t>(i) % kInputSets;
        StageInputs(runtime.buffers, shape, runtime.launchK, inputs[set]);
        if (!Upload(runtime) || !FillSentinel(runtime) || !LaunchSynced(runtime) || !Readback(runtime)) {
            return false;
        }
        if (std::memcmp(runtime.buffers->cHost, native[set].data(), outputs * sizeof(Storage)) != 0) {
            ++stressFailures;
        }
    }
    std::printf("   stress: %d replays, %zu differ from the first native result\n", options.stress, stressFailures);
    if (stressFailures != 0) {
        return false;
    }

    // Timing: compilation is long done; every copy is measured on its own.
    for (int i = 0; i < options.warmup; ++i) {
        if (!LaunchSynced(runtime)) {
            return false;
        }
    }
    bool timingOk = true;
    const Stats replay = Summarize(Sample(options.iters, [&] { return timingOk && LaunchSynced(runtime); }, &timingOk));
    const Stats enqueue = Summarize(Sample(options.iters, [&] { return timingOk && Launch(runtime); }, &timingOk));
    if (timingOk && !LaunchSynced(runtime)) {
        timingOk = false;
    }
    const Stats upload = Summarize(Sample(options.iters, [&] { return timingOk && Upload(runtime); }, &timingOk));
    const Stats fill = Summarize(Sample(options.iters, [&] { return timingOk && FillSentinel(runtime); }, &timingOk));
    const Stats readback = Summarize(Sample(options.iters, [&] { return timingOk && Readback(runtime); }, &timingOk));
    const Stats endToEnd = Summarize(Sample(options.iters, [&] {
        return timingOk && Upload(runtime) && FillSentinel(runtime) && LaunchSynced(runtime) && Readback(runtime);
    }, &timingOk));
    if (!timingOk) {
        std::fprintf(stderr, "%s: device operation failed during timing\n", tag.c_str());
        return false;
    }

    std::printf("   host input staging (both sets): %.0f us\n", stagingMicros);
    std::printf("   replay, launch + sync:      %s  ->  %s\n", StatsLine(replay).c_str(),
        Gflops(shape, runtime.launchK, replay.median).c_str());
    std::printf("   enqueue only, no sync:      %s\n", StatsLine(enqueue).c_str());
    std::printf("   h2d upload (launch inputs): %s  (%llu bytes)\n", StatsLine(upload).c_str(),
        static_cast<unsigned long long>(runtime.buffers->aBytes + runtime.buffers->bBytes));
    std::printf("   output sentinel fill:       %s  (%llu bytes)\n", StatsLine(fill).c_str(),
        static_cast<unsigned long long>(runtime.buffers->cBytes));
    std::printf("   d2h readback:               %s\n", StatsLine(readback).c_str());
    std::printf("   end to end, upload + fill + launch + readback: %s\n", StatsLine(endToEnd).c_str());

    *csv << tag << ',' << shape.k << ',' << runtime.launchK << ',' << runtime.blocks << ',' << numeric[0].mismatches
         << ',' << numeric[1].mismatches << ',' << numeric[0].maxUlp << ',' << numeric[1].maxUlp << ','
         << stressFailures << ',' << replay.min << ',' << replay.median << ',' << replay.mean << ',' << replay.max
         << ',' << upload.median << ',' << fill.median << ',' << readback.median << ',' << endToEnd.median << ','
         << stagingMicros << ',' << logicalBytes << ',' << launchBytes << '\n';
    return true;
}

}  // namespace

int main(int argc, char **argv)
{
    Options options;
    if (!ParseOptions(argc, argv, &options)) {
        return 2;
    }
    if (!DefaultFatbinExists(options.fatbin)) {
        std::fprintf(stderr, "fatbin not found: %s (run build.sh, or pass -b)\n", options.fatbin.c_str());
        return 2;
    }
    for (const Shape &shape : options.shapes) {
        if (shape.m == 0 || shape.n == 0 || shape.k == 0) {
            std::fprintf(stderr, "%s is outside this reference: M/N/K must be positive\n", Tag(shape).c_str());
            return 2;
        }
    }

    Session session;
    if (!OpenSession(&session, options.deviceId, options.fatbin)) {
        CloseSession(&session);
        return 1;
    }
    const char *soc = aclrtGetSocName();
    std::printf("svod_cube_native: soc=%s, device=%d, fatbin=%s\n", soc == nullptr ? "?" : soc, options.deviceId,
        options.fatbin.c_str());
    const char *dtype = CUBE_INPUT_KIND == 0 ? "f32" : CUBE_INPUT_KIND == 1 ? "f16" : "bf16";
    std::printf("tiles: M=%u N=%u K=%u; dtype=%s/f32-accumulator/%s; mmad_k_div=%d, b_blocks_per_repeat=%d, "
        "ld_stride_unit=%d B; iters=%d, warmup=%d, stress=%d\n",
        kTileM, kTileN, kTileK, dtype, dtype, CUBE_MMAD_K_DIV, CUBE_B_BLOCKS_PER_REPEAT,
        CUBE_LD_STRIDE_UNIT_BLOCKS ? 1024 : 512, options.iters, options.warmup, options.stress);

    std::error_code error;
    std::filesystem::create_directories(options.outDir, error);
    const std::string csvPath = options.outDir + "/results.csv";
    const bool csvNew = !std::filesystem::is_regular_file(csvPath);
    std::ofstream csvFile(csvPath, std::ios::app);
    if (!csvFile) {
        std::fprintf(stderr, "cannot open %s for appending\n", csvPath.c_str());
        CloseSession(&session);
        return 1;
    }
    if (csvNew) {
        csvFile << "shape,k,k_launch,blocks,set0_mismatches,set1_mismatches,set0_max_ulp,set1_max_ulp,stress_"
                   "failures,replay_min_us,replay_median_us,replay_mean_us,replay_max_us,upload_median_us,fill_"
                   "median_us,readback_median_us,end_to_end_median_us,host_staging_us,gm_logical_bytes,gm_launch_bytes\n";
    }

    int failures = 0;
    for (const Shape &shape : options.shapes) {
        Buffers buffers;
        Runtime runtime;
        runtime.session = &session;
        runtime.buffers = &buffers;
        runtime.shape = shape;
        runtime.launchK = options.hostPadK ? ((shape.k + kTileK - 1) / kTileK) * kTileK : shape.k;
        const uint32_t tiles = ((shape.m + kTileM - 1) / kTileM) * ((shape.n + kTileN - 1) / kTileN);
        if (tiles == 0 || tiles > 65535) {
            std::fprintf(stderr, "%s needs %u one-tile blocks, outside 1..=65535\n", Tag(shape).c_str(), tiles);
            ++failures;
            continue;
        }
        runtime.blocks = tiles;
        if (Allocate(&buffers, shape, runtime.launchK)) {
            std::ostringstream row;
            if (RunShape(runtime, options, options.outDir, &row)) {
                csvFile << row.str() << std::flush;
            } else {
                ++failures;
            }
        } else {
            ++failures;
        }
        Release(&buffers);
    }
    csvFile.close();
    CloseSession(&session);
    std::printf("%s: %zu shapes, %d failed; raw outputs and results.csv are in %s\n", argv[0], options.shapes.size(),
        failures, options.outDir.c_str());
    return failures == 0 ? 0 : 1;
}
