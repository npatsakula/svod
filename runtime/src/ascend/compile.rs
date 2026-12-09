//! CANN's `ascendc_fatbin_library` driver.
//!
//! The generated project includes the installed `ascendc.cmake`, targets
//! `dav-2201`, and installs the resulting standalone fatbin object. No CANN
//! library is linked into svod and no device is opened by toolchain discovery.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use crate::clang::{resolve_executable, run_probe, spawn_compiler, wait_compiler};
use crate::error::JitResultExt;
use crate::object_cache::ObjectCache;

const ASCEND_NPU_ARCH: &str = "dav-2201";
const DEFAULT_SOC: &str = "Ascend910B1";
const TARGET: &str = "svod_kernel";
static BUILD_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub(crate) struct AscendToolchain {
    cann_root: PathBuf,
    cmake: PathBuf,
    bisheng: PathBuf,
    msobjdump: Option<PathBuf>,
    cann_version: String,
    bisheng_version: String,
    cmake_version: String,
    helper_digest: String,
}

impl AscendToolchain {
    pub(crate) fn discover(_cache: Option<&ObjectCache>) -> crate::Result<Self> {
        let cann_root = find_cann_root()?;
        let helper = ascend_cmake_dir(&cann_root)?.join("ascendc.cmake");
        let helper_bytes = std::fs::read(&helper).jit("read CANN ascendc.cmake")?;
        let cmake = find_executable("CMAKE", "cmake", &[])?;
        let bisheng_candidates =
            ["compiler/bishengir/bin/bisheng", "compiler/ccec_compiler/bin/bisheng", "tools/bishengir/bin/bisheng"];
        let bisheng = find_executable(
            "BISHENG",
            "bisheng",
            &bisheng_candidates.iter().map(|p| cann_root.join(p)).collect::<Vec<_>>(),
        )?;
        let msobjdump_candidates = ["compiler/bin/msobjdump", "tools/bin/msobjdump", "bin/msobjdump"];
        let msobjdump = find_executable(
            "MSOBJDUMP",
            "msobjdump",
            &msobjdump_candidates.iter().map(|p| cann_root.join(p)).collect::<Vec<_>>(),
        )
        .ok();
        let cann_version = cann_version(&cann_root);
        let bisheng_version = version(&bisheng, "--version")?;
        let cmake_version = version(&cmake, "--version")?;
        Ok(Self {
            cann_root,
            cmake,
            bisheng,
            msobjdump,
            cann_version,
            bisheng_version,
            cmake_version,
            helper_digest: crate::clang::hex(&Sha256::digest(helper_bytes)),
        })
    }

    #[cfg(test)]
    pub(crate) fn fake() -> Self {
        Self {
            cann_root: PathBuf::from("/opt/CANN"),
            cmake: PathBuf::from("cmake"),
            bisheng: PathBuf::from("bisheng"),
            msobjdump: None,
            cann_version: "CANN test-version".into(),
            bisheng_version: "BiSheng test-version".into(),
            cmake_version: "CMake test-version".into(),
            helper_digest: "helper-test-digest".into(),
        }
    }

    pub(crate) fn identity(&self) -> String {
        format!(
            "CANN={};root={};ascendc.cmake={};BiSheng={};path={};CMake={}",
            self.cann_version.trim(),
            self.cann_root.display(),
            self.helper_digest,
            self.bisheng_version.trim(),
            self.bisheng.display(),
            self.cmake_version.trim()
        )
    }

    pub(crate) fn compile(&self, source: &str, soc_name: Option<&str>) -> crate::Result<Vec<u8>> {
        let build = BuildDir::new()?;
        let source_dir = build.path.join("source");
        let binary_dir = build.path.join("build");
        let install_dir = build.path.join("out");
        std::fs::create_dir(&source_dir).jit("create Ascend source directory")?;
        std::fs::write(source_dir.join("kernel.cpp"), source).jit("write generated Ascend C source")?;
        std::fs::write(source_dir.join("CMakeLists.txt"), cmake_project(&self.cann_root, soc_name))
            .jit("write Ascend fatbin CMake project")?;

        let mut configure = Command::new(&self.cmake);
        configure
            .arg("-S")
            .arg(&source_dir)
            .arg("-B")
            .arg(&binary_dir)
            .args(configure_arguments(&install_dir, soc_name));
        run_build(configure, "configure the CANN Ascend fatbin project")?;

        let mut build_command = Command::new(&self.cmake);
        build_command.arg("--build").arg(&binary_dir).args(["--config", "Release", "--target", TARGET]);
        run_build(build_command, "build the CANN Ascend fatbin")?;

        let mut install = Command::new(&self.cmake);
        install.arg("--install").arg(&binary_dir).args(["--config", "Release"]);
        run_build(install, "install the CANN Ascend fatbin")?;

        let object = fatbin_path(&install_dir);
        let bytes = std::fs::read(&object).map_err(|error| crate::Error::JitCompilation {
            reason: format!("CANN did not produce {}: {error}", object.display()),
        })?;
        self.validate(&bytes, "kernel")?;
        Ok(bytes)
    }

    pub(crate) fn validate(&self, bytes: &[u8], kernel_name: &str) -> crate::Result<()> {
        validate_elf(bytes, kernel_name)?;
        let Some(msobjdump) = &self.msobjdump else { return Ok(()) };
        let build = BuildDir::new()?;
        let object = build.path.join("cached.o");
        std::fs::write(&object, bytes).jit("write Ascend object for msobjdump")?;
        let mut command = Command::new(msobjdump);
        command.arg("-d").arg(&object);
        run_build(command, "validate the Ascend fatbin with msobjdump")
    }
}

pub fn compile_ascend_fatbin(source: &str, soc_name: Option<&str>) -> crate::Result<Vec<u8>> {
    AscendToolchain::discover(None)?.compile(source, soc_name)
}

pub fn has_ascend_toolchain() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| AscendToolchain::discover(None).is_ok())
}

pub(crate) fn ascend_flags(soc_name: Option<&str>) -> Vec<String> {
    vec![
        format!("--npu-arch={ASCEND_NPU_ARCH}"),
        format!("SOC_VERSION={}", soc_name.unwrap_or(DEFAULT_SOC)),
        "RUN_MODE=npu".into(),
        "CMAKE_BUILD_TYPE=Release".into(),
    ]
}

fn cmake_project(cann_root: &Path, soc_name: Option<&str>) -> String {
    let root = cmake_quote(&cann_root.to_string_lossy());
    let soc = cmake_quote(soc_name.unwrap_or(DEFAULT_SOC));
    format!(
        r#"cmake_minimum_required(VERSION 3.16.0)
set(ASCEND_CANN_PACKAGE_PATH "{root}")
set(RUN_MODE "npu")
set(SOC_VERSION "{soc}")
set(CMAKE_ASC_ARCHITECTURES "{ASCEND_NPU_ARCH}")
set(CMAKE_BUILD_TYPE "Release")
if(EXISTS "${{ASCEND_CANN_PACKAGE_PATH}}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${{ASCEND_CANN_PACKAGE_PATH}}/compiler/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${{ASCEND_CANN_PACKAGE_PATH}}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${{ASCEND_CANN_PACKAGE_PATH}}/tools/tikcpp/ascendc_kernel_cmake")
else()
    message(FATAL_ERROR "CANN ascendc_kernel_cmake is missing")
endif()
list(APPEND CMAKE_MODULE_PATH "${{ASCENDC_CMAKE_DIR}}/asc_modules")
find_package(ASC REQUIRED)
project(svod_ascend_fatbin LANGUAGES ASC CXX)
include(GNUInstallDirs)
ascendc_fatbin_library({TARGET} "${{CMAKE_CURRENT_SOURCE_DIR}}/kernel.cpp")
target_compile_options({TARGET} PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${{CMAKE_ASC_ARCHITECTURES}}>
)
install(TARGETS {TARGET} LIBRARY DESTINATION "fatbin/{TARGET}")
"#
    )
}

fn cmake_quote(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

fn configure_arguments(install_dir: &Path, soc_name: Option<&str>) -> Vec<String> {
    vec![
        format!("-DCMAKE_INSTALL_PREFIX={}", install_dir.display()),
        "-DCMAKE_BUILD_TYPE=Release".into(),
        format!("-DCMAKE_ASC_ARCHITECTURES={ASCEND_NPU_ARCH}"),
        format!("-DSOC_VERSION={}", soc_name.unwrap_or(DEFAULT_SOC)),
        "-DRUN_MODE=npu".into(),
    ]
}

fn fatbin_path(install_dir: &Path) -> PathBuf {
    install_dir.join("fatbin").join(TARGET).join(format!("{TARGET}.o"))
}

fn validate_elf(bytes: &[u8], kernel_name: &str) -> crate::Result<()> {
    if kernel_name.is_empty() {
        return Err(crate::Error::JitCompilation { reason: "Ascend kernel entry name is empty".into() });
    }
    if bytes.len() < 64 || bytes.get(..4) != Some(b"\x7fELF") {
        return Err(crate::Error::JitCompilation { reason: "Ascend fatbin is not an ELF object".into() });
    }
    if bytes[4] != 2 {
        return Err(crate::Error::JitCompilation { reason: "Ascend fatbin is not ELF64".into() });
    }
    let declared = u64::from_le_bytes(bytes[40..48].try_into().expect("ELF header"));
    if declared != 0 && declared > bytes.len() as u64 {
        return Err(crate::Error::JitCompilation { reason: "Ascend fatbin section table is truncated".into() });
    }
    Ok(())
}

fn find_cann_root() -> crate::Result<PathBuf> {
    let env = ["ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH", "ASCEND_HOME"];
    let candidates = env
        .into_iter()
        .filter_map(|name| std::env::var_os(name).map(PathBuf::from))
        .chain([PathBuf::from("/usr/local/Ascend/ascend-toolkit/latest")]);
    for candidate in candidates {
        if candidate.is_dir() && ascend_cmake_dir(&candidate).is_ok() {
            return candidate.canonicalize().jit("canonicalize CANN installation");
        }
    }
    Err(crate::Error::JitCompilation {
        reason: "CANN toolkit not found; set ASCEND_TOOLKIT_HOME (or ASCEND_HOME_PATH) to the installed toolkit".into(),
    })
}

fn ascend_cmake_dir(root: &Path) -> crate::Result<PathBuf> {
    for relative in ["compiler/tikcpp/ascendc_kernel_cmake", "tools/tikcpp/ascendc_kernel_cmake"] {
        let candidate = root.join(relative);
        if candidate.join("ascendc.cmake").is_file() {
            return Ok(candidate);
        }
    }
    Err(crate::Error::JitCompilation {
        reason: format!("{} has no ascendc_kernel_cmake/ascendc.cmake", root.display()),
    })
}

fn find_executable(env: &str, name: &str, fallbacks: &[PathBuf]) -> crate::Result<PathBuf> {
    if let Some(path) = std::env::var_os(env).map(PathBuf::from).filter(|path| path.is_file()) {
        return path.canonicalize().jit("canonicalize Ascend tool");
    }
    if let Ok(path) = resolve_executable(name) {
        return Ok(path);
    }
    for path in fallbacks {
        if path.is_file() {
            return path.canonicalize().jit("canonicalize Ascend tool");
        }
    }
    Err(crate::Error::JitCompilation { reason: format!("{name} not found; set {env} or add it to PATH") })
}

fn version(executable: &Path, flag: &str) -> crate::Result<String> {
    String::from_utf8(run_probe(executable, &[flag])?).map_err(|error| crate::Error::JitCompilation {
        reason: format!("{} version is not UTF-8: {error}", executable.display()),
    })
}

fn cann_version(root: &Path) -> String {
    for name in [
        "version.cfg",
        "version.info",
        "ascend_toolkit_install.info",
        "compiler/version.info",
        "aarch64-linux/ascend_toolkit_install.info",
    ] {
        if let Ok(version) = std::fs::read_to_string(root.join(name)) {
            return version;
        }
    }
    "unknown".into()
}

fn run_build(mut command: Command, what: &str) -> crate::Result<()> {
    let child = spawn_compiler(&mut command, "spawn the CANN build tool")?;
    let output = wait_compiler(child, b"", what)?;
    if output.status.success() {
        return Ok(());
    }
    Err(crate::Error::JitCompilation {
        reason: format!(
            "{what} failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ),
    })
}

struct BuildDir {
    path: PathBuf,
}

impl BuildDir {
    fn new() -> crate::Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "svod-ascend-{}-{}",
            std::process::id(),
            BUILD_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).jit("create Ascend build directory")?;
        Ok(Self { path })
    }
}

impl Drop for BuildDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
#[path = "../test/unit/ascend_compile.rs"]
mod tests;
