//! CPU throughput microbenchmarks (GEMM, matvec, softmax, RMSNorm, elementwise)
//! using prepared `ExecutionPlan` replay.
//!
//! Run with:
//! `cargo run -p svod-cpu --release --example cpu_bench`

use std::time::{Duration, Instant};

use svod_dtype::{DType, DeviceSpec};
use svod_tensor::Tensor;

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort_unstable();
    times[times.len() / 2]
}

fn bench_plan(name: &str, out: &Tensor, flops_or_bytes: f64, unit: &str, warmup: usize, iters: usize) {
    let plan = out.prepare().expect("prepare plan");
    for _ in 0..warmup {
        plan.execute().expect("warmup execute");
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        plan.execute().expect("timed execute");
        times.push(t0.elapsed());
    }
    let med = median(times);
    let secs = med.as_secs_f64();
    let rate = flops_or_bytes / secs / 1e9;
    println!("{name:<28} {:>9.3} ms   {:>8.2} G{unit}/s", secs * 1e3, rate);
}

fn main() {
    svod_cpu::register();
    svod_dtype::default_device::with_default_device(DeviceSpec::cpu(), || {
        println!("\n=== CPU Microbenchmarks ({}) ===", DeviceSpec::cpu().canonical());

        // 1. GEMM f32
        for n in [512usize, 768, 1024] {
            let a_data: Vec<f32> = (0..n * n).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
            let b_data: Vec<f32> = (0..n * n).map(|i| ((i % 89) as f32 - 44.0) * 0.01).collect();
            let a = Tensor::from_slice(&a_data).try_reshape([n as isize, n as isize]).unwrap();
            let b = Tensor::from_slice(&b_data).try_reshape([n as isize, n as isize]).unwrap();
            let c = a.matmul(&b).unwrap();
            let flops = 2.0 * (n as f64).powi(3);
            bench_plan(&format!("gemm_f32_{n}x{n}x{n}"), &c, flops, "FLOP", 3, 11);
        }

        // 2. GEMM f16 (cast inputs realized once before plan)
        {
            let n = 1024usize;
            let a_data: Vec<f32> = (0..n * n).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
            let b_data: Vec<f32> = (0..n * n).map(|i| ((i % 89) as f32 - 44.0) * 0.01).collect();
            let a = Tensor::from_slice(&a_data).try_reshape([n as isize, n as isize]).unwrap().cast(DType::Float16);
            let b = Tensor::from_slice(&b_data).try_reshape([n as isize, n as isize]).unwrap().cast(DType::Float16);
            a.prepare().unwrap().execute().unwrap();
            b.prepare().unwrap().execute().unwrap();
            let c = a.matmul(&b).unwrap();
            let flops = 2.0 * (n as f64).powi(3);
            bench_plan("gemm_f16_1024x1024x1024", &c, flops, "FLOP", 3, 11);
        }

        // 3. Matvec f32
        for (k, n) in [(4096usize, 4096usize), (1536, 6144)] {
            let x_data: Vec<f32> = (0..k).map(|i| ((i % 53) as f32 - 26.0) * 0.01).collect();
            let w_data: Vec<f32> = (0..k * n).map(|i| ((i % 71) as f32 - 35.0) * 0.01).collect();
            let x = Tensor::from_slice(&x_data).try_reshape([1, k as isize]).unwrap();
            let w = Tensor::from_slice(&w_data).try_reshape([k as isize, n as isize]).unwrap();
            let y = x.matmul(&w).unwrap();
            let bytes = ((k + k * n + n) * 4) as f64;
            bench_plan(&format!("matvec_f32_1x{k}x{n}"), &y, bytes, "B", 5, 21);
        }

        // 4. Softmax f32 (256x1536)
        {
            let (m, n) = (256usize, 1536usize);
            let x_data: Vec<f32> = (0..m * n).map(|i| ((i % 61) as f32 - 30.0) * 0.05).collect();
            let x = Tensor::from_slice(&x_data).try_reshape([m as isize, n as isize]).unwrap();
            let y = x.softmax(-1).unwrap();
            let bytes = (2 * m * n * 4) as f64;
            bench_plan("softmax_f32_256x1536", &y, bytes, "B", 5, 25);
        }

        // 5. RMSNorm f32 (256x1536)
        {
            let (m, n) = (256usize, 1536usize);
            let x_data: Vec<f32> = (0..m * n).map(|i| ((i % 61) as f32 - 30.0) * 0.05).collect();
            let x = Tensor::from_slice(&x_data).try_reshape([m as isize, n as isize]).unwrap();
            let y = x.rms_norm(-1, 1e-5).unwrap();
            let bytes = (2 * m * n * 4) as f64;
            bench_plan("rmsnorm_f32_256x1536", &y, bytes, "B", 5, 25);
        }

        // 6. Elementwise SiLU f32 (4096x1536)
        {
            let (m, n) = (4096usize, 1536usize);
            let x_data: Vec<f32> = (0..m * n).map(|i| ((i % 61) as f32 - 30.0) * 0.05).collect();
            let x = Tensor::from_slice(&x_data).try_reshape([m as isize, n as isize]).unwrap();
            let y = x.silu().unwrap();
            let bytes = (2 * m * n * 4) as f64;
            bench_plan("silu_f32_4096x1536", &y, bytes, "B", 5, 21);
        }
    });
}
