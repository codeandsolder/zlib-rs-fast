//! Portable CubeCL transform on native CAS data. This measures the runtime,
//! not compression ratio or filesystem/GPU codec throughput.
use cubecl::{
    Device,
    device::{CudaDevice, WgpuBackend, WgpuDevice, WgpuDeviceKind},
    prelude::*,
    server::Handle,
};
use cubecl_environment::bytes::Bytes;
use std::{error::Error, fs, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
#[repr(C)]
struct Timespec {
    seconds: i64,
    nanos: i64,
}
unsafe extern "C" {
    fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
}
fn cpu_ms() -> Result<f64> {
    let mut t = Timespec {
        seconds: 0,
        nanos: 0,
    };
    // SAFETY: Linux process CPU clock and valid writable timespec.
    if unsafe { clock_gettime(2, &mut t) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(t.seconds as f64 * 1000.0 + t.nanos as f64 / 1e6)
}
#[cube(launch_unchecked)]
fn transform(input: &[u32], output: &mut [u32]) {
    let i = ABSOLUTE_POS as usize;
    if i < input.len() {
        output[i] = input[i] ^ 0xa5a5a5a5u32;
    }
}
fn launch(client: &Client, input: &Handle, output: &Handle, size: usize) {
    let words = size / 4;
    // SAFETY: buffers contain exactly words u32s and kernel checks bounds.
    unsafe {
        transform::launch_unchecked(
            client,
            CubeCount::Static(words.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(input.clone(), words),
            BufferArg::from_raw_parts(output.clone(), words),
        )
    }
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let kind = args.next().ok_or("cuda|integrated|discrete")?;
    let manifest = args.next().ok_or("manifest of real CAS paths")?;
    let mib: usize = args.next().ok_or("batch MiB")?.parse()?;
    let rounds: usize = args.next().ok_or("rounds")?.parse()?;
    if !(1..=24).contains(&mib) || rounds == 0 {
        return Err("invalid size/rounds".into());
    }
    let device = match kind.as_str() {
        "cuda" => Device::Cuda(CudaDevice::default()),
        "integrated" => {
            Device::Wgpu(WgpuDevice::new(WgpuDeviceKind::IntegratedGpu(0)).on(WgpuBackend::Vulkan))
        }
        "discrete" => {
            Device::Wgpu(WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(0)).on(WgpuBackend::Vulkan))
        }
        _ => return Err("unknown backend".into()),
    };
    let t = Instant::now();
    let client = device.client();
    eprintln!(
        "runtime {} initialization {:.3}ms",
        client.name(),
        t.elapsed().as_secs_f64() * 1000.
    );
    let paths = fs::read_to_string(manifest)?;
    let mut data = Vec::new();
    for path in paths.lines() {
        data.extend_from_slice(&fs::read(path)?);
    }
    let total = data.len();
    let width = mib * 1024 * 1024;
    let mut input_data = Vec::new();
    for bytes in data.chunks(width) {
        let mut v = vec![0u8; width];
        v[..bytes.len()].copy_from_slice(bytes);
        input_data.push(v);
    }
    let input = client.empty(width);
    let output = client.empty(width);
    let mut sample = Bytes::from_bytes_vec(input_data[0].clone());
    let before = sample.property();
    client.staging(std::iter::once(&mut sample), false);
    eprintln!("staging property {before:?} -> {:?}", sample.property());
    client.write(&input, sample);
    launch(&client, &input, &output, width);
    let got = client
        .read_one(output.clone())
        .map_err(|e| format!("{e:?}"))?;
    eprintln!("readback allocation {:?}", got.property());
    assert!(
        input_data[0]
            .iter()
            .zip(got.iter())
            .all(|(&x, &y)| x ^ 0xa5 == y)
    );
    drop(got);
    println!("backend,mode,round,batch_bytes,raw_bytes,padded_bytes,batches,wall_ms,cpu_ms");
    for mode in ["resident", "normal", "staged"] {
        // Validate every exact batch in nonresident modes separately.
        for verify_round in 0..=rounds {
            let verify = verify_round == 0;
            let start = Instant::now();
            let c = cpu_ms()?;
            for v in &input_data {
                if mode != "resident" {
                    let mut b = Bytes::from_bytes_vec(v.clone());
                    if mode == "staged" {
                        client.staging(std::iter::once(&mut b), false);
                    }
                    client.write(&input, b);
                }
                launch(&client, &input, &output, width);
                if mode == "resident" {
                    cubecl::future::block_on(client.sync_buffers([&output]))
                        .map_err(|e| format!("{e:?}"))?;
                } else {
                    let got = client
                        .read_one(output.clone())
                        .map_err(|e| format!("{e:?}"))?;
                    if verify && !v.iter().zip(got.iter()).all(|(&x, &y)| x ^ 0xa5 == y) {
                        return Err("transform mismatch".into());
                    }
                }
            }
            if !verify {
                println!(
                    "{kind},{mode},{},{width},{total},{},{},{:.3},{:.3}",
                    verify_round - 1,
                    width * input_data.len(),
                    input_data.len(),
                    start.elapsed().as_secs_f64() * 1000.,
                    cpu_ms()? - c
                );
            }
        }
    }
    Ok(())
}
