//! nvCOMP 5.3 low-level batch codec experiment. Dynamic C ABI, no hard
//! dependency in zlib-rs or system linker modifications. Host input and output
//! times include PCIe copies, pointer-array upload and fixed-stride packing.
#[path = "nvcomp_batch/dma.rs"]
mod dma;
use libloading::Library;
use std::{
    error::Error, ffi::c_void, fs, marker::PhantomData, path::Path, ptr::NonNull, time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Ptr = *mut c_void;
const H2D: i32 = 1;
const D2H: i32 = 2;
const BATCH: usize = 24 * 1024 * 1024;
const MAX_TEMP: usize = 1536 * 1024 * 1024;

// Linux process CPU clock includes CUDA driver helper threads and excludes
// time spent asleep. Validation against the reference decoder is measured
// outside the codec boundaries.
#[repr(C)]
struct ProcessTimespec {
    seconds: i64,
    nanos: i64,
}
unsafe extern "C" {
    fn clock_gettime(clock: i32, time: *mut ProcessTimespec) -> i32;
}
fn cpu_ms() -> Result<f64> {
    let mut time = ProcessTimespec {
        seconds: 0,
        nanos: 0,
    };
    // SAFETY: Linux CLOCK_PROCESS_CPUTIME_ID and a valid writable timespec.
    if unsafe { clock_gettime(2, &mut time) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(time.seconds as f64 * 1000.0 + time.nanos as f64 / 1e6)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ZstdCompress {
    reserved: [u8; 64],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct LevelCompress {
    algorithm: i32,
    reserved: [u8; 60],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Decode {
    backend: i32,
    reserved: [u8; 60],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct DeflateDecode {
    backend: i32,
    sort: i32,
    reserved: [u8; 56],
}
#[repr(C)]
#[derive(Default)]
struct Alignment {
    input: usize,
    output: usize,
    temp: usize,
}
type Temp<T> = unsafe extern "C" fn(usize, usize, T, *mut usize, usize) -> i32;
type Align<T> = unsafe extern "C" fn(T, *mut Alignment) -> i32;
type Bound<T> = unsafe extern "C" fn(usize, T, *mut usize) -> i32;
type Compress<T> =
    unsafe extern "C" fn(Ptr, Ptr, usize, usize, Ptr, usize, Ptr, Ptr, T, Ptr, Ptr) -> i32;
type Decompress<T> =
    unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, usize, Ptr, usize, Ptr, T, Ptr, Ptr) -> i32;

struct Cuda {
    _lib: Library,
    malloc: unsafe extern "C" fn(*mut Ptr, usize) -> i32,
    free: unsafe extern "C" fn(Ptr) -> i32,
    memcpy: unsafe extern "C" fn(Ptr, *const c_void, usize, i32) -> i32,
    sync: unsafe extern "C" fn() -> i32,
}
fn check(status: i32, operation: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{operation} status {status}").into())
    }
}
impl Cuda {
    fn new(blocking: bool) -> Result<Self> {
        // SAFETY: CUDA 13 runtime stable signatures, library retained.
        unsafe {
            let lib = Library::new("libcudart.so.13")?;
            let set: libloading::Symbol<unsafe extern "C" fn(i32) -> i32> =
                lib.get(b"cudaSetDevice\0")?;
            if blocking {
                let flags: libloading::Symbol<unsafe extern "C" fn(u32) -> i32> =
                    lib.get(b"cudaSetDeviceFlags\0")?;
                // cudaDeviceScheduleBlockingSync: let the host sleep while
                // the device executes instead of burning a compiler core.
                check(flags(4), "cudaSetDeviceFlags(blocking)")?;
            }
            check(set(0), "cudaSetDevice")?;
            let malloc = *lib.get(b"cudaMalloc\0")?;
            let free = *lib.get(b"cudaFree\0")?;
            let memcpy = *lib.get(b"cudaMemcpy\0")?;
            let sync: unsafe extern "C" fn() -> i32 = *lib.get(b"cudaDeviceSynchronize\0")?;
            check(sync(), "CUDA initial synchronize")?;
            Ok(Self {
                _lib: lib,
                malloc,
                free,
                memcpy,
                sync,
            })
        }
    }
    fn alloc(&self, len: usize) -> Result<Buffer<'_>> {
        let mut p = std::ptr::null_mut();
        // SAFETY: out pointer is valid; allocation is released by Buffer.
        unsafe {
            check((self.malloc)(&mut p, len.max(1)), "cudaMalloc")?;
        }
        Ok(Buffer {
            cuda: self,
            ptr: NonNull::new(p).ok_or("null CUDA allocation")?,
            len: len.max(1),
        })
    }
    fn upload<T: Copy>(&self, values: &[T]) -> Result<Buffer<'_>> {
        let b = self.alloc(std::mem::size_of_val(values))?;
        b.write(values)?;
        Ok(b)
    }
    fn sync(&self) -> Result<()> {
        // SAFETY: the calling thread owns the selected CUDA runtime context.
        unsafe { check((self.sync)(), "cudaDeviceSynchronize") }
    }
}
struct Buffer<'a> {
    cuda: &'a Cuda,
    ptr: NonNull<c_void>,
    len: usize,
}
impl Buffer<'_> {
    fn p(&self) -> Ptr {
        self.ptr.as_ptr()
    }
    fn write<T: Copy>(&self, values: &[T]) -> Result<()> {
        let len = std::mem::size_of_val(values);
        if len > self.len {
            return Err("upload exceeds allocation".into());
        }
        // SAFETY: both ranges valid, synchronous host-to-device copy.
        if len > 0 {
            unsafe {
                check(
                    (self.cuda.memcpy)(self.p(), values.as_ptr().cast(), len, H2D),
                    "upload",
                )?;
            }
        }
        Ok(())
    }
    fn read<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); count];
        let len = std::mem::size_of_val(out.as_slice());
        if len > self.len {
            return Err("read exceeds allocation".into());
        }
        // SAFETY: ranges valid; only integer primitives are read by callers.
        if len > 0 {
            unsafe {
                check(
                    (self.cuda.memcpy)(out.as_mut_ptr().cast(), self.p(), len, D2H),
                    "download",
                )?;
            }
        }
        Ok(out)
    }
    fn addresses(&self, stride: usize, count: usize) -> Result<Vec<usize>> {
        if stride.checked_mul(count).ok_or("stride overflow")? > self.len {
            return Err("pointer array exceeds arena".into());
        }
        Ok((0..count).map(|i| self.p() as usize + i * stride).collect())
    }
}
impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        // SAFETY: unique live device allocation, all work synchronized by callers.
        unsafe {
            (self.cuda.free)(self.p());
        }
    }
}
struct Codec<'a, C, D> {
    _life: PhantomData<&'a Library>,
    calign: Align<C>,
    dalign: Align<D>,
    ctemp: Temp<C>,
    dtemp: Temp<D>,
    bound: Bound<C>,
    compress: Compress<C>,
    decompress: Decompress<D>,
    c: C,
    d: D,
}
impl<'a, C: Copy, D: Copy> Codec<'a, C, D> {
    fn new(lib: &'a Library, name: &str, c: C, d: D) -> Result<Self> {
        let symbol = |suffix: &str| format!("nvcompBatched{name}{suffix}\0");
        // SAFETY: caller supplies matching repr(C) options types from nvCOMP
        // 5.3 headers; the library outlives every copied function pointer.
        unsafe {
            Ok(Self {
                _life: PhantomData,
                calign: *lib.get(symbol("CompressGetRequiredAlignments").as_bytes())?,
                dalign: *lib.get(symbol("DecompressGetRequiredAlignments").as_bytes())?,
                ctemp: *lib.get(symbol("CompressGetTempSizeAsync").as_bytes())?,
                dtemp: *lib.get(symbol("DecompressGetTempSizeAsync").as_bytes())?,
                bound: *lib.get(symbol("CompressGetMaxOutputChunkSize").as_bytes())?,
                compress: *lib.get(symbol("CompressAsync").as_bytes())?,
                decompress: *lib.get(symbol("DecompressAsync").as_bytes())?,
                c,
                d,
            })
        }
    }
    fn measure(&self, cuda: &Cuda, parts: &[&[u8]], zstd: Option<&Library>) -> Result<Measure> {
        let cpu_start = cpu_ms()?;
        let prep_start = Instant::now();
        let count = parts.len();
        let size = parts.iter().map(|p| p.len()).max().ok_or("empty batch")?;
        let raw: usize = parts.iter().map(|p| p.len()).sum();
        let sizes: Vec<_> = parts.iter().map(|p| p.len()).collect();
        let mut ca = Alignment::default();
        let mut da = Alignment::default();
        let mut output_bound = 0;
        let mut ctemp = 0;
        let mut dtemp = 0;
        // SAFETY: options ABI checked; output pointers refer to stack locals.
        unsafe {
            check((self.calign)(self.c, &mut ca), "compress alignment")?;
            check((self.dalign)(self.d, &mut da), "decode alignment")?;
            check(
                (self.bound)(size, self.c, &mut output_bound),
                "compress bound",
            )?;
            check(
                (self.ctemp)(count, size, self.c, &mut ctemp, raw),
                "compress scratch",
            )?;
            check(
                (self.dtemp)(count, size, self.d, &mut dtemp, raw),
                "decode scratch",
            )?;
        }
        let scratch = ctemp.max(dtemp);
        if scratch > MAX_TEMP {
            return Err(format!("scratch too large: {scratch}").into());
        }
        if [ca.input, ca.output, ca.temp, da.input, da.output, da.temp]
            .iter()
            .any(|a| *a == 0 || !a.is_power_of_two() || *a > 256)
        {
            return Err("unsupported device alignment".into());
        }
        let in_stride = size.next_multiple_of(ca.input.max(da.output).max(16));
        let out_stride = output_bound.next_multiple_of(ca.output.max(da.input).max(16));
        let mut host = vec![0u8; count * in_stride];
        for (i, p) in parts.iter().enumerate() {
            host[i * in_stride..i * in_stride + p.len()].copy_from_slice(p);
        }
        let preparation = prep_start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        let input = cuda.upload(&host)?;
        let output = cuda.alloc(count * out_stride)?;
        let restored = cuda.alloc(count * in_stride)?;
        let temp = cuda.alloc(scratch)?;
        let input_ptrs = cuda.upload(&input.addresses(in_stride, count)?)?;
        let output_ptrs = cuda.upload(&output.addresses(out_stride, count)?)?;
        let restored_ptrs = cuda.upload(&restored.addresses(in_stride, count)?)?;
        let input_sizes = cuda.upload(&sizes)?;
        let output_sizes = cuda.alloc(count * std::mem::size_of::<usize>())?;
        let actual = cuda.alloc(count * std::mem::size_of::<usize>())?;
        let statuses = cuda.alloc(count * std::mem::size_of::<i32>())?;
        let t = Instant::now();
        // SAFETY: each pointer array lives on the device; slices have disjoint
        // strides, alignments and capacities checked against codec queries.
        unsafe {
            check(
                (self.compress)(
                    input_ptrs.p(),
                    input_sizes.p(),
                    size,
                    count,
                    temp.p(),
                    ctemp,
                    output_ptrs.p(),
                    output_sizes.p(),
                    self.c,
                    statuses.p(),
                    std::ptr::null_mut(),
                ),
                "nvCOMP compress",
            )?;
        }
        cuda.sync()?;
        let encode_kernel = t.elapsed().as_secs_f64() * 1000.0;
        let output_lengths = output_sizes.read::<usize>(count)?;
        let compress_status = statuses.read::<i32>(count)?;
        if compress_status.iter().any(|s| *s != 0)
            || output_lengths.iter().any(|n| *n > output_bound || *n == 0)
        {
            return Err(format!("compression failure statuses={compress_status:?}").into());
        }
        // Host boundary: copy compressed slots back to host memory.
        // Fixed-stride output slots are copied in one transfer (conservative
        // PCIe accounting); each frame's logical bytes alone are stored.
        let compressed = output.read::<u8>(count * out_stride)?;
        let encode_cold = start.elapsed().as_secs_f64() * 1000.0;
        let encode_cpu = cpu_ms()? - cpu_start;
        let stored = output_lengths
            .iter()
            .zip(&sizes)
            .map(|(encoded, raw)| (*encoded).min(*raw))
            .sum::<usize>()
            + 8 * count;
        if let Some(zstd) = zstd {
            // SAFETY: libzstd stable C ABI; each output slice valid and exact
            // lengths supplied; cross-check independent standard frame decoder.
            unsafe {
                let decode: libloading::Symbol<
                    unsafe extern "C" fn(*mut u8, usize, *const u8, usize) -> usize,
                > = zstd.get(b"ZSTD_decompress\0")?;
                let is_error: libloading::Symbol<unsafe extern "C" fn(usize) -> u32> =
                    zstd.get(b"ZSTD_isError\0")?;
                for (i, p) in parts.iter().enumerate() {
                    let mut bytes = vec![0; p.len()];
                    let frame = &compressed[i * out_stride..i * out_stride + output_lengths[i]];
                    let n = decode(bytes.as_mut_ptr(), bytes.len(), frame.as_ptr(), frame.len());
                    if is_error(n) != 0 || n != p.len() || bytes != *p {
                        return Err("standard CPU Zstd cross-decode failed".into());
                    }
                }
            }
        }
        let decode_frames =
            |compressed: &[u8], output_lengths: &[usize]| -> Result<(f64, f64, f64)> {
                let cpu_start = cpu_ms()?;
                let start = Instant::now();
                // The receiver needs both compressed contents and frame lengths.
                output.write(compressed)?;
                output_sizes.write(output_lengths)?;
                let t = Instant::now();
                // SAFETY: generated frames, checked sizes, disjoint output
                // allocations of exactly the declared decompressed lengths.
                unsafe {
                    check(
                        (self.decompress)(
                            output_ptrs.p(),
                            output_sizes.p(),
                            input_sizes.p(),
                            actual.p(),
                            count,
                            temp.p(),
                            dtemp,
                            restored_ptrs.p(),
                            self.d,
                            statuses.p(),
                            std::ptr::null_mut(),
                        ),
                        "nvCOMP decompress",
                    )?;
                }
                cuda.sync()?;
                let kernel = t.elapsed().as_secs_f64() * 1000.0;
                let lengths = actual.read::<usize>(count)?;
                let status = statuses.read::<i32>(count)?;
                let decoded = restored.read::<u8>(count * in_stride)?;
                let wall = start.elapsed().as_secs_f64() * 1000.0;
                let cpu = cpu_ms()? - cpu_start;
                if lengths != sizes || status.iter().any(|s| *s != 0) {
                    return Err(format!("decode failure statuses={status:?}").into());
                }
                for (i, p) in parts.iter().enumerate() {
                    if decoded[i * in_stride..i * in_stride + p.len()] != **p {
                        return Err("GPU roundtrip mismatch".into());
                    }
                }
                Ok((kernel, wall, cpu))
            };
        let (decode_kernel, decode_cold, decode_cpu) = decode_frames(&compressed, &output_lengths)?;
        // The sender may be a CPU-only host. Test the GPU decoder against
        // actual standard Zstd L1 frames too, excluding CPU generation.
        let (cpu_decode_kernel, cpu_decode_cold, cpu_decode_cpu) = if let Some(zstd) = zstd {
            let mut cpu_frames = vec![0u8; count * out_stride];
            let mut lengths = Vec::with_capacity(count);
            // SAFETY: libzstd C ABI, source and destination ranges valid.
            unsafe {
                let compress: libloading::Symbol<
                    unsafe extern "C" fn(*mut u8, usize, *const u8, usize, i32) -> usize,
                > = zstd.get(b"ZSTD_compress\0")?;
                let is_error: libloading::Symbol<unsafe extern "C" fn(usize) -> u32> =
                    zstd.get(b"ZSTD_isError\0")?;
                for (i, part) in parts.iter().enumerate() {
                    let slot = &mut cpu_frames[i * out_stride..(i + 1) * out_stride];
                    let n = compress(slot.as_mut_ptr(), slot.len(), part.as_ptr(), part.len(), 1);
                    if is_error(n) != 0 || n > slot.len() {
                        return Err("CPU frame exceeds GPU slot".into());
                    }
                    lengths.push(n);
                }
            }
            decode_frames(&cpu_frames, &lengths)?
        } else {
            (0.0, 0.0, 0.0)
        };
        // Count CUDA release overhead separately, not reference-validation CPU.
        let cleanup_start = cpu_ms()?;
        drop((
            statuses,
            actual,
            output_sizes,
            input_sizes,
            restored_ptrs,
            output_ptrs,
            input_ptrs,
            temp,
            restored,
            output,
            input,
        ));
        let cleanup_cpu = cpu_ms()? - cleanup_start;
        Ok(Measure {
            stored,
            raw,
            frames: count,
            encode_kernel,
            encode_cold,
            decode_kernel,
            decode_cold,
            preparation,
            encode_cpu,
            decode_cpu,
            cpu_decode_kernel,
            cpu_decode_cold,
            cpu_decode_cpu,
            cleanup_cpu,
            scratch,
        })
    }
}
#[derive(Default)]
struct Measure {
    stored: usize,
    raw: usize,
    frames: usize,
    encode_kernel: f64,
    encode_cold: f64,
    decode_kernel: f64,
    decode_cold: f64,
    preparation: f64,
    encode_cpu: f64,
    decode_cpu: f64,
    cpu_decode_kernel: f64,
    cpu_decode_cold: f64,
    cpu_decode_cpu: f64,
    cleanup_cpu: f64,
    scratch: usize,
}
impl Measure {
    fn add(&mut self, x: Self) {
        self.stored += x.stored;
        self.raw += x.raw;
        self.frames += x.frames;
        self.encode_kernel += x.encode_kernel;
        self.encode_cold += x.encode_cold;
        self.decode_kernel += x.decode_kernel;
        self.decode_cold += x.decode_cold;
        self.preparation += x.preparation;
        self.encode_cpu += x.encode_cpu;
        self.decode_cpu += x.decode_cpu;
        self.cpu_decode_kernel += x.cpu_decode_kernel;
        self.cpu_decode_cold += x.cpu_decode_cold;
        self.cpu_decode_cpu += x.cpu_decode_cpu;
        self.cleanup_cpu += x.cleanup_cpu;
        self.scratch = self.scratch.max(x.scratch);
    }
}
fn run<C: Copy, D: Copy>(
    codec: &Codec<C, D>,
    cuda: &Cuda,
    parts: &[&[u8]],
    zstd: Option<&Library>,
    max_frames: usize,
) -> Result<Measure> {
    let mut total = Measure::default();
    let mut start = 0;
    while start < parts.len() {
        let mut end = start;
        let mut sum = 0;
        while end < parts.len() && end - start < max_frames && sum + parts[end].len() <= BATCH {
            sum += parts[end].len();
            end += 1;
        }
        if end == start {
            return Err("chunk too large".into());
        }
        total.add(codec.measure(cuda, &parts[start..end], zstd)?);
        start = end;
    }
    Ok(total)
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|s| s == "dma") {
        args.next();
        return dma::main_dma(args);
    }
    let libpath = args.next().ok_or("absolute libnvcomp path")?;
    let manifest = args.next().ok_or("manifest of target file paths")?;
    let chunk: usize = args.next().ok_or("chunk bytes")?.parse()?;
    let rounds: usize = args.next().ok_or("rounds")?.parse()?;
    let profiles = args
        .next()
        .unwrap_or_else(|| "zstd,gdeflate1,gdeflate4,deflate1,deflate4".into());
    let packing = args.next().unwrap_or_else(|| "independent".into());
    let max_frames: usize = args.next().map_or(Ok(usize::MAX), |s| s.parse())?;
    let sync_mode = args.next().unwrap_or_else(|| "blocking".into());
    if max_frames == 0 || !matches!(sync_mode.as_str(), "blocking" | "auto") {
        return Err("invalid max_frames/sync mode".into());
    }
    if !matches!(chunk, 16384 | 65536 | 262144 | 1048576) || rounds == 0 {
        return Err("unsupported chunk/rounds".into());
    }
    let manifest = fs::read_to_string(manifest)?;
    let mut data = Vec::new();
    for row in manifest.lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let path = if fields.len() >= 2 {
            fields[1]
        } else {
            fields[0]
        };
        let bytes = fs::read(Path::new(path))?;
        if !bytes.is_empty() {
            data.push(bytes);
        }
    }
    let blobs = data.len();
    let arena = if packing == "packed" {
        Some(data.concat())
    } else if packing == "independent" {
        None
    } else {
        return Err("invalid packing".into());
    };
    let parts: Vec<&[u8]> = if let Some(arena) = &arena {
        arena.chunks(chunk).collect()
    } else {
        data.iter().flat_map(|bytes| bytes.chunks(chunk)).collect()
    };
    let cuda = Cuda::new(sync_mode == "blocking")?;
    // SAFETY: explicitly selected vendor library, retained through measurements.
    let lib = unsafe { Library::new(libpath)? };
    let zstd = unsafe { Library::new("libzstd.so.1")? };
    let decode = Decode {
        backend: 0,
        reserved: [0; 60],
    };
    let deflate_decode = DeflateDecode {
        backend: 0,
        sort: 0,
        reserved: [0; 56],
    };
    println!(
        "profile,packing,chunk,round,blobs,frames,raw_bytes,stored_bytes,encode_kernel_ms,encode_cold_ms,decode_kernel_ms,decode_cold_ms,peak_scratch_bytes,max_frames,sync_mode,prepare_ms,encode_cpu_ms,decode_cpu_ms,cpu_frame_decode_kernel_ms,cpu_frame_decode_cold_ms,cpu_frame_decode_cpu_ms,cleanup_cpu_ms"
    );
    for round in 0..rounds {
        for profile in profiles.split(',') {
            let m = if profile == "zstd" {
                let codec = Codec::new(&lib, "Zstd", ZstdCompress { reserved: [0; 64] }, decode)?;
                run(&codec, &cuda, &parts, Some(&zstd), max_frames)?
            } else if let Some(level) = profile.strip_prefix("gdeflate") {
                let codec = Codec::new(
                    &lib,
                    "Gdeflate",
                    LevelCompress {
                        algorithm: level.parse()?,
                        reserved: [0; 60],
                    },
                    decode,
                )?;
                run(&codec, &cuda, &parts, None, max_frames)?
            } else if let Some(level) = profile.strip_prefix("deflate") {
                let codec = Codec::new(
                    &lib,
                    "Deflate",
                    LevelCompress {
                        algorithm: level.parse()?,
                        reserved: [0; 60],
                    },
                    deflate_decode,
                )?;
                run(&codec, &cuda, &parts, None, max_frames)?
            } else {
                return Err("unknown codec".into());
            };
            println!(
                "{profile},{packing},{chunk},{round},{blobs},{},{},{},{:.3},{:.3},{:.3},{:.3},{},{max_frames},{sync_mode},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
                m.frames,
                m.raw,
                m.stored + 32 * blobs,
                m.encode_kernel,
                m.encode_cold,
                m.decode_kernel,
                m.decode_cold,
                m.scratch,
                m.preparation,
                m.encode_cpu,
                m.decode_cpu,
                m.cpu_decode_kernel,
                m.cpu_decode_cold,
                m.cpu_decode_cpu,
                m.cleanup_cpu
            );
        }
    }
    Ok(())
}
