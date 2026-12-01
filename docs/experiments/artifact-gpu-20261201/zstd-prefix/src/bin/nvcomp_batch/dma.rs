//! Persistent CUDA arenas and pinned DMA pipeline, with exact-size transfers.
//! This is an experiment on verified local input, not a network parser.
use super::*;
use std::{ffi::c_char, os::unix::fs::FileExt};

const PACK: &str = r#"
extern "C" __global__ void rearrange(
    const unsigned char* src, unsigned char* dst,
    const unsigned long long* sizes, unsigned long long stride,
    unsigned int count, unsigned int unpack) {
    unsigned int i = blockIdx.x;
    if (i >= count) return;
    __shared__ unsigned long long offset;
    if (threadIdx.x == 0) {
        unsigned long long sum = 0;
        for (unsigned int j = 0; j < i; ++j) sum += sizes[j];
        offset = sum;
    }
    __syncthreads();
    unsigned long long a = unpack ? offset : i * stride;
    unsigned long long b = unpack ? i * stride : offset;
    for (unsigned long long j = threadIdx.x; j < sizes[i]; j += blockDim.x)
        dst[b+j] = src[a+j];
}
"#;
type CopyAsync = unsafe extern "C" fn(Ptr, *const c_void, usize, i32, Ptr) -> i32;
type Create = unsafe extern "C" fn(*mut Ptr, u32) -> i32;
type Unary = unsafe extern "C" fn(Ptr) -> i32;
#[repr(C)]
struct CopyAttributes {
    source_order: i32,
    source_location: [i32; 2],
    destination_location: [i32; 2],
    flags: u32,
}
type CopyBatch = unsafe extern "C" fn(
    *const Ptr,
    *const Ptr,
    *const usize,
    usize,
    *mut CopyAttributes,
    *mut usize,
    usize,
    Ptr,
) -> i32;

struct Api<'a> {
    cuda: &'a Cuda,
    alloc_host: unsafe extern "C" fn(*mut Ptr, usize, u32) -> i32,
    free_host: Unary,
    copy: CopyAsync,
    batch: CopyBatch,
    stream_create: Create,
    stream_destroy: Unary,
    stream_sync: Unary,
    event_create: Create,
    event_destroy: Unary,
    event_record: unsafe extern "C" fn(Ptr, Ptr) -> i32,
    event_sync: Unary,
}
impl<'a> Api<'a> {
    fn new(cuda: &'a Cuda) -> Result<Self> {
        // SAFETY: CUDA runtime signatures; the owning library remains live.
        unsafe {
            let l = &cuda._lib;
            Ok(Self {
                cuda,
                alloc_host: *l.get(b"cudaHostAlloc\0")?,
                free_host: *l.get(b"cudaFreeHost\0")?,
                copy: *l.get(b"cudaMemcpyAsync\0")?,
                batch: *l.get(b"cudaMemcpyBatchAsync\0")?,
                stream_create: *l.get(b"cudaStreamCreateWithFlags\0")?,
                stream_destroy: *l.get(b"cudaStreamDestroy\0")?,
                stream_sync: *l.get(b"cudaStreamSynchronize\0")?,
                event_create: *l.get(b"cudaEventCreateWithFlags\0")?,
                event_destroy: *l.get(b"cudaEventDestroy\0")?,
                event_record: *l.get(b"cudaEventRecord\0")?,
                event_sync: *l.get(b"cudaEventSynchronize\0")?,
            })
        }
    }
    fn pinned(&self, len: usize) -> Result<Pinned<'_>> {
        let mut p = std::ptr::null_mut();
        // SAFETY: unique allocation, initialize before providing Rust slices.
        unsafe {
            check((self.alloc_host)(&mut p, len, 0), "cudaHostAlloc")?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, len);
        }
        Ok(Pinned {
            api: self,
            ptr: NonNull::new(p).ok_or("null pinned buffer")?,
            len,
        })
    }
    fn stream(&self) -> Result<Stream<'_>> {
        let mut p = std::ptr::null_mut();
        // SAFETY: CUDA initializes valid stream; 1 = nonblocking stream.
        unsafe {
            check((self.stream_create)(&mut p, 1), "create stream")?;
        }
        Ok(Stream { api: self, p })
    }
    fn event(&self) -> Result<Event<'_>> {
        let mut p = std::ptr::null_mut();
        // SAFETY: blocking synchronization and timing disabled.
        unsafe {
            check((self.event_create)(&mut p, 3), "create event")?;
        }
        Ok(Event { api: self, p })
    }
    fn transfer(&self, dst: Ptr, src: Ptr, len: usize, direction: i32, stream: Ptr) -> Result<()> {
        if len != 0 {
            // SAFETY: call sites own pinned/device ranges through stream completion.
            unsafe {
                check(
                    (self.copy)(dst, src, len, direction, stream),
                    "cudaMemcpyAsync",
                )?;
            }
        }
        Ok(())
    }
    fn transfer_batch(
        &self,
        dst: Ptr,
        src: Ptr,
        lengths: &[usize],
        stride: usize,
        to_slots: bool,
        stream: Ptr,
    ) -> Result<()> {
        let mut dests = Vec::with_capacity(lengths.len());
        let mut sources = Vec::with_capacity(lengths.len());
        let mut packed = 0;
        for (i, &n) in lengths.iter().enumerate() {
            let (a, b) = if to_slots {
                (i * stride, packed)
            } else {
                (packed, i * stride)
            };
            dests.push(offset(dst, a));
            sources.push(offset(src, b));
            packed += n;
        }
        let mut attrs = CopyAttributes {
            source_order: 1,
            source_location: [0; 2],
            destination_location: [0; 2],
            flags: 1,
        };
        let mut first = 0;
        // SAFETY: independent nonoverlapping copies, pointer arrays consumed
        // by the API, source/destination allocations held until completion.
        unsafe {
            check(
                (self.batch)(
                    dests.as_ptr(),
                    sources.as_ptr(),
                    lengths.as_ptr(),
                    lengths.len(),
                    &mut attrs,
                    &mut first,
                    1,
                    stream,
                ),
                "cudaMemcpyBatchAsync",
            )
        }
    }
}
struct Pinned<'a> {
    api: &'a Api<'a>,
    ptr: NonNull<c_void>,
    len: usize,
}
impl Pinned<'_> {
    fn p(&self) -> Ptr {
        self.ptr.as_ptr()
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: allocation initialized; called only when no DMA writes are pending.
        unsafe { std::slice::from_raw_parts(self.p().cast(), self.len) }
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: unique access, slot is idle.
        unsafe { std::slice::from_raw_parts_mut(self.p().cast(), self.len) }
    }
    fn set_sizes(&mut self, values: impl Iterator<Item = usize>) {
        for (slot, value) in self.bytes_mut().chunks_exact_mut(8).zip(values) {
            slot.copy_from_slice(&(value as u64).to_ne_bytes());
        }
    }
    fn sizes(&self, count: usize) -> Vec<usize> {
        self.bytes()[..8 * count]
            .chunks_exact(8)
            .map(|x| u64::from_ne_bytes(x.try_into().expect("8 byte metadata")) as usize)
            .collect()
    }
}
impl Drop for Pinned<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.api.free_host)(self.p());
        }
    }
}
struct Stream<'a> {
    api: &'a Api<'a>,
    p: Ptr,
}
impl Drop for Stream<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.api.stream_sync)(self.p);
            (self.api.stream_destroy)(self.p);
        }
    }
}
struct Event<'a> {
    api: &'a Api<'a>,
    p: Ptr,
}
impl Event<'_> {
    fn record(&self, s: &Stream<'_>) -> Result<()> {
        unsafe { check((self.api.event_record)(self.p, s.p), "record event") }
    }
    fn wait(&self) -> Result<()> {
        unsafe { check((self.api.event_sync)(self.p), "wait event") }
    }
}
impl Drop for Event<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.api.event_destroy)(self.p);
        }
    }
}
type Launch =
    unsafe extern "C" fn(Ptr, u32, u32, u32, u32, u32, u32, u32, Ptr, *mut Ptr, *mut Ptr) -> i32;
struct Rearrange {
    _driver: Library,
    module: Ptr,
    function: Ptr,
    launch: Launch,
    unload: Unary,
}
impl Rearrange {
    fn new() -> Result<Self> {
        // SAFETY: compile a fixed kernel using the installed NVRTC ABI;
        // load it in the runtime's already selected primary context.
        unsafe {
            let rtc = Library::new("libnvrtc.so.13")?;
            let create: libloading::Symbol<
                unsafe extern "C" fn(
                    *mut Ptr,
                    *const c_char,
                    *const c_char,
                    i32,
                    *const *const c_char,
                    *const *const c_char,
                ) -> i32,
            > = rtc.get(b"nvrtcCreateProgram\0")?;
            let compile: libloading::Symbol<
                unsafe extern "C" fn(Ptr, i32, *const *const c_char) -> i32,
            > = rtc.get(b"nvrtcCompileProgram\0")?;
            let size: libloading::Symbol<unsafe extern "C" fn(Ptr, *mut usize) -> i32> =
                rtc.get(b"nvrtcGetCUBINSize\0")?;
            let get: libloading::Symbol<unsafe extern "C" fn(Ptr, *mut c_char) -> i32> =
                rtc.get(b"nvrtcGetCUBIN\0")?;
            let destroy: libloading::Symbol<unsafe extern "C" fn(*mut Ptr) -> i32> =
                rtc.get(b"nvrtcDestroyProgram\0")?;
            let source = std::ffi::CString::new(PACK)?;
            let mut prog = std::ptr::null_mut();
            check(
                create(
                    &mut prog,
                    source.as_ptr(),
                    c"rearrange.cu".as_ptr(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                ),
                "NVRTC program",
            )?;
            let options = [c"--gpu-architecture=sm_75".as_ptr()];
            let image = (|| {
                check(compile(prog, 1, options.as_ptr()), "NVRTC compile")?;
                let mut n = 0;
                check(size(prog, &mut n), "NVRTC CUBIN size")?;
                let mut image = vec![0u8; n];
                check(get(prog, image.as_mut_ptr().cast()), "NVRTC CUBIN")?;
                Ok::<_, Box<dyn Error>>(image)
            })();
            check(destroy(&mut prog), "NVRTC destroy")?;
            let image = image?;
            let driver = Library::new("libcuda.so.1")?;
            let load: libloading::Symbol<unsafe extern "C" fn(*mut Ptr, *const c_void) -> i32> =
                driver.get(b"cuModuleLoadData\0")?;
            let function: libloading::Symbol<
                unsafe extern "C" fn(*mut Ptr, Ptr, *const c_char) -> i32,
            > = driver.get(b"cuModuleGetFunction\0")?;
            let unload: Unary = *driver.get(b"cuModuleUnload\0")?;
            let launch: Launch = *driver.get(b"cuLaunchKernel\0")?;
            let mut module = std::ptr::null_mut();
            check(
                load(&mut module, image.as_ptr().cast()),
                "load kernel module",
            )?;
            let mut f = std::ptr::null_mut();
            if let Err(e) = check(
                function(&mut f, module, c"rearrange".as_ptr()),
                "load kernel function",
            ) {
                unload(module);
                return Err(e);
            }
            Ok(Self {
                _driver: driver,
                module,
                function: f,
                launch,
                unload,
            })
        }
    }
    fn run(
        &self,
        mut src: Ptr,
        mut dst: Ptr,
        mut sizes: Ptr,
        stride: usize,
        count: usize,
        unpack: bool,
        stream: Ptr,
    ) -> Result<()> {
        let mut stride = stride as u64;
        let mut count = u32::try_from(count)?;
        let mut unpack = u32::from(unpack);
        let mut args = [
            (&mut src as *mut Ptr).cast(),
            (&mut dst as *mut Ptr).cast(),
            (&mut sizes as *mut Ptr).cast(),
            (&mut stride as *mut u64).cast(),
            (&mut count as *mut u32).cast(),
            (&mut unpack as *mut u32).cast(),
        ];
        // SAFETY: arguments are copied at launch, sizes and buffers live until completion.
        unsafe {
            check(
                (self.launch)(
                    self.function,
                    count,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "pack/unpack kernel",
            )
        }
    }
}
impl Drop for Rearrange {
    fn drop(&mut self) {
        unsafe {
            (self.unload)(self.module);
        }
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Slots,
    Precise,
    Batched,
    Packed,
}
impl Mode {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "slots" => Ok(Self::Slots),
            "precise" => Ok(Self::Precise),
            "batched" => Ok(Self::Batched),
            "packed" => Ok(Self::Packed),
            _ => Err("unknown DMA mode".into()),
        }
    }
}

struct Geometry {
    plain: usize,
    encoded: usize,
    bound: usize,
    ctemp: usize,
    dtemp: usize,
    count: usize,
    chunk: usize,
}
impl Geometry {
    fn new(codec: &Codec<'_, ZstdCompress, Decode>, count: usize, chunk: usize) -> Result<Self> {
        let mut ca = Alignment::default();
        let mut da = Alignment::default();
        let mut bound = 0;
        let mut ctemp = 0;
        let mut dtemp = 0;
        unsafe {
            check((codec.calign)(codec.c, &mut ca), "compress alignment")?;
            check((codec.dalign)(codec.d, &mut da), "decode alignment")?;
            check((codec.bound)(chunk, codec.c, &mut bound), "compress bound")?;
            check(
                (codec.ctemp)(count, chunk, codec.c, &mut ctemp, count * chunk),
                "compress scratch",
            )?;
            check(
                (codec.dtemp)(count, chunk, codec.d, &mut dtemp, count * chunk),
                "decode scratch",
            )?;
        }
        if ctemp.max(dtemp) > MAX_TEMP
            || [ca.input, ca.output, ca.temp, da.input, da.output, da.temp]
                .iter()
                .any(|a| !a.is_power_of_two() || *a > 256)
        {
            return Err("unsupported workspace/alignment".into());
        }
        Ok(Self {
            plain: chunk.next_multiple_of(ca.input.max(da.output).max(16)),
            encoded: bound.next_multiple_of(ca.output.max(da.input).max(16)),
            bound,
            ctemp,
            dtemp,
            count,
            chunk,
        })
    }
}
fn offset(p: Ptr, n: usize) -> Ptr {
    p.cast::<u8>().wrapping_add(n).cast()
}
struct Frame<'a> {
    plain: &'a [u8],
    encoded: Vec<u8>,
    file: &'a fs::File,
    offset: u64,
}
struct Slot<'a> {
    // Field order: synchronize stream before releasing any buffers, even on error.
    stream: Stream<'a>,
    event: Event<'a>,
    input: Pinned<'a>,
    output: Pinned<'a>,
    plain_sizes: Pinned<'a>,
    encoded_sizes: Pinned<'a>,
    result_sizes: Pinned<'a>,
    status: Pinned<'a>,
    plain: Buffer<'a>,
    encoded: Buffer<'a>,
    packed: Buffer<'a>,
    temp: Buffer<'a>,
    plain_ptrs: Buffer<'a>,
    encoded_ptrs: Buffer<'a>,
    d_plain_sizes: Buffer<'a>,
    d_encoded_sizes: Buffer<'a>,
    d_actual: Buffer<'a>,
    d_status: Buffer<'a>,
    count: usize,
    lengths: Vec<usize>,
    h2d: usize,
    d2h: usize,
}
impl<'a> Slot<'a> {
    fn new(api: &'a Api<'a>, g: &Geometry) -> Result<Self> {
        let len = g.plain.max(g.encoded) * g.count;
        let plain = api.cuda.alloc(g.plain * g.count)?;
        let encoded = api.cuda.alloc(g.encoded * g.count)?;
        let plain_ptrs = api.cuda.upload(&plain.addresses(g.plain, g.count)?)?;
        let encoded_ptrs = api.cuda.upload(&encoded.addresses(g.encoded, g.count)?)?;
        Ok(Self {
            stream: api.stream()?,
            event: api.event()?,
            input: api.pinned(len)?,
            output: api.pinned(len)?,
            plain_sizes: api.pinned(8 * g.count)?,
            encoded_sizes: api.pinned(8 * g.count)?,
            result_sizes: api.pinned(8 * g.count)?,
            status: api.pinned(4 * g.count)?,
            plain,
            encoded,
            packed: api.cuda.alloc(len)?,
            temp: api.cuda.alloc(g.ctemp.max(g.dtemp))?,
            plain_ptrs,
            encoded_ptrs,
            d_plain_sizes: api.cuda.alloc(8 * g.count)?,
            d_encoded_sizes: api.cuda.alloc(8 * g.count)?,
            d_actual: api.cuda.alloc(8 * g.count)?,
            d_status: api.cuda.alloc(4 * g.count)?,
            count: 0,
            lengths: Vec::new(),
            h2d: 0,
            d2h: 0,
        })
    }
    fn submit(
        &mut self,
        codec: &Codec<'_, ZstdCompress, Decode>,
        g: &Geometry,
        kernel: &Rearrange,
        mode: Mode,
        frames: &[Frame<'_>],
        decode: bool,
        file_input: bool,
    ) -> Result<()> {
        self.count = frames.len();
        self.lengths.clear();
        self.h2d = 0;
        self.d2h = 0;
        let api = self.stream.api;
        let s = self.stream.p;
        let n = self.count;
        let (target, stride, size_ptr) = if decode {
            (self.encoded.p(), g.encoded, self.d_encoded_sizes.p())
        } else {
            (self.plain.p(), g.plain, self.d_plain_sizes.p())
        };
        self.plain_sizes
            .set_sizes(frames.iter().map(|f| f.plain.len()));
        api.transfer(self.d_plain_sizes.p(), self.plain_sizes.p(), 8 * n, H2D, s)?;
        if decode {
            self.encoded_sizes
                .set_sizes(frames.iter().map(|f| f.encoded.len()));
            api.transfer(
                self.d_encoded_sizes.p(),
                self.encoded_sizes.p(),
                8 * n,
                H2D,
                s,
            )?;
        }
        let mut packed = 0;
        for (i, f) in frames.iter().enumerate() {
            let bytes = if decode {
                f.encoded.as_slice()
            } else {
                f.plain
            };
            let at = if mode == Mode::Slots {
                i * stride
            } else {
                packed
            };
            let dest = &mut self.input.bytes_mut()[at..at + bytes.len()];
            if file_input && !decode {
                f.file.read_exact_at(dest, f.offset)?;
            } else {
                dest.copy_from_slice(bytes);
            }
            packed += bytes.len();
        }
        match mode {
            Mode::Slots => {
                self.h2d = n * stride;
                api.transfer(target, self.input.p(), self.h2d, H2D, s)?;
            }
            Mode::Packed => {
                self.h2d = packed;
                api.transfer(self.packed.p(), self.input.p(), packed, H2D, s)?;
                kernel.run(self.packed.p(), target, size_ptr, stride, n, true, s)?;
            }
            Mode::Precise | Mode::Batched => {
                self.h2d = packed;
                let lengths = frames
                    .iter()
                    .map(|f| {
                        if decode {
                            f.encoded.len()
                        } else {
                            f.plain.len()
                        }
                    })
                    .collect::<Vec<_>>();
                // Fill the complete pinned input before DMA observes any byte.
                if mode == Mode::Batched {
                    api.transfer_batch(target, self.input.p(), &lengths, stride, true, s)?;
                } else {
                    let mut at = 0;
                    for (i, &len) in lengths.iter().enumerate() {
                        api.transfer(
                            offset(target, i * stride),
                            offset(self.input.p(), at),
                            len,
                            H2D,
                            s,
                        )?;
                        at += len;
                    }
                }
            }
        }
        // SAFETY: all buffers and pointer arrays live for the complete stream;
        // each chunk is bounded by the queried maximum and alignment.
        unsafe {
            if decode {
                check(
                    (codec.decompress)(
                        self.encoded_ptrs.p(),
                        self.d_encoded_sizes.p(),
                        self.d_plain_sizes.p(),
                        self.d_actual.p(),
                        n,
                        self.temp.p(),
                        g.dtemp,
                        self.plain_ptrs.p(),
                        codec.d,
                        self.d_status.p(),
                        s,
                    ),
                    "nvCOMP decode",
                )?;
            } else {
                check(
                    (codec.compress)(
                        self.plain_ptrs.p(),
                        self.d_plain_sizes.p(),
                        g.chunk,
                        n,
                        self.temp.p(),
                        g.ctemp,
                        self.encoded_ptrs.p(),
                        self.d_encoded_sizes.p(),
                        codec.c,
                        self.d_status.p(),
                        s,
                    ),
                    "nvCOMP encode",
                )?;
            }
        }
        let result = if decode {
            self.d_actual.p()
        } else {
            self.d_encoded_sizes.p()
        };
        api.transfer(self.result_sizes.p(), result, 8 * n, D2H, s)?;
        api.transfer(self.status.p(), self.d_status.p(), 4 * n, D2H, s)?;
        self.event.record(&self.stream)?;
        Ok(())
    }
    fn download(
        &mut self,
        g: &Geometry,
        kernel: &Rearrange,
        mode: Mode,
        frames: &[Frame<'_>],
        decode: bool,
    ) -> Result<()> {
        self.event.wait()?;
        let n = self.count;
        self.lengths = self.result_sizes.sizes(n);
        if self.status.bytes()[..4 * n]
            .chunks_exact(4)
            .any(|s| s != [0, 0, 0, 0])
        {
            return Err("nvCOMP status failure".into());
        }
        for (&len, frame) in self.lengths.iter().zip(frames) {
            if len == 0
                || if decode {
                    len != frame.plain.len()
                } else {
                    len > g.bound
                }
            {
                return Err("nvCOMP output length invalid".into());
            }
        }
        let (source, stride, sizes) = if decode {
            (self.plain.p(), g.plain, self.d_actual.p())
        } else {
            (self.encoded.p(), g.encoded, self.d_encoded_sizes.p())
        };
        let api = self.stream.api;
        let s = self.stream.p;
        let total = self.lengths.iter().sum::<usize>();
        match mode {
            Mode::Slots => {
                self.d2h = n * stride;
                api.transfer(self.output.p(), source, self.d2h, D2H, s)?;
            }
            Mode::Packed => {
                self.d2h = total;
                kernel.run(source, self.packed.p(), sizes, stride, n, false, s)?;
                api.transfer(self.output.p(), self.packed.p(), total, D2H, s)?;
            }
            Mode::Batched => {
                self.d2h = total;
                api.transfer_batch(self.output.p(), source, &self.lengths, stride, false, s)?;
            }
            Mode::Precise => {
                self.d2h = total;
                let mut at = 0;
                for (i, &len) in self.lengths.iter().enumerate() {
                    api.transfer(
                        offset(self.output.p(), at),
                        offset(source, i * stride),
                        len,
                        D2H,
                        s,
                    )?;
                    at += len;
                }
            }
        }
        self.event.record(&self.stream)?;
        Ok(())
    }
    fn finish(
        &self,
        g: &Geometry,
        mode: Mode,
        frames: &[Frame<'_>],
        decode: bool,
        verify: Option<&Library>,
    ) -> Result<usize> {
        self.event.wait()?;
        let mut at = 0;
        let mut stored = 0;
        for (i, (&len, frame)) in self.lengths.iter().zip(frames).enumerate() {
            stored += if decode {
                frame.encoded.len().min(frame.plain.len())
            } else {
                len.min(frame.plain.len())
            } + 8;
            if let Some(zstd) = verify {
                let pos = if mode == Mode::Slots {
                    i * if decode { g.plain } else { g.encoded }
                } else {
                    at
                };
                let data = &self.output.bytes()[pos..pos + len];
                if decode {
                    if data != frame.plain {
                        return Err("GPU decode mismatch".into());
                    }
                } else {
                    let mut raw = vec![0u8; frame.plain.len()];
                    unsafe {
                        let decompress: libloading::Symbol<
                            unsafe extern "C" fn(*mut u8, usize, *const u8, usize) -> usize,
                        > = zstd.get(b"ZSTD_decompress\0")?;
                        let got =
                            decompress(raw.as_mut_ptr(), raw.len(), data.as_ptr(), data.len());
                        if got != raw.len() || raw != frame.plain {
                            return Err("CPU verification mismatch".into());
                        }
                    }
                }
            }
            at += len;
        }
        Ok(stored)
    }
}
struct Stats {
    wall: f64,
    cpu: f64,
    stored: usize,
    h2d: usize,
    d2h: usize,
}
fn run(
    slots: &mut [Slot<'_>],
    codec: &Codec<'_, ZstdCompress, Decode>,
    g: &Geometry,
    kernel: &Rearrange,
    mode: Mode,
    frames: &[Frame<'_>],
    decode: bool,
    verify: Option<&Library>,
    file_input: bool,
) -> Result<Stats> {
    let start = Instant::now();
    let cpu = cpu_ms()?;
    let (mut h2d, mut d2h, mut stored) = (0, 0, 0);
    // Launch a wave of independent streams; overlap upload/codec/download.
    // Wait only on the particular stream's blocking event.
    for wave in frames.chunks(g.count * slots.len()) {
        for (slot, batch) in slots.iter_mut().zip(wave.chunks(g.count)) {
            slot.submit(codec, g, kernel, mode, batch, decode, file_input)?;
        }
        for (slot, batch) in slots.iter_mut().zip(wave.chunks(g.count)) {
            slot.download(g, kernel, mode, batch, decode)?;
        }
        for (slot, batch) in slots.iter().zip(wave.chunks(g.count)) {
            stored += slot.finish(g, mode, batch, decode, verify)?;
            h2d += slot.h2d;
            d2h += slot.d2h;
        }
    }
    Ok(Stats {
        wall: start.elapsed().as_secs_f64() * 1000.0,
        cpu: cpu_ms()? - cpu,
        stored,
        h2d,
        d2h,
    })
}
pub(super) fn main_dma(mut args: impl Iterator<Item = String>) -> Result<()> {
    let libpath = args.next().ok_or("nvcomp path")?;
    let manifest = args.next().ok_or("manifest")?;
    let chunk: usize = args.next().ok_or("chunk")?.parse()?;
    let count: usize = args.next().ok_or("batch")?.parse()?;
    let streams: usize = args.next().ok_or("streams")?.parse()?;
    let rounds: usize = args.next().ok_or("rounds")?.parse()?;
    let modes = args
        .next()
        .unwrap_or_else(|| "slots,precise,packed,batched".into());
    let source = args.next().unwrap_or_else(|| "memory".into());
    if !matches!(source.as_str(), "memory" | "file") {
        return Err("unknown input source".into());
    }
    let file_input = source == "file";
    if !matches!(chunk, 65536 | 262144)
        || !(1..=96).contains(&count)
        || !(1..=3).contains(&streams)
        || rounds == 0
    {
        return Err("invalid experiment dimensions".into());
    }
    let manifest = fs::read_to_string(manifest)?;
    let data: Vec<_> = manifest
        .lines()
        .map(fs::read)
        .collect::<std::io::Result<_>>()?;
    let files: Vec<_> = manifest
        .lines()
        .map(fs::File::open)
        .collect::<std::io::Result<_>>()?;
    let zstd = unsafe { Library::new("libzstd.so.1")? };
    let mut frames = Vec::new();
    for (file, bytes) in files.iter().zip(&data) {
        for (i, plain) in bytes.chunks(chunk).enumerate() {
            let mut encoded = vec![0u8; plain.len() + plain.len() / 128 + 256];
            unsafe {
                let compress: libloading::Symbol<
                    unsafe extern "C" fn(*mut u8, usize, *const u8, usize, i32) -> usize,
                > = zstd.get(b"ZSTD_compress\0")?;
                let n = compress(
                    encoded.as_mut_ptr(),
                    encoded.len(),
                    plain.as_ptr(),
                    plain.len(),
                    1,
                );
                if n > encoded.len() || n == 0 {
                    return Err("CPU reference compression failed".into());
                }
                encoded.truncate(n);
            }
            frames.push(Frame {
                plain,
                encoded,
                file,
                offset: (i * chunk) as u64,
            });
        }
    }
    let raw: usize = frames.iter().map(|f| f.plain.len()).sum();
    let cuda = Cuda::new(true)?;
    let api = Api::new(&cuda)?;
    let lib = unsafe { Library::new(libpath)? };
    let codec = Codec::new(
        &lib,
        "Zstd",
        ZstdCompress { reserved: [0; 64] },
        Decode {
            backend: 0,
            reserved: [0; 60],
        },
    )?;
    let g = Geometry::new(&codec, count, chunk)?;
    if frames.iter().any(|f| f.encoded.len() > g.encoded) {
        return Err("CPU frames exceed GPU slot bound".into());
    }
    let kernel = Rearrange::new()?;
    let mut slots = (0..streams)
        .map(|_| Slot::new(&api, &g))
        .collect::<Result<Vec<_>>>()?;
    let pinned = streams * (2 * g.plain.max(g.encoded) * count + 28 * count);
    let device = streams
        * ((g.plain + g.encoded + g.plain.max(g.encoded)) * count
            + g.ctemp.max(g.dtemp)
            + 44 * count);
    eprintln!(
        "{} blobs {} frames {raw} raw bytes, pinned {pinned}, device {device}",
        data.len(),
        frames.len()
    );
    println!(
        "mode,batch,streams,round,direction,raw_bytes,frames,stored_bytes,h2d_payload,d2h_payload,wall_ms,cpu_ms,pinned_bytes,device_bytes,input_source"
    );
    for name in modes.split(',') {
        let mode = Mode::parse(name)?;
        for decode in [false, true] {
            // Complete validation outside measured rounds; each mode uses
            // identical inputs and verifies the entire corpus in both directions.
            run(
                &mut slots,
                &codec,
                &g,
                &kernel,
                mode,
                &frames,
                decode,
                Some(&zstd),
                file_input,
            )?;
            for round in 0..rounds {
                let x = run(
                    &mut slots, &codec, &g, &kernel, mode, &frames, decode, None, file_input,
                )?;
                let dir = if decode { "decode-cpu-zstd" } else { "encode" };
                println!(
                    "{name},{count},{streams},{round},{dir},{raw},{},{},{},{},{:.3},{:.3},{pinned},{device},{}",
                    frames.len(),
                    x.stored + 32 * data.len(),
                    x.h2d,
                    x.d2h,
                    x.wall,
                    x.cpu,
                    if decode { "memory" } else { source.as_str() }
                );
            }
        }
    }
    Ok(())
}
