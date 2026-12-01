//! Native libzstd baseline for the CUDA artifact benchmark.
//! No production dependencies or codec changes. Requires system libzstd >=1.4.
use std::{
    error::Error,
    ffi::{CStr, c_char, c_void},
    fs,
    ptr::NonNull,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
// Keep the runtime library alive for all copied function pointers.
struct Api {
    _library: libloading::Library,
    createcctx: unsafe extern "C" fn() -> *mut c_void,
    freecctx: unsafe extern "C" fn(*mut c_void) -> usize,
    createdctx: unsafe extern "C" fn() -> *mut c_void,
    freedctx: unsafe extern "C" fn(*mut c_void) -> usize,
    cctx_reset: unsafe extern "C" fn(*mut c_void, i32) -> usize,
    dctx_reset: unsafe extern "C" fn(*mut c_void, i32) -> usize,
    cctx_setparameter: unsafe extern "C" fn(*mut c_void, i32, i32) -> usize,
    dctx_setparameter: unsafe extern "C" fn(*mut c_void, i32, i32) -> usize,
    cctx_refprefix: unsafe extern "C" fn(*mut c_void, *const u8, usize) -> usize,
    dctx_refprefix: unsafe extern "C" fn(*mut c_void, *const u8, usize) -> usize,
    compressbound: unsafe extern "C" fn(usize) -> usize,
    compress2: unsafe extern "C" fn(*mut c_void, *mut u8, usize, *const u8, usize) -> usize,
    decompressdctx: unsafe extern "C" fn(*mut c_void, *mut u8, usize, *const u8, usize) -> usize,
    iserror: unsafe extern "C" fn(usize) -> u32,
    geterrorname: unsafe extern "C" fn(usize) -> *const c_char,
    versionstring: unsafe extern "C" fn() -> *const c_char,
}
static API: std::sync::OnceLock<Api> = std::sync::OnceLock::new();
fn api() -> &'static Api {
    API.get()
        .expect("library initialized before worker startup")
}
fn load_api() -> Result<()> {
    // SAFETY: the installed libzstd exports the exact stable C ABI declared
    // below; the loaded library is retained for the process lifetime.
    let loaded = unsafe {
        let library = libloading::Library::new("libzstd.so.1")?;
        Api {
            createcctx: *library.get(b"ZSTD_createCCtx\0")?,
            freecctx: *library.get(b"ZSTD_freeCCtx\0")?,
            createdctx: *library.get(b"ZSTD_createDCtx\0")?,
            freedctx: *library.get(b"ZSTD_freeDCtx\0")?,
            cctx_reset: *library.get(b"ZSTD_CCtx_reset\0")?,
            dctx_reset: *library.get(b"ZSTD_DCtx_reset\0")?,
            cctx_setparameter: *library.get(b"ZSTD_CCtx_setParameter\0")?,
            dctx_setparameter: *library.get(b"ZSTD_DCtx_setParameter\0")?,
            cctx_refprefix: *library.get(b"ZSTD_CCtx_refPrefix\0")?,
            dctx_refprefix: *library.get(b"ZSTD_DCtx_refPrefix\0")?,
            compressbound: *library.get(b"ZSTD_compressBound\0")?,
            compress2: *library.get(b"ZSTD_compress2\0")?,
            decompressdctx: *library.get(b"ZSTD_decompressDCtx\0")?,
            iserror: *library.get(b"ZSTD_isError\0")?,
            geterrorname: *library.get(b"ZSTD_getErrorName\0")?,
            versionstring: *library.get(b"ZSTD_versionString\0")?,
            _library: library,
        }
    };
    API.set(loaded).map_err(|_| "library already initialized")?;
    Ok(())
}
#[allow(non_snake_case)]
unsafe fn ZSTD_createCCtx() -> *mut c_void {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().createcctx)() }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_freeCCtx(ctx: *mut c_void) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().freecctx)(ctx) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_createDCtx() -> *mut c_void {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().createdctx)() }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_freeDCtx(ctx: *mut c_void) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().freedctx)(ctx) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_CCtx_reset(ctx: *mut c_void, reset: i32) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().cctx_reset)(ctx, reset) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_DCtx_reset(ctx: *mut c_void, reset: i32) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().dctx_reset)(ctx, reset) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_CCtx_setParameter(ctx: *mut c_void, param: i32, value: i32) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().cctx_setparameter)(ctx, param, value) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_DCtx_setParameter(ctx: *mut c_void, param: i32, value: i32) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().dctx_setparameter)(ctx, param, value) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_CCtx_refPrefix(ctx: *mut c_void, src: *const u8, len: usize) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().cctx_refprefix)(ctx, src, len) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_DCtx_refPrefix(ctx: *mut c_void, src: *const u8, len: usize) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().dctx_refprefix)(ctx, src, len) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_compressBound(size: usize) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().compressbound)(size) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_compress2(
    ctx: *mut c_void,
    dst: *mut u8,
    cap: usize,
    src: *const u8,
    len: usize,
) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().compress2)(ctx, dst, cap, src, len) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_decompressDCtx(
    ctx: *mut c_void,
    dst: *mut u8,
    cap: usize,
    src: *const u8,
    len: usize,
) -> usize {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().decompressdctx)(ctx, dst, cap, src, len) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_isError(code: usize) -> u32 {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().iserror)(code) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_getErrorName(code: usize) -> *const c_char {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().geterrorname)(code) }
}
#[allow(non_snake_case)]
unsafe fn ZSTD_versionString() -> *const c_char {
    // SAFETY: caller meets the original libzstd function contract.
    unsafe { (api().versionstring)() }
}
const SESSION_AND_PARAMETERS: i32 = 3;
const C_LEVEL: i32 = 100;
const C_WINDOW_LOG: i32 = 101;
const C_LDM: i32 = 160;
const D_WINDOW_LOG_MAX: i32 = 100;
fn checked(code: usize) -> Result<usize> {
    // SAFETY: libzstd error-code helpers take any size_t and return a
    // static NUL-terminated error string.
    unsafe {
        if ZSTD_isError(code) != 0 {
            return Err(CStr::from_ptr(ZSTD_getErrorName(code))
                .to_string_lossy()
                .into_owned()
                .into());
        }
    }
    Ok(code)
}
struct Context {
    ptr: NonNull<c_void>,
    compress: bool,
}
impl Context {
    fn new(compress: bool) -> Result<Self> {
        // SAFETY: constructors require no arguments; ownership is local to this thread.
        let ptr = NonNull::new(unsafe {
            if compress {
                ZSTD_createCCtx()
            } else {
                ZSTD_createDCtx()
            }
        })
        .ok_or("zstd context allocation failed")?;
        Ok(Self { ptr, compress })
    }
    fn encode(&self, pair: &Pair, level: i32, mode: &str) -> Result<Vec<u8>> {
        let ctx = self.ptr.as_ptr();
        // SAFETY: context is an owned compression context, all buffer pointers
        // are valid for their lengths and remain live and immutable during calls.
        unsafe {
            checked(ZSTD_CCtx_reset(ctx, SESSION_AND_PARAMETERS))?;
            checked(ZSTD_CCtx_setParameter(ctx, C_LEVEL, level))?;
            if mode != "full" {
                let window = (pair.base.len() + pair.target.len())
                    .max(1024)
                    .next_power_of_two()
                    .ilog2();
                checked(ZSTD_CCtx_setParameter(
                    ctx,
                    C_WINDOW_LOG,
                    i32::try_from(window)?,
                ))?;
                if mode == "prefix-ldm" {
                    checked(ZSTD_CCtx_setParameter(ctx, C_LDM, 1))?;
                }
                checked(ZSTD_CCtx_refPrefix(
                    ctx,
                    pair.base.as_ptr(),
                    pair.base.len(),
                ))?;
            }
            let mut out = vec![0; ZSTD_compressBound(pair.target.len())];
            let size = checked(ZSTD_compress2(
                ctx,
                out.as_mut_ptr(),
                out.len(),
                pair.target.as_ptr(),
                pair.target.len(),
            ))?;
            out.truncate(size);
            Ok(out)
        }
    }
    fn decode(&self, pair: &Pair, encoded: &[u8], mode: &str) -> Result<Vec<u8>> {
        let ctx = self.ptr.as_ptr();
        // SAFETY: owned decompression context and disjoint valid buffers.
        unsafe {
            checked(ZSTD_DCtx_reset(ctx, SESSION_AND_PARAMETERS))?;
            if mode != "full" {
                checked(ZSTD_DCtx_setParameter(ctx, D_WINDOW_LOG_MAX, 27))?;
                checked(ZSTD_DCtx_refPrefix(
                    ctx,
                    pair.base.as_ptr(),
                    pair.base.len(),
                ))?;
            }
            let mut out = vec![0; pair.target.len()];
            let size = checked(ZSTD_decompressDCtx(
                ctx,
                out.as_mut_ptr(),
                out.len(),
                encoded.as_ptr(),
                encoded.len(),
            ))?;
            if size != pair.target.len() {
                return Err("unexpected decoded size".into());
            }
            Ok(out)
        }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: matching free for the unique live context.
        unsafe {
            if self.compress {
                ZSTD_freeCCtx(self.ptr.as_ptr());
            } else {
                ZSTD_freeDCtx(self.ptr.as_ptr());
            }
        }
    }
}
struct Pair {
    base: Vec<u8>,
    target: Vec<u8>,
    existing: usize,
}
fn run_jobs<T: Send, F: Fn(&Context, usize) -> Result<T> + Sync>(
    count: usize,
    workers: usize,
    compress: bool,
    job: F,
) -> Result<Vec<T>> {
    let next = AtomicUsize::new(0);
    let output: Vec<_> = (0..count).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| -> Result<()> {
        let mut threads = Vec::new();
        for _ in 0..workers {
            let next = &next;
            let output = &output;
            let job = &job;
            threads.push(scope.spawn(move || -> Result<()> {
                let ctx = Context::new(compress)?;
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = output.get(i) else {
                        break;
                    };
                    *slot.lock().map_err(|_| "poisoned output")? = Some(job(&ctx, i)?);
                }
                Ok(())
            }));
        }
        for thread in threads {
            thread.join().map_err(|_| "worker panic")??;
        }
        Ok(())
    })?;
    output
        .into_iter()
        .map(|m| {
            m.into_inner()
                .map_err(|_| "poisoned output")?
                .ok_or_else(|| "missing output".into())
        })
        .collect()
}
fn main() -> Result<()> {
    load_api()?;
    let mut args = std::env::args().skip(1);
    let manifest = fs::read_to_string(args.next().ok_or("manifest")?)?;
    let workers: usize = args.next().ok_or("workers")?.parse()?;
    let rounds: usize = args.next().ok_or("rounds")?.parse()?;
    let levels = args.next().unwrap_or_else(|| "3,6".into());
    let modes = args
        .next()
        .unwrap_or_else(|| "full,prefix,prefix-ldm".into());
    if workers == 0 || rounds == 0 {
        return Err("workers and rounds must be nonzero".into());
    }
    let mut pairs = Vec::new();
    for row in manifest.lines() {
        let mut fields = row.split('\t');
        pairs.push(Pair {
            base: fs::read(fields.next().ok_or("base")?)?,
            target: fs::read(fields.next().ok_or("target")?)?,
            existing: fields.next().ok_or("existing size")?.parse()?,
        });
    }
    // SAFETY: static version string owned by the loaded library.
    eprintln!(
        "libzstd={} pairs={}",
        unsafe { CStr::from_ptr(ZSTD_versionString()) }.to_string_lossy(),
        pairs.len()
    );
    println!(
        "profile,level,workers,round,pairs,raw_bytes,baseline_bytes,stored_bytes,choose_smaller_bytes,wins,encode_ms,decode_ms"
    );
    for round in 0..rounds {
        for level in levels.split(',') {
            let level: i32 = level.parse()?;
            for mode in modes.split(',') {
                if !matches!(mode, "full" | "prefix" | "prefix-ldm") {
                    return Err("invalid mode".into());
                }
                let t = Instant::now();
                let encoded = run_jobs(pairs.len(), workers, true, |ctx, i| {
                    ctx.encode(&pairs[i], level, mode)
                })?;
                let enc = t.elapsed().as_secs_f64() * 1000.0;
                let t = Instant::now();
                let decoded = run_jobs(pairs.len(), workers, false, |ctx, i| {
                    ctx.decode(&pairs[i], &encoded[i], mode)
                })?;
                let dec = t.elapsed().as_secs_f64() * 1000.0;
                let mut stored = 0;
                let mut chosen = 0;
                let mut wins = 0;
                for ((p, e), d) in pairs.iter().zip(encoded).zip(decoded) {
                    if d != p.target {
                        return Err("roundtrip mismatch".into());
                    }
                    // 8-byte raw length + 8-byte member framing + 32-byte reference ID.
                    let n = e.len() + if mode == "full" { 16 } else { 48 };
                    stored += n;
                    chosen += n.min(p.existing);
                    wins += usize::from(n < p.existing);
                }
                println!(
                    "{mode},{level},{workers},{round},{},{},{},{stored},{chosen},{wins},{enc:.3},{dec:.3}",
                    pairs.len(),
                    pairs.iter().map(|p| p.target.len()).sum::<usize>(),
                    pairs.iter().map(|p| p.existing).sum::<usize>()
                );
            }
        }
    }
    Ok(())
}
