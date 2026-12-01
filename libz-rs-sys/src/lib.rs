#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(unsafe_op_in_unsafe_fn)]
#![expect(
    non_camel_case_types,
    reason = "the public C ABI uses established zlib type names"
)]
#![expect(
    non_snake_case,
    reason = "the public C ABI uses established zlib function names"
)]
#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]

//! # Safety
//!
//! Most of the functions in this module are `unsafe fn`s, meaning that their behavior may be
//! undefined if certain assumptions are broken by the caller. In most cases, documentation
//! in this module refers to the safety assumptions of standard library functions.
//!
//! In most cases, pointers must be either `NULL` or satisfy the requirements of `&*ptr` or `&mut
//! *ptr`. This requirement maps to the requirements of [`pointer::as_ref`] and [`pointer::as_mut`]
//! for immutable and mutable pointers respectively.
//!
//! For pointer and length pairs, describing some sequence of elements in memory, the requirements
//! of [`core::slice::from_raw_parts`] or [`core::slice::from_raw_parts_mut`] apply. In some cases,
//! the element type `T` is converted into `MaybeUninit<T>`, meaning that while the slice must be
//! valid, the elements in the slice can be uninitialized. Using uninitialized buffers for output
//! is more performant.
//!
//! A C stream may retain uninitialized caller-owned cursor fields until the operation
//! that consumes them. State-only operations do not read cursor storage.
//! Output-only pointers may point to uninitialized storage.
//! Every non-initialization stream operation requires live, aligned shell
//! storage with initialized library-owned fields and a null or live state
//! allocated by this library. A state of the wrong codec kind is rejected
//! before interpreting it or consuming caller cursors. This does not validate
//! arbitrary forged, dangling, or concurrently mutated pointers.
//!
//! Finally, some functions accept a string argument, which must either be `NULL` or satisfy the
//! requirements of [`core::ffi::CStr::from_ptr`].
//!
//! [`pointer::as_ref`]: https://doc.rust-lang.org/core/primitive.pointer.html#method.as_ref
//! [`pointer::as_mut`]: https://doc.rust-lang.org/core/primitive.pointer.html#method.as_mut

mod abi_span;

#[cfg(feature = "gz")]
mod gz;

#[cfg_attr(docsrs, doc(cfg(feature = "gz")))]
#[cfg(feature = "gz")]
pub use gz::*;
use zlib_rs::{MAX_WBITS, MIN_WBITS};

use core::mem::MaybeUninit;

use core::ffi::{c_char, c_int, c_long, c_uchar, c_uint, c_ulong, c_void};

use zlib_rs::{
    DeflateFlush, InflateFlush, ReturnCode,
    deflate::{DeflateConfig, DeflateStream, Method, Strategy},
    inflate::{InflateConfig, InflateStream},
};

pub use zlib_rs::c_api::*;

pub type size_t = usize;

// Select defaults in the ABI crate, not from the union of core features.
#[cfg(all(not(feature = "rust-allocator"), feature = "c-allocator"))]
use zlib_rs::allocate::C as ALLOCATOR;
#[cfg(feature = "rust-allocator")]
use zlib_rs::allocate::RUST as ALLOCATOR;

#[cfg(any(feature = "rust-allocator", feature = "c-allocator"))]
const DEFAULT_ALLOCATOR: Option<zlib_rs::allocate::Allocator<'static>> = Some(ALLOCATOR);
#[cfg(not(any(feature = "rust-allocator", feature = "c-allocator")))]
const DEFAULT_ALLOCATOR: Option<zlib_rs::allocate::Allocator<'static>> = None;

/// Resolve an incomplete callback pair using only the ABI crate policy.
/// A complete caller-supplied pair takes precedence over any built-in allocator.
fn select_stream_allocator(stream: &mut z_stream) -> Result<(), ReturnCode> {
    if stream.zalloc.is_none() || stream.zfree.is_none() {
        stream.configure_allocator(DEFAULT_ALLOCATOR.ok_or(ReturnCode::StreamError)?);
    }
    Ok(())
}

/// Initialize the library-owned fields of a C stream without reading or changing
/// its caller-owned I/O cursor storage. The codec allocation does not borrow the
/// address of the temporary initialized shell.
/// # Safety
/// A non-null pointer must be aligned, writable stream storage. Only zalloc,
/// zfree and opaque must be initialized; their callback contract must remain
/// valid until the codec state is released. The closure must initialize only
/// fresh state, and must not retain a reference to the temporary shell.
unsafe fn initialize_abi_stream(
    raw: z_streamp,
    initialize: impl FnOnce(&mut z_stream) -> ReturnCode,
) -> c_int {
    if raw.is_null() {
        return ReturnCode::StreamError as _;
    }
    // SAFETY: the C initializer contract guarantees exactly these fields.
    let mut shell = unsafe {
        z_stream {
            zalloc: (*raw).zalloc,
            zfree: (*raw).zfree,
            opaque: (*raw).opaque,
            ..z_stream::default()
        }
    };
    let code = match select_stream_allocator(&mut shell) {
        Ok(()) => initialize(&mut shell),
        Err(code) => code,
    };
    // SAFETY: raw has writable storage for all fields; raw writes do not read
    // old values, and leave the four caller-owned cursor fields untouched.
    unsafe {
        (&raw mut (*raw).total_in).write(shell.total_in);
        (&raw mut (*raw).total_out).write(shell.total_out);
        (&raw mut (*raw).msg).write(shell.msg);
        (&raw mut (*raw).state).write(shell.state);
        (&raw mut (*raw).zalloc).write(shell.zalloc);
        (&raw mut (*raw).zfree).write(shell.zfree);
        (&raw mut (*raw).opaque).write(shell.opaque);
        (&raw mut (*raw).data_type).write(shell.data_type);
        (&raw mut (*raw).adler).write(shell.adler);
        (&raw mut (*raw).reserved).write(shell.reserved);
    }
    code as _
}

/// zlib checksum and operator values occupy the low 32 bits of the C unsigned-long ABI.
///
/// On LP64, callers may supply arbitrary high bits. Extracting the low bytes
/// preserves the C API's modulo-2^32 semantics on both 32- and 64-bit targets.
#[inline]
const fn checksum_word(value: c_ulong) -> u32 {
    let bytes = value.to_le_bytes();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Signed C offsets are 32 or 64 bits depending on the target ABI.
/// Extend the sign before reinterpreting the bits as an unsigned CRC length.
#[inline]
fn crc_combine_length<L: Into<i64>>(length: L) -> u64 {
    let signed: i64 = length.into();
    signed.cast_unsigned()
}

/// Preserve the low native-address-width bits of a C unsigned long.
///
/// The C ABI's bound arithmetic wraps, even at sizes too large for an
/// address-sized buffer. Work from bytes rather than a truncating cast so
/// this is const-evaluable on the pinned compiler, on both LP64 and LLP64.
const fn c_ulong_to_usize_wrapping(value: c_ulong) -> usize {
    let bytes = value.to_le_bytes();
    let mut result = 0usize;
    let mut i = 0;
    while i < bytes.len() && i < core::mem::size_of::<usize>() {
        result |= (bytes[i] as usize) << (i * 8);
        i += 1;
    }
    result
}

// Symbol namespace contract for the unsafe export attributes below and in gz.rs:
// each entry implements its declared C ABI, and prefix! maps each distinct
// function name injectively into the selected namespace. Rust-only consumers
// do not export these names by default. A build exporting unprefixed symbols
// owns the zlib namespace; custom prefixes must be reserved by the integrator.
// Tests use a separate namespace when linking the reference C library.
#[cfg(feature = "custom-prefix")]
#[cfg(feature = "export-symbols")]
macro_rules! prefix {
    ($name:expr) => {
        concat!(env!("LIBZ_RS_SYS_PREFIX"), stringify!($name))
    };
}

// NOTE: once we reach 1.0.0, the macro used for the `semver-prefix` feature should no longer include the
// minor version in the name. The name is meant to be unique between semver-compatible versions!
const _PRE_ONE_DOT_O: () = assert!(env!("CARGO_PKG_VERSION_MAJOR").as_bytes()[0] == b'0');

#[cfg(feature = "semver-prefix")]
#[cfg(feature = "export-symbols")]
macro_rules! prefix {
    ($name:expr) => {
        concat!(
            "LIBZ_RS_SYS_v",
            env!("CARGO_PKG_VERSION_MAJOR"),
            "_",
            env!("CARGO_PKG_VERSION_MINOR"),
            "_x_",
            stringify!($name)
        )
    };
}

#[cfg(all(
    not(feature = "custom-prefix"),
    not(feature = "semver-prefix"),
    not(any(test, feature = "testing-prefix"))
))]
#[cfg(feature = "export-symbols")]
macro_rules! prefix {
    ($name:expr) => {
        stringify!($name)
    };
}

#[cfg(all(
    not(feature = "custom-prefix"),
    not(feature = "semver-prefix"),
    any(test, feature = "testing-prefix")
))]
#[cfg(feature = "export-symbols")]
macro_rules! prefix {
    ($name:expr) => {
        concat!("LIBZ_RS_SYS_TEST_", stringify!($name))
    };
}

#[cfg(all(feature = "gz", feature = "export-symbols"))]
pub(crate) use prefix;

#[cfg(all(feature = "rust-allocator", feature = "c-allocator"))]
const _: () =
    compile_error!("Only one of `rust-allocator` and `c-allocator` can be enabled at a time");

// In spirit this type is `libc::off_t`, but it would be our only libc dependency, and so we
// hardcode the type here. This should be correct on most operating systems. If we ever run into
// issues with it, we can either special-case or add a feature flag to force a particular width
#[cfg(not(target_arch = "wasm32"))]
pub type z_off_t = c_long;

#[cfg(target_arch = "wasm32")]
pub type z_off_t = i64;

#[cfg(not(all(windows, target_env = "gnu")))]
pub type z_off64_t = i64;

// on windows gnu, z_off64_t is actually 32-bit ...
#[cfg(all(windows, target_env = "gnu"))]
pub type z_off64_t = z_off_t;

fn combine_crc(crc1: c_ulong, crc2: c_ulong, len2: impl Into<i64>) -> c_ulong {
    c_ulong::from(zlib_rs::crc32::crc32_combine(
        checksum_word(crc1),
        checksum_word(crc2),
        crc_combine_length(len2),
    ))
}

fn combine_crc_operator(len2: impl Into<i64>) -> c_ulong {
    let len2 = len2.into();
    debug_assert!(len2 >= 0, "`len2` must be non-negative");
    c_ulong::from(zlib_rs::crc32::crc32_combine_gen(crc_combine_length(len2)))
}

fn combine_adler(adler1: c_ulong, adler2: c_ulong, len2: impl Into<i64>) -> c_ulong {
    // A negative length returns an invalid checksum for diagnosis.
    u64::try_from(len2.into()).map_or(0xFFFF_FFFF, |len2| {
        c_ulong::from(zlib_rs::adler32::adler32_combine(
            checksum_word(adler1),
            checksum_word(adler2),
            len2,
        ))
    })
}

// Both checksum algorithms share the C buffer and length contract.
macro_rules! checksum_exports {
    (
        $(#[$wide_doc:meta])* $wide:ident,
        $(#[$narrow_doc:meta])* $narrow:ident,
        $checksum:path, $initial:expr,
        $(#[$combine_doc:meta])* $combine:ident,
        $(#[$combine64_doc:meta])* $combine64:ident,
        $combine_impl:path
    ) => {
        $(#[$wide_doc])*
        // SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
        #[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!($wide)))]
        #[must_use = "The checksum is the result of this computation."]
        pub unsafe extern "C" fn $wide(checksum: c_ulong, buf: *const Bytef, len: size_t) -> c_ulong {
            // SAFETY: the caller guarantees a readable span for a non-null
            // buffer; the slice helper checks null before constructing it.
            let Some(buf) = (unsafe { slice_from_raw_parts(buf, len) }) else {
                return $initial;
            };
            c_ulong::from($checksum(checksum_word(checksum), buf))
        }

        $(#[$narrow_doc])*
        // SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
        #[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!($narrow)))]
        #[must_use = "The checksum is the result of this computation."]
        pub unsafe extern "C" fn $narrow(checksum: c_ulong, buf: *const Bytef, len: uInt) -> c_ulong {
            // SAFETY: the caller's buffer contract is forwarded unchanged.
            unsafe { $wide(checksum, buf, len as size_t) }
        }

        $(#[$combine_doc])*
        // SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
        #[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!($combine)))]
        #[must_use = "The checksum is the result of this computation."]
        pub extern "C" fn $combine(first: c_ulong, second: c_ulong, length: z_off_t) -> c_ulong {
            $combine_impl(first, second, length)
        }

        $(#[$combine64_doc])*
        // SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
        #[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!($combine64)))]
        #[must_use = "The checksum is the result of this computation."]
        pub extern "C" fn $combine64(first: c_ulong, second: c_ulong, length: z_off64_t) -> c_ulong {
            $combine_impl(first, second, length)
        }
    };
}

checksum_exports! {
    /// Calculates the [crc32](https://en.wikipedia.org/wiki/Computation_of_cyclic_redundancy_checks#CRC-32_algorithm) checksum
    /// of a sequence of bytes.
    ///
    /// When the pointer argument is `NULL`, the initial checksum value is returned.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that either:
    ///
    /// - `buf` is `NULL`
    /// - `buf` and `len` satisfy the requirements of [`core::slice::from_raw_parts`]
    ///
    /// # Example
    ///
    /// ```
    /// use libz_rs_sys::crc32_z;
    ///
    /// unsafe {
    ///     assert_eq!(crc32_z(0, core::ptr::null(), 0), 0);
    ///     assert_eq!(crc32_z(1, core::ptr::null(), 32), 0);
    ///
    ///     let input = [1,2,3];
    ///     assert_eq!(crc32_z(0, input.as_ptr(), input.len() as _), 1438416925);
    /// }
    /// ```
    crc32_z,
    /// Calculates the [crc32](https://en.wikipedia.org/wiki/Computation_of_cyclic_redundancy_checks#CRC-32_algorithm) checksum
    /// of a sequence of bytes.
    ///
    /// When the pointer argument is `NULL`, the initial checksum value is returned.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that either:
    ///
    /// - `buf` is `NULL`
    /// - `buf` and `len` satisfy the requirements of [`core::slice::from_raw_parts`]
    ///
    /// # Example
    ///
    /// ```
    /// use libz_rs_sys::crc32;
    ///
    /// unsafe {
    ///     assert_eq!(crc32(0, core::ptr::null(), 0), 0);
    ///     assert_eq!(crc32(1, core::ptr::null(), 32), 0);
    ///
    ///     let input = [1,2,3];
    ///     assert_eq!(crc32(0, input.as_ptr(), input.len() as _), 1438416925);
    /// }
    /// ```
    crc32,
    zlib_rs::crc32::crc32, 0,
    /// Combines the checksum of two slices into one.
    ///
    /// The combined value is equivalent to calculating the checksum of the whole input.
    ///
    /// This function can be used when input arrives in chunks, or when different threads
    /// calculate the checksum of different sections of the input.
    ///
    /// # Example
    ///
    /// ```
    /// use libz_rs_sys::{crc32, crc32_combine};
    ///
    /// let input = [1, 2, 3, 4, 5, 6, 7, 8];
    /// let lo = &input[..4];
    /// let hi = &input[4..];
    ///
    /// unsafe {
    ///     let full = crc32(0, input.as_ptr(), input.len() as _);
    ///
    ///     let crc1 = crc32(0, lo.as_ptr(), lo.len() as _);
    ///     let crc2 = crc32(0, hi.as_ptr(), hi.len() as _);
    ///
    ///     let combined = crc32_combine(crc1, crc2, hi.len() as _);
    ///
    ///     assert_eq!(full, combined);
    /// }
    /// ```
    crc32_combine,
    /// Combines the checksum of two slices into one.
    ///
    /// The combined value is equivalent to calculating the checksum of the whole input.
    ///
    /// This function can be used when input arrives in chunks, or when different threads
    /// calculate the checksum of different sections of the input.
    ///
    /// # Example
    ///
    /// ```
    /// use libz_rs_sys::{crc32, crc32_combine64};
    ///
    /// let input = [1, 2, 3, 4, 5, 6, 7, 8];
    /// let lo = &input[..4];
    /// let hi = &input[4..];
    ///
    /// unsafe {
    ///     let full = crc32(0, input.as_ptr(), input.len() as _);
    ///
    ///     let crc1 = crc32(0, lo.as_ptr(), lo.len() as _);
    ///     let crc2 = crc32(0, hi.as_ptr(), hi.len() as _);
    ///
    ///     let combined = crc32_combine64(crc1, crc2, hi.len() as _);
    ///
    ///     assert_eq!(full, combined);
    /// }
    /// ```
    crc32_combine64,
    combine_crc
}

/// The CRC table used by the crc32 checksum algorithm.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(get_crc_table)))]
#[must_use = "The returned table is the result of this accessor."]
pub const extern "C" fn get_crc_table() -> *const [u32; 256] {
    zlib_rs::crc32::get_crc_table()
}

/// Return the operator corresponding to length `len2`, to be used with
/// [`crc32_combine_op`]. `len2` must be non-negative.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(crc32_combine_gen64)))]
#[must_use = "The returned polynomial operator is needed to combine checksums."]
pub extern "C" fn crc32_combine_gen64(len2: z_off64_t) -> c_ulong {
    combine_crc_operator(len2)
}

/// Return the operator corresponding to length `len2`, to be used with
/// [`crc32_combine_op`]. `len2` must be non-negative.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(crc32_combine_gen)))]
#[must_use = "The returned polynomial operator is needed to combine checksums."]
pub extern "C" fn crc32_combine_gen(len2: z_off_t) -> c_ulong {
    combine_crc_operator(len2)
}

/// Give the same result as [`crc32_combine`], using `op` in place of `len2`.
///
/// `op` is generated from `len2` by [`crc32_combine_gen`].
/// This will be faster than [`crc32_combine`] if the generated `op` is used more than once.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(crc32_combine_op)))]
#[must_use = "The checksum is the result of this computation."]
pub extern "C" fn crc32_combine_op(crc1: c_ulong, crc2: c_ulong, op: c_ulong) -> c_ulong {
    c_ulong::from(zlib_rs::crc32::crc32_combine_op(
        checksum_word(crc1),
        checksum_word(crc2),
        checksum_word(op),
    ))
}

checksum_exports! {
    /// Calculates the [adler32](https://en.wikipedia.org/wiki/Adler-32) checksum
    /// of a sequence of bytes.
    ///
    /// When the pointer argument is `NULL`, the initial checksum value is returned.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that either:
    ///
    /// - `buf` is `NULL`
    /// - `buf` and `len` satisfy the requirements of [`core::slice::from_raw_parts`]
    ///
    /// # Example
    ///
    /// ```
    /// use libz_rs_sys::adler32_z;
    ///
    /// unsafe {
    ///     assert_eq!(adler32_z(0, core::ptr::null(), 0), 1);
    ///     assert_eq!(adler32_z(1, core::ptr::null(), 32), 1);
    ///
    ///     let input = [1,2,3];
    ///     assert_eq!(adler32_z(0, input.as_ptr(), input.len() as _), 655366);
    /// }
    /// ```
    adler32_z,
    /// Calculates the [adler32](https://en.wikipedia.org/wiki/Adler-32) checksum
    /// of a sequence of bytes.
    ///
    /// When the pointer argument is `NULL`, the initial checksum value is returned.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that either:
    ///
    /// - `buf` is `NULL`
    /// - `buf` and `len` satisfy the requirements of [`core::slice::from_raw_parts`]
    ///
    /// # Example
    ///
    /// ```
    /// use libz_rs_sys::adler32;
    ///
    /// unsafe {
    ///     assert_eq!(adler32(0, core::ptr::null(), 0), 1);
    ///     assert_eq!(adler32(1, core::ptr::null(), 32), 1);
    ///
    ///     let input = [1,2,3];
    ///     assert_eq!(adler32(0, input.as_ptr(), input.len() as _), 655366);
    /// }
    /// ```
    adler32,
    zlib_rs::adler32::adler32, 1,
    /// Combines the checksum of two slices into one.
    ///
    /// The combined value is equivalent to calculating the checksum of the whole input.
    ///
    /// This function can be used when input arrives in chunks, or when different threads
    /// calculate the checksum of different sections of the input.
    ///
    /// # Example
    ///
    /// ```
    /// use libz_rs_sys::{adler32, adler32_combine};
    ///
    /// let input = [1, 2, 3, 4, 5, 6, 7, 8];
    /// let lo = &input[..4];
    /// let hi = &input[4..];
    ///
    /// unsafe {
    ///     let full = adler32(1, input.as_ptr(), input.len() as _);
    ///
    ///     let adler1 = adler32(1, lo.as_ptr(), lo.len() as _);
    ///     let adler2 = adler32(1, hi.as_ptr(), hi.len() as _);
    ///
    ///     let combined = adler32_combine(adler1, adler2, hi.len() as _);
    ///
    ///     assert_eq!(full, combined);
    /// }
    /// ```
    adler32_combine,
    /// Combines the checksum of two slices into one.
    ///
    /// The combined value is equivalent to calculating the checksum of the whole input.
    ///
    /// This function can be used when input arrives in chunks, or when different threads
    /// calculate the checksum of different sections of the input.
    ///
    /// # Example
    ///
    /// ```
    /// use libz_rs_sys::{adler32, adler32_combine64};
    ///
    /// let input = [1, 2, 3, 4, 5, 6, 7, 8];
    /// let lo = &input[..4];
    /// let hi = &input[4..];
    ///
    /// unsafe {
    ///     let full = adler32(1, input.as_ptr(), input.len() as _);
    ///
    ///     let adler1 = adler32(1, lo.as_ptr(), lo.len() as _);
    ///     let adler2 = adler32(1, hi.as_ptr(), hi.len() as _);
    ///
    ///     let combined = adler32_combine64(adler1, adler2, hi.len() as _);
    ///
    ///     assert_eq!(full, combined);
    /// }
    /// ```
    adler32_combine64,
    combine_adler
}

/// Like [`uncompress`] but takes a `usize` instead.
///
/// # Returns
///
/// Same as [`uncompress`].
///
/// # Safety
///
/// Same as [`uncompress`].
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(uncompress_z)))]
pub unsafe extern "C" fn uncompress_z(
    dest: *mut u8,
    destLen: *mut usize,
    source: *const u8,
    mut sourceLen: usize,
) -> c_int {
    // SAFETY: this wrapper forwards the documented source/destination spans and length output unchanged to the shared uncompress core.
    unsafe { uncompress2_z(dest, destLen, source, &raw mut sourceLen) }
}

/// Inflates `source` into `dest`, and writes the final inflated size into `destLen`.
///
/// Upon entry, `destLen` is the total size of the destination buffer, which must be large enough to hold the entire
/// uncompressed data. (The size of the uncompressed data must have been saved previously by the compressor and
/// transmitted to the decompressor by some mechanism outside the scope of this compression library.)
/// Upon exit, `destLen` is the actual size of the uncompressed data.
///
/// # Returns
///
/// * [`Z_OK`] if success
/// * [`Z_MEM_ERROR`] if there was not enough memory
/// * [`Z_BUF_ERROR`] if there was not enough room in the output buffer
/// * [`Z_DATA_ERROR`] if the input data was corrupted or incomplete
///
/// In the case where there is not enough room, [`uncompress`] will fill the output buffer with the uncompressed data up to that point.
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `destLen` is `NULL`
///     - `destLen` satisfies the requirements of `&mut *destLen`
/// * Either
///     - `dest` is `NULL`
///     - `dest` and `*destLen` satisfy the requirements of [`core::slice::from_raw_parts_mut::<MaybeUninit<u8>>`]
/// * Either
///     - `source` is `NULL`
///     - `source` and `sourceLen` satisfy the requirements of [`core::slice::from_raw_parts::<u8>`]
///
/// # Example
///
/// ```
/// use libz_rs_sys::{Z_OK, uncompress};
///
/// let source = [120, 156, 115, 75, 45, 42, 202, 44, 6, 0, 8, 6, 2, 108];
///
/// let mut dest = vec![0u8; 100];
/// let mut dest_len = dest.len() as _;
///
/// let err = unsafe {
///     uncompress(
///         dest.as_mut_ptr(),
///         &mut dest_len,
///         source.as_ptr(),
///         source.len() as _,
///     )
/// };
///
/// assert_eq!(err, Z_OK);
/// assert_eq!(dest_len, 6);
///
/// dest.truncate(dest_len as usize);
/// assert_eq!(dest, b"Ferris");
/// ```
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(uncompress)))]
pub unsafe extern "C" fn uncompress(
    dest: *mut u8,
    destLen: *mut c_ulong,
    source: *const u8,
    mut sourceLen: c_ulong,
) -> c_int {
    // SAFETY: this wrapper forwards the documented source/destination spans and length output unchanged to the shared uncompress core.
    unsafe { uncompress2(dest, destLen, source, &raw mut sourceLen) }
}

/// Like [`uncompress2`] but takes a `usize` instead.
///
/// # Returns
///
/// Same as [`uncompress2`].
///
/// # Safety
///
/// Same as [`uncompress2`].
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(uncompress2_z)))]
pub unsafe extern "C" fn uncompress2_z(
    dest: *mut u8,
    destLen: *mut usize,
    source: *const u8,
    sourceLen: *mut usize,
) -> c_int {
    // SAFETY: the caller supplies the initialized length objects and byte spans.
    unsafe { uncompress_impl(dest, destLen, source, sourceLen) }
}

/// Inflates `source` into `dest` like [`uncompress`], and writes the final inflated size into `destLen` and the number
/// of source bytes consumed into `sourceLen`.
///
/// Upon entry, `destLen` is the total size of the destination buffer, which must be large enough to hold the entire
/// uncompressed data. (The size of the uncompressed data must have been saved previously by the compressor and
/// transmitted to the decompressor by some mechanism outside the scope of this compression library.)
/// Upon exit, `destLen` is the actual size of the uncompressed data.
///
/// # Returns
///
/// * [`Z_OK`] if success
/// * [`Z_MEM_ERROR`] if there was not enough memory
/// * [`Z_BUF_ERROR`] if there was not enough room in the output buffer
/// * [`Z_DATA_ERROR`] if the input data was corrupted or incomplete
///
/// In the case where there is not enough room, [`uncompress2`] will fill the output buffer with the uncompressed data up to that point.
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `destLen` is `NULL`
///     - `destLen` satisfies the requirements of `&mut *destLen`
/// * Either
///     - `dest` is `NULL`
///     - `dest` and `*destLen` satisfy the requirements of [`core::slice::from_raw_parts_mut::<MaybeUninit<u8>>`]
/// * Either
///     - `source` is `NULL`
///     - `source` and `*sourceLen` satisfy the requirements of [`core::slice::from_raw_parts::<u8>`]
/// * `sourceLen` satisfies the requirements of `&mut *sourceLen`
/// Non-null length objects must be initialized. Overlapping buffers or length
/// objects, or spans exceeding the native address range, return `Z_STREAM_ERROR`
/// before creating references. Otherwise the caller must provide live storage
/// for all advertised extents.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(uncompress2)))]
pub unsafe extern "C" fn uncompress2(
    dest: *mut u8,
    destLen: *mut c_ulong,
    source: *const u8,
    sourceLen: *mut c_ulong,
) -> c_int {
    // SAFETY: preserve the caller's actual C-width length objects and spans.
    unsafe { uncompress_impl(dest, destLen, source, sourceLen) }
}

/// Decompresses as much data as possible, and stops when the input buffer becomes empty or the output buffer becomes full.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_END`] if the end of the compressed data has been reached and all uncompressed output has been produced
/// - [`Z_NEED_DICT`] if a preset dictionary is needed at this point
/// - [`Z_STREAM_ERROR`] if the stream state was inconsistent
/// - [`Z_DATA_ERROR`] if the input data was corrupted
/// - [`Z_MEM_ERROR`] if there was not enough memory
/// - [`Z_BUF_ERROR`] if no progress was possible or if there was not enough room in the output buffer when [`Z_FINISH`] is used
///
/// Note that [`Z_BUF_ERROR`] is not fatal, and [`inflate`] can be called again with more input and more output space to continue decompressing.
/// If [`Z_DATA_ERROR`] is returned, the application may then call [`inflateSync`] to look for a good compression block if a partial recovery of the data is to be attempted.
///
/// # Safety
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * For a matching codec state, either
///     - `strm.next_out` is `NULL`
///     - `strm.next_out` and `strm.avail_out` satisfy the requirements of [`core::slice::from_raw_parts_mut::<MaybeUninit<u8>>`]
/// * For a matching codec state, either
///     - `strm.next_in` is `NULL`
///     - `strm.next_in` and `strm.avail_in` satisfy the requirements of [`core::slice::from_raw_parts::<u8>`]
/// * Any non-empty input/output spans must not overlap each other, `strm`, or the live inflate
///   state allocation referenced by `strm.state`.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflate)))]
pub unsafe extern "C" fn inflate(strm: *mut z_stream, flush: i32) -> i32 {
    // SAFETY: the `inflate` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    let flush = InflateFlush::try_from(flush).unwrap_or_default();
    // SAFETY: the stream was bound above, and the FFI contract supplies the live input/output spans and non-overlap required by the inflate core.
    (unsafe { zlib_rs::inflate::inflate(stream, flush) }) as _
}

/// Deallocates all dynamically allocated data structures for this stream.
///
/// This function discards any unprocessed input and does not flush any pending output.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the stream state was inconsistent
///
/// # Safety
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateEnd)))]
pub unsafe extern "C" fn inflateEnd(strm: *mut z_stream) -> i32 {
    // SAFETY: the `inflateEnd` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    zlib_rs::inflate::end(stream);
    ReturnCode::Ok as _
}

/// Initializes the state for decompression
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_MEM_ERROR`] if there was not enough memory
/// - [`Z_VERSION_ERROR`] if the zlib library version is incompatible with the version assumed by the caller
/// - [`Z_STREAM_ERROR`] if a parameter is invalid, such as a null pointer to the `window` or an
///   invalid `windowBits`.
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned writable storage for a stream; only the required fields below need be initialized
/// * Either
///     - `version` is NULL
///     - `version` satisfies the requirements of [`core::ffi::CStr::from_ptr`]
/// * If `strm` is not `NULL`, the following fields contain valid values
///     - `zalloc`
///     - `zfree`
///     - `opaque`
/// * The stream has no unreleased codec state. Custom allocator callbacks and
///   their context must obey the allocator contract through final release, including copies.
/// * The `window` pointer points to an allocation of `1 << windowBits` bytes
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateBackInit_)))]
pub unsafe extern "C" fn inflateBackInit_(
    strm: z_streamp,
    windowBits: c_int,
    window: *mut c_uchar,
    version: *const c_char,
    stream_size: c_int,
) -> c_int {
    // SAFETY: the initialization contract requires non-null `version` to be a valid C string; the helper handles null and validates the ABI stream size.
    if !unsafe { is_version_compatible(version, stream_size) } {
        return ReturnCode::VersionError as _;
    }

    if window.is_null() {
        return ReturnCode::StreamError as _;
    }

    if !(MIN_WBITS..=MAX_WBITS).contains(&windowBits) {
        return ReturnCode::StreamError as _;
    }

    let config = InflateConfig {
        window_bits: windowBits,
    };

    // SAFETY: the C initializer guarantees the fresh storage and callback contract.
    // The supplied window remains live for the callback-driven stream lifetime.
    unsafe {
        initialize_abi_stream(strm, |shell| {
            zlib_rs::inflate::back_init_raw(shell, config, window)
        })
    }
}

/// Decompresses as much data as possible, and stops when the input buffer becomes empty or the output buffer becomes full.
///
/// ## Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * For a matching callback state, initialize `strm.next_in`. If non-null, initialize
///   `strm.avail_in` and supply that many
///   readable bytes. If null, `strm.avail_in` need not be initialized.
/// * If `in_` is present, every non-zero callback result supplies a non-null readable span that
///   remains unchanged until the next input callback or this function returns; `in_desc` remains
///   valid for the callback's use.
/// * If `out` is present, it does not mutate or invalidate the `inflateBackInit_` output window
///   while this function runs; `out_desc` remains valid for the callback's use.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateBack)))]
pub unsafe extern "C" fn inflateBack(
    strm: z_streamp,
    in_: Option<in_func>,
    in_desc: *mut c_void,
    out: Option<out_func>,
    out_desc: *mut c_void,
) -> c_int {
    // SAFETY: The caller supplies exclusive library-initialized stream storage or null; the converter checks the callback codec kind.
    let Some(strm) = (unsafe { InflateStream::from_back_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };

    let Some(in_) = in_ else {
        return ReturnCode::StreamError as _;
    };

    let Some(out) = out else {
        return ReturnCode::StreamError as _;
    };

    // SAFETY: the public contract above governs the initial input, callback-provided spans, descriptors, and caller window for this inflateBack run.
    (unsafe { zlib_rs::inflate::back(strm, in_, in_desc, out, out_desc) }) as _
}

/// Deallocates all dynamically allocated data structures for this stream.
///
/// This function discards any unprocessed input and does not flush any pending output.
///
/// ## Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the stream state was inconsistent
///
/// ## Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateBackEnd)))]
pub unsafe extern "C" fn inflateBackEnd(strm: z_streamp) -> c_int {
    // SAFETY: Non-null stream storage has initialized library-owned fields and is exclusive; the converter checks the callback codec kind.
    let Some(stream) = (unsafe { InflateStream::from_back_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };

    zlib_rs::inflate::back_end(stream);

    ReturnCode::Ok as _
}

/// Sets the destination stream as a complete copy of the source stream.
///
/// This function can be useful when randomly accessing a large stream.
/// The first pass through the stream can periodically record the inflate state,
/// allowing restarting inflate at those points when randomly accessing the stream.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_MEM_ERROR`] if there was not enough memory
/// - [`Z_STREAM_ERROR`] if the source stream state was inconsistent (such as zalloc being NULL)
///
/// The `msg` field is left unchanged in both source and destination.
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `dest` is `NULL`
///     - `dest` points to writable, aligned shell storage which owns no live state.
/// * Either
///     - `source` is `NULL`
///     - `source` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
/// Overlapping source and destination shells are rejected before either is borrowed.
/// Destination storage must otherwise be disjoint from the source state allocation
/// and its retained caller-owned buffers.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateCopy)))]
pub unsafe extern "C" fn inflateCopy(dest: *mut z_stream, source: *const z_stream) -> i32 {
    if !abi_span::shells_disjoint(dest, source) {
        return ReturnCode::StreamError as _;
    }

    // SAFETY: dest identifies a writable, suitably aligned uninitialized z_stream-sized allocation under inflateCopy’s contract.
    let Some(dest) = (unsafe { dest.cast::<MaybeUninit<InflateStream>>().as_mut() }) else {
        return ReturnCode::StreamError as _;
    };

    // SAFETY: source identifies live library-initialized stream storage disjoint from the destination; the converter checks null and codec kind.
    let Some(source) = (unsafe { InflateStream::from_stream_ref(source) }) else {
        return ReturnCode::StreamError as _;
    };

    zlib_rs::inflate::copy(dest, source) as _
}

/// Gives information about the current location of the input stream.
///
/// This function marks locations in the input data for random access, which may be at bit positions, and notes those cases where the output of a code may span boundaries of random access blocks. The current location in the input stream can be determined from `avail_in` and `data_type` as noted in the description for the [`Z_BLOCK`] flush parameter for [`inflate`].
///
/// A code is being processed if [`inflate`] is waiting for more input to complete decoding of the code, or if it has completed decoding but is waiting for more output space to write the literal or match data.
///
/// # Returns
///
/// This function returns two values, one in the lower 16 bits of the return value, and the other in the remaining upper bits, obtained by shifting the return value down 16 bits.
///
/// - If the upper value is `-1` and the lower value is zero, then [`inflate`] is currently decoding information outside of a block.
/// - If the upper value is `-1` and the lower value is non-zero, then [`inflate`] is in the middle of a stored block, with the lower value equaling the number of bytes from the input remaining to copy.
/// - If the upper value is not `-1`, then it is the number of bits back from the current bit position in the input of the code (literal or length/distance pair) currently being processed. In that case the lower value is the number of bytes already emitted for that code.
/// - `-65536` if the provided source stream state was inconsistent.
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateMark)))]
#[must_use = "The returned mark describes the current inflate position."]
pub unsafe extern "C" fn inflateMark(strm: *const z_stream) -> c_long {
    // SAFETY: the `inflateMark` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_ref(strm) }) else {
        return -65536;
    };
    zlib_rs::inflate::mark(stream)
}

/// Skips invalid compressed data until
///
/// Skip invalid compressed data until a possible full flush point (see the description of deflate with [`Z_FULL_FLUSH`]) can be found,
/// or until all available input is skipped. No output is provided.
///
/// [`inflateSync`] searches for a `00 00 FF FF` pattern in the compressed data.
/// All full flush points have this pattern, but not all occurrences of this pattern are full flush points.
///
/// # Returns
///
/// - [`Z_OK`] if a possible full flush point has been found
/// - [`Z_BUF_ERROR`] if no more input was provided
/// - [`Z_DATA_ERROR`] if no flush point has been found
/// - [`Z_STREAM_ERROR`] if the stream structure was inconsistent
///
/// In the success case, the application may save the current value of `total_in` which indicates where valid compressed data was found.
/// In the error case, the application may repeatedly call [`inflateSync`], providing more input each time, until success or end of the input data.
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * For a matching inflate state, if `strm.avail_in != 0`, `strm.next_in` must point to a readable span
///   of at least `strm.avail_in` bytes.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateSync)))]
pub unsafe extern "C" fn inflateSync(strm: *mut z_stream) -> i32 {
    // SAFETY: the `inflateSync` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    // SAFETY: the FFI contract supplies readable nonempty input.
    (unsafe { zlib_rs::inflate::sync(stream) }) as _
}

#[doc(hidden)]
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, readable stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateSyncPoint)))]
pub unsafe extern "C" fn inflateSyncPoint(strm: *mut z_stream) -> i32 {
    // SAFETY: the `inflateSyncPoint` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_ref(strm.cast_const()) }) else {
        return ReturnCode::StreamError as _;
    };
    c_int::from(zlib_rs::inflate::sync_point(stream))
}

/// Initializes the state for decompression
///
/// A call to [`inflateInit_`] is equivalent to [`inflateInit2_`] where `windowBits` is 15.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_MEM_ERROR`] if there was not enough memory
/// - [`Z_VERSION_ERROR`] if the zlib library version is incompatible with the version assumed by the caller
/// - [`Z_STREAM_ERROR`] if a parameter is invalid, such as a null pointer to the structure
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned writable storage for a stream; only the required fields below need be initialized
/// * Either
///     - `version` is NULL
///     - `version` satisfies the requirements of [`core::ffi::CStr::from_ptr`]
/// * If `strm` is not `NULL`, the following fields contain valid values
///     - `zalloc`
///     - `zfree`
///     - `opaque`
/// * The stream has no unreleased codec state. Custom allocator callbacks and
///   their context must obey the allocator contract through final release, including copies.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateInit_)))]
pub unsafe extern "C" fn inflateInit_(
    strm: z_streamp,
    version: *const c_char,
    stream_size: c_int,
) -> c_int {
    let config = InflateConfig::default();
    // SAFETY: This wrapper forwards the caller-provided stream storage, version string and size under the identical inflateInit2_ contract.
    unsafe { inflateInit2_(strm, config.window_bits, version, stream_size) }
}

/// Initializes the state for decompression
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_MEM_ERROR`] if there was not enough memory
/// - [`Z_VERSION_ERROR`] if the zlib library version is incompatible with the version assumed by the caller
/// - [`Z_STREAM_ERROR`] if a parameter is invalid, such as a null pointer to the structure
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned writable storage for a stream; only the required fields below need be initialized
/// * Either
///     - `version` is NULL
///     - `version` satisfies the requirements of [`core::ffi::CStr::from_ptr`]
/// * If `strm` is not `NULL`, the following fields contain valid values
///     - `zalloc`
///     - `zfree`
///     - `opaque`
/// * The stream has no unreleased codec state. Custom allocator callbacks and
///   their context must obey the allocator contract through final release, including copies.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateInit2_)))]
pub unsafe extern "C" fn inflateInit2_(
    strm: z_streamp,
    windowBits: c_int,
    version: *const c_char,
    stream_size: c_int,
) -> c_int {
    // SAFETY: the initialization contract requires non-null `version` to be a valid C string; the helper handles null and validates the ABI stream size.
    if unsafe { is_version_compatible(version, stream_size) } {
        // SAFETY: compatible version and C stream layout were verified;
        // the caller-supplied writable stream pointer is forwarded intact.
        unsafe { inflateInit2(strm, windowBits) }
    } else {
        ReturnCode::VersionError as _
    }
}

/// Helper that implements the actual initialization logic
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned writable storage for a stream; only the required fields below need be initialized
/// * If `strm` is not `NULL`, the following fields contain valid values
///     - `zalloc`
///     - `zfree`
///     - `opaque`
/// * The stream has no unreleased codec state. Custom allocator callbacks and
///   their context must obey the allocator contract through final release, including copies.
unsafe extern "C" fn inflateInit2(strm: z_streamp, windowBits: c_int) -> c_int {
    let config = InflateConfig {
        window_bits: windowBits,
    };

    // SAFETY: the C initializer guarantees the fresh storage and callback contract.
    unsafe { initialize_abi_stream(strm, |shell| zlib_rs::inflate::init(shell, config)) }
}

/// Inserts bits in the inflate input stream.
///
/// The intent is that this function is used to start inflating at a bit position in the middle of a byte.
/// The provided bits will be used before any bytes are used from the input cursor.
/// This function should only be used with raw inflate, and should be used before the first [`inflate`] call after [`inflateInit2_`] or [`inflateReset`].
/// bits must be less than or equal to 16, and that many of the least significant bits of value will be inserted in the input.
///
/// If bits is negative, then the input stream bit buffer is emptied. Then [`inflatePrime`] can be called again to put bits in the buffer.
/// This is used to clear out bits leftover after feeding inflate a block description prior to feeding inflate codes.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the source stream state was inconsistent
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflatePrime)))]
pub unsafe extern "C" fn inflatePrime(strm: *mut z_stream, bits: i32, value: i32) -> i32 {
    // SAFETY: the `inflatePrime` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    zlib_rs::inflate::prime(stream, bits, value) as _
}

/// Equivalent to [`inflateEnd`] followed by [`inflateInit_`], but does not free and reallocate the internal decompression state.
///
/// The stream will keep attributes that may have been set by [`inflateInit2_`].
/// The stream's `total_in`, `total_out`, `adler`, and `msg` fields are initialized.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the source stream state was inconsistent
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateReset)))]
pub unsafe extern "C" fn inflateReset(strm: *mut z_stream) -> i32 {
    // SAFETY: the `inflateReset` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    zlib_rs::inflate::reset(stream) as _
}

/// This function is the same as [`inflateReset`], but it also permits changing the wrap and window size requests.
///
/// The `windowBits` parameter is interpreted the same as it is for [`inflateInit2_`].
/// If the window size is changed, then the memory allocated for the window is freed, and the window will be reallocated by [`inflate`] if needed.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the source stream state was inconsistent, or if the `windowBits`
///   parameter is invalid
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateReset2)))]
pub unsafe extern "C" fn inflateReset2(strm: *mut z_stream, windowBits: c_int) -> i32 {
    // SAFETY: the `inflateReset2` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    let config = InflateConfig {
        window_bits: windowBits,
    };
    zlib_rs::inflate::reset_with_config(stream, config) as _
}

/// Initializes the decompression dictionary from the given uncompressed byte sequence.
///
/// This function must be called immediately after a call of [`inflate`], if that call returned [`Z_NEED_DICT`].
/// The dictionary chosen by the compressor can be determined from the Adler-32 value returned by that call of inflate.
/// The compressor and decompressor must use exactly the same dictionary (see [`deflateSetDictionary`]).
/// For raw inflate, this function can be called at any time to set the dictionary.
/// If the provided dictionary is smaller than the window and there is already data in the window, then the provided dictionary will amend what's there.
/// The application must insure that the same dictionary that was used for compression is provided.
///
/// [`inflateSetDictionary`] does not perform any decompression: this will be done by subsequent calls of [`inflate`].
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the source stream state was inconsistent or `dictionary` is `NULL`
/// - [`Z_DATA_ERROR`] if the given dictionary doesn't match the expected one (i.e. it has an incorrect Adler-32 value).
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * Either
///     - `dictionary` is `NULL`
///     - `dictionary` and `dictLength` satisfy the requirements of [`core::slice::from_raw_parts_mut::<u8>`]
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateSetDictionary)))]
pub unsafe extern "C" fn inflateSetDictionary(
    strm: *mut z_stream,
    dictionary: *const u8,
    dictLength: c_uint,
) -> c_int {
    // SAFETY: the `inflateSetDictionary` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };

    // A nonzero dictionary length requires a readable backing buffer. In
    // particular, never silently reinterpret (NULL, nonzero) as an empty
    // dictionary in raw mode, where that would otherwise return success.
    let dict = if dictLength == 0 {
        &[][..]
    } else {
        // SAFETY: The dictionary pointer and length satisfy the documented readable span contract, or null; the helper checks null.
        let Some(dict) = (unsafe { slice_from_raw_parts(dictionary, dictLength as usize) }) else {
            return ReturnCode::StreamError as _;
        };
        dict
    };

    zlib_rs::inflate::set_dictionary(stream, dict) as _
}

/// Requests that gzip header information be stored in the provided [`gz_header`] structure.
///
/// The [`inflateGetHeader`] function may be called after [`inflateInit2_`] or [`inflateReset`], and before the first call of [`inflate`].
/// As [`inflate`] processes the gzip stream, `head.done` is zero until the header is completed, at which time `head.done` is set to one.
/// If a zlib stream is being decoded, then `head.done` is set to `-1` to indicate that there will be no gzip header information forthcoming.
/// Note that [`Z_BLOCK`] can be used to force [`inflate`] to return immediately after header processing is complete and before any actual data is decompressed.
///
/// - The `text`, `time`, `xflags`, and `os` fields are filled in with the gzip header contents.
/// - `hcrc` is set to true if there is a header CRC. (The header CRC was valid if done is set to one.)
/// - If `extra` is not `NULL`, then `extra_max` contains the maximum number of bytes to write to extra.
///   Once `done` is `true`, `extra_len` contains the actual extra field length,
///   and `extra` contains the extra field, or that field truncated if `extra_max` is less than `extra_len`.
/// - If `name` is not `NULL`, then up to `name_max` characters are written there, terminated with a zero unless the length is greater than `name_max`.
/// - If `comment` is not `NULL`, then up to `comm_max` characters are written there, terminated with a zero unless the length is greater than `comm_max`.
///
/// When any of `extra`, `name`, or `comment` are not `NULL` and the respective field is not present in the header, then that field is set to `NULL` to signal its absence.
/// This allows the use of [`deflateSetHeader`] with the returned structure to duplicate the header. However if those fields are set to allocated memory,
/// then the application will need to save those pointers elsewhere so that they can be eventually freed.
///
/// If [`inflateGetHeader`] is not used, then the header information is simply discarded. The header is always checked for validity, including the header CRC if present.
/// [`inflateReset`] will reset the process to discard the header information.
/// The application would need to call [`inflateGetHeader`] again to retrieve the header from the next gzip stream.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the source stream state was inconsistent (such as zalloc being NULL)
///
/// # Safety
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * Either
///     - `head` is `NULL`
///     - `head` remains valid and exclusively writable while the stream or any copy may still
///       populate it. The caller must not access it concurrently with such an inflate operation,
///       or inflate concurrently on copies sharing the registration.
/// * A non-null `head` is aligned and writable. Initialize the `extra`, `name` and
///   `comment` pointers and the capacities for non-null pointers only. Other fields
///   need not be initialized.
///     - if `head.extra` is not NULL, it must be writable for at least `head.extra_max` bytes
///     - if `head.name` is not NULL, it must be writable for at least `head.name_max` bytes
///     - if `head.comment` is not NULL, it must be writable for at least `head.comm_max` bytes
/// * The header and nested destinations must be disjoint from the codec state and caller input/output spans.
///   Nested destinations must not overlap the header itself.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateGetHeader)))]
pub unsafe extern "C" fn inflateGetHeader(strm: z_streamp, head: gz_headerp) -> c_int {
    // SAFETY: The caller supplies library-initialized stream storage; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };

    // SAFETY: the caller supplies the partially initialized header storage and nested output contract.
    (unsafe { zlib_rs::inflate::get_header(stream, head) }) as i32
}

#[doc(hidden)]
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateUndermine)))]
pub unsafe extern "C" fn inflateUndermine(strm: *mut z_stream, subvert: i32) -> c_int {
    // SAFETY: the `inflateUndermine` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    zlib_rs::inflate::undermine(stream, subvert) as i32
}

#[doc(hidden)]
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateValidate)))]
pub unsafe extern "C" fn inflateValidate(strm: *mut z_stream, check: i32) -> c_int {
    // SAFETY: the `inflateValidate` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };

    zlib_rs::inflate::validate(stream, check != 0);

    ReturnCode::Ok as _
}

#[doc(hidden)]
/// ## Safety
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateResetKeep)))]
pub unsafe extern "C" fn inflateResetKeep(strm: *mut z_stream) -> c_int {
    // SAFETY: the `inflateResetKeep` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    zlib_rs::inflate::reset_keep(stream) as _
}

// undocumented but exposed function
#[doc(hidden)]
/// Returns the number of codes used.
///
/// # Safety
///
/// The caller must guarantee that either:
///
/// - `strm` is `NULL`, or
/// - `strm` points to aligned, readable stream storage
///   with the initialized library-owned fields described in the module safety contract.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateCodesUsed)))]
pub unsafe extern "C" fn inflateCodesUsed(strm: *mut z_stream) -> c_ulong {
    // SAFETY: the `inflateCodesUsed` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_ref(strm.cast_const()) }) else {
        return c_ulong::MAX;
    };
    zlib_rs::inflate::codes_used(stream) as c_ulong
}

/// Compresses as much data as possible, and stops when the input buffer becomes empty or the output buffer becomes full.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_END`] if the end of the compressed data has been reached and all uncompressed output has been produced
/// - [`Z_STREAM_ERROR`] if the stream state was inconsistent
/// - [`Z_BUF_ERROR`] if no progress was possible or if there was not enough room in the output buffer when [`Z_FINISH`] is used
///
/// Note that [`Z_BUF_ERROR`] is not fatal, and [`deflate`] can be called again with more input and more output space to continue decompressing.
///
/// # Safety
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * For a matching codec state, either
///     - `strm.next_out` is `NULL`
///     - `strm.next_out` and `strm.avail_out` satisfy the requirements of [`core::slice::from_raw_parts_mut::<MaybeUninit<u8>>`]
/// * For a matching codec state, either
///     - `strm.next_in` is `NULL`
///     - `strm.next_in` and `strm.avail_in` satisfy the requirements of [`core::slice::from_raw_parts::<u8>`]
/// * The input and output spans must be disjoint from each other, the codec state, and header storage.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflate)))]
pub unsafe extern "C" fn deflate(strm: *mut z_stream, flush: i32) -> c_int {
    // SAFETY: the `deflate` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    match DeflateFlush::try_from(flush) {
        // SAFETY: the caller guarantees the live disjoint input and output spans.
        Ok(flush) => unsafe { zlib_rs::deflate::deflate(stream, flush) as _ },
        Err(()) => ReturnCode::StreamError as _,
    }
}

/// Provides gzip header information for when a gzip stream is requested by [`deflateInit2_`].
///
/// [`deflateSetHeader`] may be called after [`deflateInit2_`] or [`deflateReset`]) and before the first call of [`deflate`]. The header's `text`, `time`, `os`, `extra`, `name`, and `comment` fields in the provided [`gz_header`] structure are written to the gzip header (xflag is ignored — the extra flags are set according to the compression level).
///
/// The caller must assure that, if not `NULL`, `name` and `comment` are terminated with a zero byte, and that if `extra` is not NULL, that `extra_len` bytes are available there.
/// If `hcrc` is true, a gzip header crc is included.
///
/// If [`deflateSetHeader`] is not used, the default gzip header has text false, the time set to zero, and os set to the current operating system, with no extra, name, or comment fields. As in current zlib and zlib-ng implementations, a configured header remains associated with the stream across [`deflateReset`] and [`deflateResetKeep`]. Call [`deflateSetHeader`] again (including with a `NULL` header to restore the default) before the next [`deflate`] call to change it.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the stream state was inconsistent
///
/// # Safety
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * Either
///     - `head` is `NULL`
///     - `head` is aligned storage with initialized `text`, `time`, `os`, `hcrc`,
///       `extra`, `name` and `comment` fields, and `extra_len` if `extra` is non-null.
///       Other fields need not be initialized. The header and nested storage remain valid while the stream or any copy retains it,
///       including across resets and bound queries. The header must not change during partial
///       header emission or concurrently with any reading operation. It must not overlap
///       the codec state or caller output and satisfies the following:
///         - `head.extra` is `NULL` or is readable for at least `head.extra_len` bytes
///         - `head.name` is `NULL` or satisfies the requirements of [`core::ffi::CStr::from_ptr`]
///         - `head.comment` is `NULL` or satisfies the requirements of [`core::ffi::CStr::from_ptr`]
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateSetHeader)))]
pub unsafe extern "C" fn deflateSetHeader(strm: *mut z_stream, head: gz_headerp) -> c_int {
    // SAFETY: The caller provides a live, exclusively borrowed deflate stream for non-null strm; the converter handles null.
    let Some(stream) = (unsafe { DeflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };

    // SAFETY: the caller supplies the partially initialized header storage and nested input contract.
    (unsafe { zlib_rs::deflate::set_header(stream, head) }) as _
}

/// Returns an upper bound on the compressed size after deflation of `sourceLen` bytes.
///
/// This function must be called after [`deflateInit_`] or [`deflateInit2_`].
/// This would be used to allocate an output buffer for deflation in a single pass, and so would be called before [`deflate`].
/// If that first [`deflate`] call is provided the `sourceLen` input bytes, an output buffer allocated to the size returned by [`deflateBound`],
/// and the flush value [`Z_FINISH`], then [`deflate`] is guaranteed to return [`Z_STREAM_END`].
///
/// Note that it is possible for the compressed size to be larger than the value returned by [`deflateBound`]
/// if flush options other than [`Z_FINISH`] or [`Z_NO_FLUSH`] are used.
///
/// ## Safety
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, readable stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateBound_z)))]
pub unsafe extern "C" fn deflateBound_z(strm: *mut z_stream, sourceLen: usize) -> usize {
    zlib_rs::deflate::bound(
        // SAFETY: the `deflateBound_z` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
        unsafe { DeflateStream::from_stream_ref(strm.cast_const()) },
        sourceLen,
    )
}

/// Returns an upper bound on the compressed size after deflation of `sourceLen` bytes.
///
/// This function must be called after [`deflateInit_`] or [`deflateInit2_`].
/// This would be used to allocate an output buffer for deflation in a single pass, and so would be called before [`deflate`].
/// If that first [`deflate`] call is provided the `sourceLen` input bytes, an output buffer allocated to the size returned by [`deflateBound`],
/// and the flush value [`Z_FINISH`], then [`deflate`] is guaranteed to return [`Z_STREAM_END`].
///
/// Note that it is possible for the compressed size to be larger than the value returned by [`deflateBound`]
/// if flush options other than [`Z_FINISH`] or [`Z_NO_FLUSH`] are used.
///
/// ## Safety
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, readable stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateBound)))]
pub unsafe extern "C" fn deflateBound(strm: *mut z_stream, sourceLen: c_ulong) -> c_ulong {
    zlib_rs::deflate::bound(
        // SAFETY: the `deflateBound` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
        unsafe { DeflateStream::from_stream_ref(strm.cast_const()) },
        c_ulong_to_usize_wrapping(sourceLen),
    ) as c_ulong
}

/// Like [`compress`] but takes a `usize` instead.
///
/// # Returns
///
/// Same as [`compress`].
///
/// # Safety
///
/// Same as [`compress`].
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(compress_z)))]
pub unsafe extern "C" fn compress_z(
    dest: *mut Bytef,
    destLen: *mut usize,
    source: *const Bytef,
    sourceLen: usize,
) -> c_int {
    // SAFETY: `compress_z` forwards only the raw operation whose preconditions are part of the FFI contract documented above.
    unsafe {
        compress2_z(
            dest,
            destLen,
            source,
            sourceLen,
            DeflateConfig::default().level,
        )
    }
}

/// Compresses `source` into `dest`, and writes the final deflated size into `destLen`.
///
///`sourceLen` is the byte length of the source buffer.
/// Upon entry, `destLen` is the total size of the destination buffer,
/// which must be at least the value returned by `compressBound(sourceLen)`.
/// Upon exit, `destLen` is the actual size of the compressed data.
///
/// A call to [`compress`] is equivalent to [`compress2`] with a level parameter of [`Z_DEFAULT_COMPRESSION`].
///
/// # Returns
///
/// * [`Z_OK`] if success
/// * [`Z_MEM_ERROR`] if there was not enough memory
/// * [`Z_BUF_ERROR`] if there was not enough room in the output buffer
///
/// # Safety
///
/// The caller must guarantee that
///
/// * The `destLen` pointer satisfies the requirements of [`core::ptr::read`]
/// * Either
///     - `dest` is `NULL`
///     - `dest` and `*destLen` satisfy the requirements of [`core::slice::from_raw_parts_mut::<MaybeUninit<u8>>`]
/// * Either
///     - `source` is `NULL`
///     - `source` and `sourceLen` satisfy the requirements of [`core::slice::from_raw_parts`]
///
/// # Example
///
/// ```
/// use libz_rs_sys::{Z_OK, compress};
///
/// let source = b"Ferris";
///
/// let mut dest = vec![0u8; 100];
/// let mut dest_len = dest.len() as _;
///
/// let err = unsafe {
///     compress(
///         dest.as_mut_ptr(),
///         &mut dest_len,
///         source.as_ptr(),
///         source.len() as _,
///     )
/// };
///
/// assert_eq!(err, Z_OK);
/// assert_eq!(dest_len, 14);
///
/// dest.truncate(dest_len as usize);
/// assert_eq!(dest, [120, 156, 115, 75, 45, 42, 202, 44, 6, 0, 8, 6, 2, 108]);
/// ```
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(compress)))]
pub unsafe extern "C" fn compress(
    dest: *mut Bytef,
    destLen: *mut c_ulong,
    source: *const Bytef,
    sourceLen: c_ulong,
) -> c_int {
    // SAFETY: `compress` forwards only the raw operation whose preconditions are part of the FFI contract documented above.
    unsafe {
        compress2(
            dest,
            destLen,
            source,
            sourceLen,
            DeflateConfig::default().level,
        )
    }
}

/// Like [`compress2`] but takes a `usize` instead.
///
/// # Returns
///
/// Same as [`compress2`].
///
/// # Safety
///
/// Same as [`compress2`].
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(compress2_z)))]
pub unsafe extern "C" fn compress2_z(
    dest: *mut Bytef,
    destLen: *mut usize,
    source: *const Bytef,
    sourceLen: usize,
    level: c_int,
) -> c_int {
    // SAFETY: the caller supplies the initialized length object and byte spans.
    unsafe { compress_impl(dest, destLen, source, sourceLen, level) }
}

/// Compresses `source` into `dest`, and writes the final deflated size into `destLen`.
///
/// The level parameter has the same meaning as in [`deflateInit_`].
/// `sourceLen` is the byte length of the source buffer.
/// Upon entry, `destLen` is the total size of the destination buffer,
/// which must be at least the value returned by `compressBound(sourceLen)`.
/// Upon exit, `destLen` is the actual size of the compressed data.
///
/// # Returns
///
/// * [`Z_OK`] if success
/// * [`Z_MEM_ERROR`] if there was not enough memory
/// * [`Z_BUF_ERROR`] if there was not enough room in the output buffer
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `destLen` is `NULL`
///     - `destLen` satisfies the requirements of `&mut *destLen`
/// * Either
///     - `dest` is `NULL`
///     - `dest` and `*destLen` satisfy the requirements of [`core::slice::from_raw_parts_mut::<MaybeUninit<u8>>`]
/// * Either
///     - `source` is `NULL`
///     - `source` and `sourceLen` satisfy the requirements of [`core::slice::from_raw_parts`]
/// Non-null length objects must be initialized. Overlapping buffers or length
/// objects, or spans exceeding the native address range, return `Z_STREAM_ERROR`
/// before creating references. Otherwise the caller must provide live storage
/// for all advertised extents.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(compress2)))]
pub unsafe extern "C" fn compress2(
    dest: *mut Bytef,
    destLen: *mut c_ulong,
    source: *const Bytef,
    sourceLen: c_ulong,
    level: c_int,
) -> c_int {
    // SAFETY: preserve the caller's actual C-width length object and spans.
    unsafe { compress_impl(dest, destLen, source, sourceLen, level) }
}

/// Returns an upper bound on the compressed size after [`compress`] or [`compress2`] on `sourceLen` bytes.
///
/// Can be used before a [`compress`] or [`compress2`] call to allocate the destination buffer.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(compressBound_z)))]
#[must_use = "The bound is needed to size the destination buffer."]
pub const extern "C" fn compressBound_z(sourceLen: usize) -> usize {
    zlib_rs::deflate::compress_bound_abi(sourceLen)
}

/// Returns an upper bound on the compressed size after [`compress`] or [`compress2`] on `sourceLen` bytes.
///
/// Can be used before a [`compress`] or [`compress2`] call to allocate the destination buffer.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(compressBound)))]
#[must_use = "The bound is needed to size the destination buffer."]
pub const extern "C" fn compressBound(sourceLen: c_ulong) -> c_ulong {
    zlib_rs::deflate::compress_bound_abi(c_ulong_to_usize_wrapping(sourceLen)) as c_ulong
}

/// Deallocates all dynamically allocated data structures for this stream.
///
/// This function discards any unprocessed input and does not flush any pending output.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the stream state was inconsistent
/// - [`Z_DATA_ERROR`] if the stream was freed prematurely (some input or output was discarded)
///
/// In the error case, `strm.msg` may be set but then points to a static string (which must not be deallocated).
///
/// # Safety
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateEnd)))]
pub unsafe extern "C" fn deflateEnd(strm: *mut z_stream) -> i32 {
    // SAFETY: the `deflateEnd` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    match zlib_rs::deflate::end(stream) {
        Ok(()) => ReturnCode::Ok as _,
        Err(code) => code as _,
    }
}

/// This function is equivalent to [`deflateEnd`] followed by [`deflateInit_`], but does not free and reallocate the internal compression state.
///
/// This function will leave the compression level and any other attributes that may have been set unchanged.
/// The stream's `total_in`, `total_out`, `adler`, and `msg` fields are initialized.
///
/// ## Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the stream state was inconsistent
///
/// ## Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateReset)))]
pub unsafe extern "C" fn deflateReset(strm: *mut z_stream) -> i32 {
    // SAFETY: the `deflateReset` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    zlib_rs::deflate::reset(stream) as _
}

#[doc(hidden)]
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateResetKeep)))]
pub unsafe extern "C" fn deflateResetKeep(strm: *mut z_stream) -> c_int {
    // SAFETY: the `deflateResetKeep` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    zlib_rs::deflate::reset_keep(stream) as _
}

/// Dynamically update the compression level and compression strategy.
///
/// This can be used to switch between compression and straight copy of the input data,
/// or to switch to a different kind of input data requiring a different strategy.
///
/// The interpretation of level and strategy is as in [`deflateInit2_`].
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the stream state was inconsistent or if a parameter was invalid
/// - [`Z_BUF_ERROR`] if there was not enough output space to complete the compression of the available input data before a change in the strategy or approach.
///
/// Note that in the case of a [`Z_BUF_ERROR`], the parameters are not changed.
/// A return value of [`Z_BUF_ERROR`] is not fatal, in which case [`deflateParams`] can be retried with more output space.
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * The caller must uphold the input/output buffer contract of [`deflate`] for any block flush.
/// * For a matching deflate state, if a change requires flushing an existing block, initialize the input and output
///   cursor fields and uphold the same disjoint-buffer requirements as [`deflate`].
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateParams)))]
pub unsafe extern "C" fn deflateParams(strm: z_streamp, level: c_int, strategy: c_int) -> c_int {
    let Ok(strategy) = Strategy::try_from(strategy) else {
        return ReturnCode::StreamError as _;
    };

    // SAFETY: the `deflateParams` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    // SAFETY: the deflateParams caller guarantees the same I/O spans as deflate.
    unsafe { zlib_rs::deflate::params(stream, level, strategy) as _ }
}

/// Initializes the compression dictionary from the given byte sequence without producing any compressed output.
///
/// This function may be called after [`deflateInit_`], [`deflateInit2_`] or [`deflateReset`]) and before the first call of [`deflate`].
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the stream state was inconsistent
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * Either
///     - `dictionary` is `NULL`
///     - `dictionary` and `dictLength` satisfy the requirements of [`core::slice::from_raw_parts_mut::<u8>`]
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateSetDictionary)))]
pub unsafe extern "C" fn deflateSetDictionary(
    strm: z_streamp,
    dictionary: *const Bytef,
    dictLength: uInt,
) -> c_int {
    // SAFETY: The caller provides a readable dictionary span for a non-null pointer; the helper checks null before forming a slice.
    let Some(dictionary) = (unsafe { slice_from_raw_parts(dictionary, dictLength as usize) })
    else {
        return ReturnCode::StreamError as _;
    };

    // SAFETY: the `deflateSetDictionary` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    zlib_rs::deflate::set_dictionary(stream, dictionary) as _
}

/// Inserts bits in the deflate output stream.
///
/// The intent is that this function is used to start off the deflate output with the bits leftover from a previous deflate stream when appending to it.
/// As such, this function can only be used for raw deflate, and must be used before the first [`deflate`] call after a [`deflateInit2_`] or [`deflateReset`].
/// bits must be less than or equal to 16, and that many of the least significant bits of value will be inserted in the output.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_BUF_ERROR`] if there was not enough room in the internal buffer to insert the bits
/// - [`Z_STREAM_ERROR`] if the source stream state was inconsistent
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflatePrime)))]
pub unsafe extern "C" fn deflatePrime(strm: z_streamp, bits: c_int, value: c_int) -> c_int {
    // SAFETY: the `deflatePrime` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };
    zlib_rs::deflate::prime(stream, bits, value) as _
}

/// Returns the number of bytes and bits of output that have been generated, but not yet provided in the available output.
///
/// The bytes not provided would be due to the available output space having being consumed.
/// The number of bits of output not provided are between `0` and `7`, where they await more bits to join them in order to fill out a full byte.
/// If pending or bits are `NULL`, then those values are not set.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the source stream state was inconsistent
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, readable stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * Either
///     - `pending` is `NULL`
///     - `pending` satisfies the requirements of [`core::ptr::write::<c_uint>`]
/// * Either
///     - `bits` is `NULL`
///     - `bits` satisfies the requirements of [`core::ptr::write::<c_int>`]
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflatePending)))]
pub unsafe extern "C" fn deflatePending(
    strm: z_streamp,
    pending: *mut c_uint,
    bits: *mut c_int,
) -> c_int {
    // SAFETY: The caller supplies readable library-initialized stream storage; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_ref(strm.cast_const()) }) else {
        return ReturnCode::StreamError as _;
    };

    let (current_pending, current_bits) = stream.pending();

    // SAFETY: the optional output is aligned and writable when non-null.
    unsafe {
        write_optional(
            pending,
            c_uint::try_from(current_pending).unwrap_or(c_uint::MAX),
        );
    }

    // SAFETY: the optional output is aligned and writable when non-null.
    unsafe { write_optional(bits, c_int::from(current_bits)) };

    ReturnCode::Ok as _
}

/// Report the bit position of the last deflate output byte.
///
/// Writes into `bits` the most recent number of deflate bits used in the last
/// byte when flushing to a byte boundary. The result is in `1..=8`, or 0 if
/// there has not yet been a flush. This helps determine the location of the
/// last bit of a deflate stream.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the source stream state was inconsistent
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, readable stream storage
///       with the initialized library-owned fields described in the module safety contract
/// * Either
///     - `bits` is `NULL`
///     - `bits` satisfies the requirements of [`core::ptr::write::<c_int>`]
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateUsed)))]
pub unsafe extern "C" fn deflateUsed(strm: z_streamp, bits: *mut c_int) -> c_int {
    // SAFETY: The caller supplies readable library-initialized stream storage; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_ref(strm.cast_const()) }) else {
        return ReturnCode::StreamError as _;
    };

    // SAFETY: the optional output is aligned and writable when non-null.
    unsafe { write_optional(bits, c_int::from(stream.bits_used())) };

    ReturnCode::Ok as _
}

/// Sets the destination stream as a complete copy of the source stream.
///
/// This function can be useful when several compression strategies will be tried, for example when there are several ways of pre-processing the input data with a filter.
/// The streams that will be discarded should then be freed by calling [`deflateEnd`].
/// Note that [`deflateCopy`] duplicates the internal compression state which can be quite large, so this strategy is slow and can consume lots of memory.
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_MEM_ERROR`] if there was not enough memory
/// - [`Z_STREAM_ERROR`] if the source stream state was inconsistent (such as zalloc being NULL)
///
/// The `msg` field is left unchanged in both source and destination.
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `dest` is `NULL`
///     - `dest` points to writable, aligned shell storage which owns no live state.
/// * Either
///     - `source` is `NULL`
///     - `source` points to aligned, readable stream storage
///       with the initialized library-owned fields described in the module safety contract
/// Overlapping source and destination shells are rejected before either is borrowed.
/// Destination storage must otherwise be disjoint from the source state allocation
/// and its retained caller-owned buffers.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateCopy)))]
pub unsafe extern "C" fn deflateCopy(dest: z_streamp, source: z_streamp) -> c_int {
    if !abi_span::shells_disjoint(dest, source) {
        return ReturnCode::StreamError as _;
    }

    // SAFETY: dest is a suitably aligned, writable destination allocation for an uninitialized deflate stream and does not overlap source.
    let Some(dest) = (unsafe { dest.cast::<MaybeUninit<DeflateStream>>().as_mut() }) else {
        return ReturnCode::StreamError as _;
    };

    // SAFETY: source identifies live library-initialized stream storage disjoint from the destination; the converter checks the codec kind.
    let Some(source) = (unsafe { DeflateStream::from_stream_ref(source.cast_const()) }) else {
        return ReturnCode::StreamError as _;
    };

    zlib_rs::deflate::copy(dest, source) as _
}

/// Initializes the state for compression
///
///  The stream's `zalloc`, `zfree` and `opaque` fields must be initialized before by the caller.
///  If `zalloc` and `zfree` are set to `NULL`, [`deflateInit_`] updates them to use default allocation functions.
///  The `total_in`, `total_out`, `adler`, and `msg` fields are initialized.
///
/// The compression level must be [`Z_DEFAULT_COMPRESSION`], or between `0` and `9`:
///
/// - level `0` gives no compression at all (the input data is simply copied a block at a time)
/// - level `1` gives best speed
/// - level `9` gives best compression
/// - [`Z_DEFAULT_COMPRESSION`] requests a default compromise between speed and compression (currently equivalent to level `6`).
///
/// A call to [`deflateInit_`] is equivalent to [`deflateInit2_`] where:
///
/// - `method` is `8` (deflate)
/// - `windowBits` is `15`
/// - `memLevel` is `8`
/// - `strategy` is `0` (default)
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_MEM_ERROR`] if there was not enough memory
/// - [`Z_VERSION_ERROR`] if the zlib library version is incompatible with the version assumed by the caller
/// - [`Z_STREAM_ERROR`] if a parameter is invalid, such as a null pointer to the structure
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned writable storage for a stream; only the required fields below need be initialized
/// * Either
///     - `version` is NULL
///     - `version` satisfies the requirements of [`core::ffi::CStr::from_ptr`]
/// * If `strm` is not `NULL`, the following fields contain valid values
///     - `zalloc`
///     - `zfree`
///     - `opaque`
/// * The stream has no unreleased codec state. Custom allocator callbacks and
///   their context must obey the allocator contract through final release, including copies.
///
/// # Example
///
/// ```
/// use core::mem::MaybeUninit;
/// use libz_rs_sys::{z_stream, deflateInit_, deflateEnd, zlibVersion, Z_OK};
///
/// // the zalloc and zfree fields are initialized as zero/NULL.
/// // `deflateInit_` will set a default allocation  and deallocation function.
/// let mut strm = MaybeUninit::zeroed();
///
/// let err = unsafe {
///     deflateInit_(
///         strm.as_mut_ptr(),
///         6,
///         zlibVersion(),
///         core::mem::size_of::<z_stream>() as _,
///     )
/// };
/// assert_eq!(err, Z_OK);
///
/// // the stream is now fully initialized. Prefer `assume_init_mut` over
/// // `assume_init` so the stream does not get moved.
/// let strm = unsafe { strm.assume_init_mut() };
///
/// assert_eq!(unsafe { deflateEnd(strm) }, Z_OK);
/// ```
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateInit_)))]
pub unsafe extern "C" fn deflateInit_(
    strm: z_streamp,
    level: c_int,
    version: *const c_char,
    stream_size: c_int,
) -> c_int {
    let config = DeflateConfig::new(level);

    // SAFETY: The caller’s writable stream pointer, initialization arguments and version buffer satisfy the same deflateInit2 contract.
    unsafe {
        deflateInit2_(
            strm,
            level,
            config.method as c_int,
            config.window_bits,
            config.mem_level,
            config.strategy as c_int,
            version,
            stream_size,
        )
    }
}

/// Initializes the state for compression
///
///  The stream's `zalloc`, `zfree` and `opaque` fields must be initialized before by the caller.
///  If `zalloc` and `zfree` are set to `NULL`, [`deflateInit_`] updates them to use default allocation functions.
///  The `total_in`, `total_out`, `adler`, and `msg` fields are initialized.
///
/// The compression level must be [`Z_DEFAULT_COMPRESSION`], or between `0` and `9`:
///
/// - level `0` gives no compression at all (the input data is simply copied a block at a time)
/// - level `1` gives best speed
/// - level `9` gives best compression
/// - [`Z_DEFAULT_COMPRESSION`] requests a default compromise between speed and compression (currently equivalent to level `6`).
///
/// # Returns
///
/// - [`Z_OK`] if success
/// - [`Z_MEM_ERROR`] if there was not enough memory
/// - [`Z_VERSION_ERROR`] if the zlib library version is incompatible with the version assumed by the caller
/// - [`Z_STREAM_ERROR`] if a parameter is invalid, such as a null pointer to the structure
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned writable storage for a stream; only the required fields below need be initialized
/// * Either
///     - `version` is NULL
///     - `version` satisfies the requirements of [`core::ffi::CStr::from_ptr`]
/// * If `strm` is not `NULL`, the following fields contain valid values
///     - `zalloc`
///     - `zfree`
///     - `opaque`
/// * The stream has no unreleased codec state. Custom allocator callbacks and
///   their context must obey the allocator contract through final release, including copies.
///
/// # Example
///
/// ```
/// use core::mem::MaybeUninit;
/// use libz_rs_sys::{z_stream, deflateInit2_, deflateEnd, zlibVersion, Z_OK};
///
/// // the zalloc and zfree fields are initialized as zero/NULL.
/// // `deflateInit_` will set a default allocation  and deallocation function.
/// let mut strm = MaybeUninit::zeroed();
///
/// let err = unsafe {
///     deflateInit2_(
///         strm.as_mut_ptr(),
///         6,
///         8,
///         15,
///         8,
///         0,
///         zlibVersion(),
///         core::mem::size_of::<z_stream>() as _,
///     )
/// };
/// assert_eq!(err, Z_OK);
///
/// // the stream is now fully initialized. Prefer `assume_init_mut` over
/// // `assume_init` so the stream does not get moved.
/// let strm = unsafe { strm.assume_init_mut() };
///
/// assert_eq!(unsafe { deflateEnd(strm) }, Z_OK);
/// ```
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateInit2_)))]
pub unsafe extern "C" fn deflateInit2_(
    strm: z_streamp,
    level: c_int,
    method: c_int,
    windowBits: c_int,
    memLevel: c_int,
    strategy: c_int,
    version: *const c_char,
    stream_size: c_int,
) -> c_int {
    // SAFETY: the initialization contract requires non-null `version` to be a valid C string; the helper handles null and validates the ABI stream size.
    if !unsafe { is_version_compatible(version, stream_size) } {
        return ReturnCode::VersionError as _;
    }

    let Ok(method) = Method::try_from(method) else {
        return ReturnCode::StreamError as _;
    };

    let Ok(strategy) = Strategy::try_from(strategy) else {
        return ReturnCode::StreamError as _;
    };

    let config = DeflateConfig {
        level,
        method,
        window_bits: windowBits,
        mem_level: memLevel,
        strategy,
    };

    // SAFETY: the C initializer guarantees the fresh storage and callback contract.
    unsafe { initialize_abi_stream(strm, |shell| zlib_rs::deflate::init(shell, config)) }
}

/// Fine tune deflate's internal compression parameters.
///
/// This should only be used by someone who understands the algorithm used by zlib's deflate for searching
/// for the best matching string, and even then only by the most fanatic optimizer trying to squeeze out
/// the last compressed bit for their specific input data. Read the `deflate.rs` source code for the meaning
/// of the `max_lazy`, `good_length`, `nice_length`, and `max_chain` parameters.
///
/// ## Returns
///
/// - [`Z_OK`] if success
/// - [`Z_STREAM_ERROR`] if the stream state was inconsistent
///
/// # Safety
///
/// The caller must guarantee that
///
/// * Either
///     - `strm` is `NULL`
///     - `strm` points to aligned, exclusively accessible stream storage
///       with the initialized library-owned fields described in the module safety contract
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateTune)))]
pub unsafe extern "C" fn deflateTune(
    strm: z_streamp,
    good_length: c_int,
    max_lazy: c_int,
    nice_length: c_int,
    max_chain: c_int,
) -> c_int {
    // SAFETY: The caller supplies exclusive library-initialized stream storage; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_mut(strm) }) else {
        return ReturnCode::StreamError as _;
    };

    // The core clamps each tuning threshold at u16::MAX. Negative C
    // arguments previously became huge unsigned values before that clamp;
    // retaining the maximum preserves this historical C tuning behavior.
    let bound = |value: c_int| usize::try_from(value).unwrap_or(usize::MAX);
    zlib_rs::deflate::tune(
        stream,
        bound(good_length),
        bound(max_lazy),
        bound(nice_length),
        bound(max_chain),
    ) as _
}

/// Get the error message for an error. This could be the value returned by e.g. [`compress`] or
/// [`inflate`].
///
/// The return value is a pointer to a NULL-terminated sequence of bytes
///
/// ## Example
///
/// ```
/// use libz_rs_sys::*;
/// use core::ffi::{c_char, CStr};
///
/// fn cstr<'a>(ptr: *const c_char) -> &'a [u8] {
///     // SAFETY: we trust the input
///     unsafe { CStr::from_ptr(ptr) }.to_bytes()
/// }
///
/// // defined error values give a short message
/// assert_eq!(cstr(zError(Z_NEED_DICT)), b"need dictionary");
/// assert_eq!(cstr(zError(Z_NEED_DICT)), b"need dictionary");
/// assert_eq!(cstr(zError(Z_STREAM_END)), b"stream end");
/// assert_eq!(cstr(zError(Z_OK)), b"");
/// assert_eq!(cstr(zError(Z_ERRNO)), b"file error");
/// assert_eq!(cstr(zError(Z_STREAM_ERROR)), b"stream error");
/// assert_eq!(cstr(zError(Z_DATA_ERROR)), b"data error");
/// assert_eq!(cstr(zError(Z_MEM_ERROR)), b"insufficient memory");
/// assert_eq!(cstr(zError(Z_BUF_ERROR)), b"buffer error");
/// assert_eq!(cstr(zError(Z_VERSION_ERROR)), b"incompatible version");
///
/// // other inputs return an empty string
/// assert_eq!(cstr(zError(1234)), b"");
/// ```
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(zError)))]
#[must_use = "The returned string describes the specified status."]
pub const extern "C" fn zError(err: c_int) -> *const c_char {
    match ReturnCode::try_from_c_int(err) {
        Some(return_code) => return_code.error_message(),
        None => [0].as_ptr(),
    }
}

macro_rules! libz_rs_sys_version {
    () => {
        concat!("1.3.0-zlib-rs-", env!("CARGO_PKG_VERSION"), "\0")
    };
}

// the first part of this version specifies the zlib that we're compatible with (in terms of
// supported functions). In practice in most cases only the major version is checked, unless
// specific functions that were added later are used.
const LIBZ_RS_SYS_VERSION: &str = concat!(libz_rs_sys_version!(), "\0");

unsafe fn is_version_compatible(version: *const c_char, stream_size: i32) -> bool {
    // SAFETY: The version pointer is either null or points to the first byte of the valid C version string supplied by the caller.
    let Some(expected_major_version) = (unsafe { version.as_ref() }) else {
        return false;
    };

    if (*expected_major_version).to_ne_bytes()[0] != LIBZ_RS_SYS_VERSION.as_bytes()[0] {
        return false;
    }

    // The C ABI takes a signed int, not native usize, for this size.
    i32::try_from(core::mem::size_of::<z_stream>()) == Ok(stream_size)
}

/// The version of the zlib library.
///
/// Its value is a pointer to a NULL-terminated sequence of bytes.
///
/// The version string for this release is `
#[doc = libz_rs_sys_version!()]
/// `:
///
/// - The first component is the version of stock zlib that this release is compatible with
/// - The final component is the zlib-rs version used to build this release.
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(zlibVersion)))]
#[must_use = "The returned string identifies the library version."]
pub const extern "C" fn zlibVersion() -> *const c_char {
    LIBZ_RS_SYS_VERSION.as_ptr().cast::<c_char>()
}

/// Return flags indicating compile-time options.
///
/// Type sizes, two bits each, `0b00` = 16 bits, `0b01` = 32, `0b10` = 64, `0b11` = other:
///
/// | bits | description |
/// | -- | -- |
/// | `0..=1` | size of [`uInt`] |
/// | `2..=3` | size of [`uLong`] |
/// | `4..=5` | size of [`voidpf`] (pointer) |
/// | `6..=7` | size of [`z_off_t`] |
///
/// Compiler, assembler, and debug options:
///
/// | bits | flag | description |
/// | -- | -- | -- |
/// | `8`     | `ZLIB_DEBUG` | debug prints are enabled |
/// | `9`     | `ASMV` or `ASMINF` | use ASM code |
/// | `10`    | `ZLIB_WINAPI` | exported functions use the WINAPI calling convention |
/// | `11`    | | reserved |
///
/// One-time table building (smaller code, but not thread-safe if true):
///
/// | bits | flag | description |
/// | -- | -- | -- |
/// | `12` | `BUILDFIXED` | build static block decoding tables when needed |
/// | `13` | `DYNAMIC_CRC_TABLE` | build CRC calculation tables when needed |
/// | `14`    | | reserved |
/// | `15`    | | reserved |
///
/// Library content (indicates missing functionality):
///
/// | bits | flag | description |
/// | -- | -- | -- |
/// | `16` | `NO_GZCOMPRESS` | `gz*` functions cannot compress (to avoid linking deflate code when not needed) |
/// | `17` | `NO_GZIP` | deflate can't write gzip streams, and inflate can't detect and decode gzip streams (to avoid linking crc code) |
/// | `18`    | | reserved |
/// | `19`    | | reserved |
///
/// Operation variations (changes in library functionality):
///
/// | bits | flag | description |
/// | -- | -- | -- |
/// | `20` | `PKZIP_BUG_WORKAROUND` | slightly more permissive inflate |
/// | `21` | `FASTEST` | deflate algorithm with only one, lowest compression level |
/// | `22`    | | reserved |
/// | `23`    | | reserved |
///
/// The sprintf variant used by `gzprintf` (zero is best):
///
/// | bits | value | description |
/// | -- | -- | -- |
/// | `24` | 0 = vs*, 1 = s* | 1 means limited to 20 arguments after the format |
/// | `25` | 0 = *nprintf, 1 = *printf | 1 means `gzprintf` not secure! |
/// | `26` | 0 = returns value, 1 = void | 1 means inferred string length returned |
///
/// Remainder:
///
/// The remaining bits `27..=31` are 0 (reserved).
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(zlibCompileFlags)))]
#[must_use = "The returned flags describe the library build."]
pub const extern "C" fn zlibCompileFlags() -> c_ulong {
    const fn encode_size<T>() -> c_ulong {
        match core::mem::size_of::<T>() {
            2 => 0b00,
            4 => 0b01,
            8 => 0b10,
            _ => 0b11,
        }
    }

    let mut flags = 0;

    flags |= encode_size::<uInt>();
    flags |= encode_size::<uLong>() << 2;
    flags |= encode_size::<voidpf>() << 4;
    flags |= encode_size::<z_off_t>() << 6;

    macro_rules! set_bit {
        ($i:expr, $v:expr) => {
            flags |= (($v as uLong) << $i);
        };
    }

    // Compiler, assembler, debug:
    set_bit!(8, false); // ZLIB_DEBUG
    set_bit!(9, false); // ASMV || ASMINF
    set_bit!(10, false); // ZLIB_WINAPI

    // One-time table building:
    set_bit!(12, false); // BUILDFIXED
    set_bit!(13, false); // DYNAMIC_CRC_TABLE

    // Library content (indicates missing functionality):
    set_bit!(16, false); // NO_GZCOMPRESS
    set_bit!(17, false); // NO_GZIP

    // Operation variations (changes in library functionality):
    set_bit!(20, false); // PKZIP_BUG_WORKAROUND
    set_bit!(21, false); // FASTEST

    // The sprintf variant used by gzprintf (we assume a modern libc):
    set_bit!(24, false);
    set_bit!(25, false);
    set_bit!(26, false);

    flags
}

/// Returns the sliding dictionary being maintained by inflate.  
///
/// `dictLength` is set to the number of bytes in the dictionary, and that many bytes are copied
/// to `dictionary`. `dictionary` must have enough space, where `32768` bytes is
/// always enough.  If [`inflateGetDictionary`] is called with `dictionary` equal to
/// `NULL`, then only the dictionary length is returned, and nothing is copied.
/// Similarly, if `dictLength` is `NULL`, then it is not set.
///
/// # Returns
///
/// * [`Z_OK`] if success
/// * [`Z_STREAM_ERROR`] if the stream state is inconsistent
///
/// # Safety
///
/// - `dictionary` must `NULL` or writable for the dictionary length (`32768` is always enough)
/// - `dictLength` must `NULL` or satisfy the requirements of [`pointer::as_mut`]
///
/// [`pointer::as_mut`]: https://doc.rust-lang.org/core/primitive.pointer.html#method.as_mut
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(inflateGetDictionary)))]
pub unsafe extern "C" fn inflateGetDictionary(
    strm: *const z_stream,
    dictionary: *mut c_uchar,
    dictLength: *mut c_uint,
) -> c_int {
    // SAFETY: the `inflateGetDictionary` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { InflateStream::from_stream_ref(strm) }) else {
        return ReturnCode::StreamError as c_int;
    };

    let (first, second) = zlib_rs::inflate::dictionary(stream);
    let dictionary_len = first.len() + second.len();

    if !dictionary.is_null() {
        // SAFETY: The source stream and its output storage satisfy the caller’s initialized-buffer contracts for this stream operation.
        unsafe {
            core::ptr::copy_nonoverlapping(first.as_ptr(), dictionary, first.len());
            core::ptr::copy_nonoverlapping(
                second.as_ptr(),
                dictionary.add(first.len()),
                second.len(),
            );
        }
    }

    // SAFETY: the optional output is aligned and writable when non-null.
    unsafe {
        write_optional(
            dictLength,
            c_uint::try_from(dictionary_len).unwrap_or(c_uint::MAX),
        );
    }

    ReturnCode::Ok as _
}

/// Returns the sliding dictionary being maintained by deflate.  
///
/// `dictLength` is set to the number of bytes in the dictionary, and that many bytes are copied
/// to `dictionary`. `dictionary` must have enough space, where `32768` bytes is
/// always enough.  If [`deflateGetDictionary`] is called with `dictionary` equal to
/// `NULL`, then only the dictionary length is returned, and nothing is copied.
/// Similarly, if `dictLength` is `NULL`, then it is not set.
///
/// [`deflateGetDictionary`] may return a length less than the window size, even
/// when more than the window size in input has been provided. It may return up
/// to 258 bytes less in that case, due to how zlib's implementation of deflate
/// manages the sliding window and lookahead for matches, where matches can be
/// up to 258 bytes long. If the application needs the last window-size bytes of
/// input, then that would need to be saved by the application outside of zlib.
///
/// # Returns
///
/// * [`Z_OK`] if success
/// * [`Z_STREAM_ERROR`] if the stream state is inconsistent
///
/// # Safety
///
/// - `dictionary` must `NULL` or writable for the dictionary length (`32768` is always enough)
/// - `dictLength` must `NULL` or satisfy the requirements of [`pointer::as_mut`]
///
/// [`pointer::as_mut`]: https://doc.rust-lang.org/core/primitive.pointer.html#method.as_mut
// SAFETY: this export has the zlib C ABI; prefix! selects its reserved symbol name.
#[cfg_attr(feature = "export-symbols", unsafe(export_name = prefix!(deflateGetDictionary)))]
pub unsafe extern "C" fn deflateGetDictionary(
    strm: *const z_stream,
    dictionary: *mut c_uchar,
    dictLength: *mut c_uint,
) -> c_int {
    // SAFETY: the `deflateGetDictionary` FFI contract requires any non-null stream pointer to reference a live stream storage with initialized library-owned fields; the converter checks null and codec kind.
    let Some(stream) = (unsafe { DeflateStream::from_stream_ref(strm) }) else {
        return ReturnCode::StreamError as c_int;
    };

    let history = zlib_rs::deflate::dictionary(stream);

    if !dictionary.is_null() {
        // SAFETY: The destination has at least history.len() writable bytes by the prior capacity check, and the separate history storage cannot overlap it.
        unsafe { core::ptr::copy_nonoverlapping(history.as_ptr(), dictionary, history.len()) };
    }

    // SAFETY: the optional output is aligned and writable when non-null.
    unsafe {
        write_optional(
            dictLength,
            c_uint::try_from(history.len()).unwrap_or(c_uint::MAX),
        );
    }

    ReturnCode::Ok as _
}

/// One-shot decompression with the original caller-owned length objects.
/// # Safety
/// Non-null lengths must be live, initialized, aligned writable L objects.
/// Nonempty byte spans must be live readable input or writable output. No
/// other accesses may overlap the operation. Invalid geometry is rejected
/// before references or slices are formed; pointer provenance is not checked.
unsafe fn uncompress_impl<L: Copy + TryInto<usize> + TryFrom<usize>>(
    dest: *mut u8,
    dest_len: *mut L,
    source: *const u8,
    source_len: *mut L,
) -> c_int {
    if dest_len.is_null()
        || source_len.is_null()
        || !dest_len.is_aligned()
        || !source_len.is_aligned()
    {
        return Z_STREAM_ERROR;
    }
    // SAFETY: both length objects are initialized and readable. Raw reads
    // do not create overlapping mutable references, even if they coincide.
    let (Ok(capacity), Ok(length)) = (
        unsafe { dest_len.read() }.try_into(),
        unsafe { source_len.read() }.try_into(),
    ) else {
        return Z_STREAM_ERROR;
    };
    if !abi_span::buffers_disjoint(dest, capacity, source, length, dest_len, Some(source_len)) {
        return Z_STREAM_ERROR;
    }
    let output = if capacity == 0 {
        &mut [][..]
    } else {
        // SAFETY: validated geometry plus caller-provided live allocation.
        unsafe { core::slice::from_raw_parts_mut(dest.cast::<MaybeUninit<u8>>(), capacity) }
    };
    let input = if length == 0 {
        &[][..]
    } else {
        // SAFETY: validated geometry plus caller-provided live allocation.
        unsafe { core::slice::from_raw_parts(source, length) }
    };
    let (consumed, output, error) =
        zlib_rs::inflate::uncompress2(output, input, InflateConfig::default());
    let (Ok(consumed), Ok(produced)) = (L::try_from(consumed), L::try_from(output.len())) else {
        return Z_STREAM_ERROR;
    };
    // SAFETY: both checked writable length objects are mutually disjoint and
    // disjoint from the buffers. The temporary slices are no longer used.
    unsafe {
        source_len.write(consumed);
        dest_len.write(produced);
    }
    error as c_int
}

/// One-shot compression with the original caller-owned length object.
/// # Safety
/// Same length and live buffer requirements as uncompress_impl; the source
/// length is passed by value. Geometry is checked before creating slices.
unsafe fn compress_impl<L: Copy + TryInto<usize> + TryFrom<usize>>(
    dest: *mut u8,
    dest_len: *mut L,
    source: *const u8,
    source_len: L,
    level: c_int,
) -> c_int {
    if dest_len.is_null() || !dest_len.is_aligned() || dest.is_null() {
        return Z_STREAM_ERROR;
    }
    // SAFETY: caller provides an initialized readable length object.
    let (Ok(capacity), Ok(length)) = (unsafe { dest_len.read() }.try_into(), source_len.try_into())
    else {
        return Z_STREAM_ERROR;
    };
    if !abi_span::buffers_disjoint(dest, capacity, source, length, dest_len, None) {
        return Z_STREAM_ERROR;
    }
    // SAFETY: validated non-null geometry and the caller's live output span.
    let output =
        unsafe { core::slice::from_raw_parts_mut(dest.cast::<MaybeUninit<u8>>(), capacity) };
    let input = if length == 0 {
        &[][..]
    } else {
        // SAFETY: validated geometry and the caller's live input span.
        unsafe { core::slice::from_raw_parts(source, length) }
    };
    let (output, error) = zlib_rs::deflate::compress_with_flush(
        output,
        input,
        DeflateConfig::new(level),
        DeflateFlush::Finish,
        DEFAULT_ALLOCATOR,
    );
    let Ok(produced) = L::try_from(output.len()) else {
        return Z_STREAM_ERROR;
    };
    // SAFETY: the length object is writable and disjoint from both buffers.
    unsafe { dest_len.write(produced) };
    error as c_int
}

/// Write an optional C out-parameter without reading its previous value.
/// # Safety
/// A non-null pointer must be aligned and writable for one value of T.
unsafe fn write_optional<T>(pointer: *mut T, value: T) {
    if !pointer.is_null() {
        // SAFETY: the caller provides writable storage; ptr::write permits uninitialized output.
        unsafe { pointer.write(value) };
    }
}

/// # Safety
///
/// Either
///
/// - `ptr` is `NULL`
/// - `ptr` and `len` satisfy the requirements of [`core::slice::from_raw_parts`]
const unsafe fn slice_from_raw_parts<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if ptr.is_null() {
        None
    } else {
        // SAFETY: Non-null ptr spans len readable T elements under the caller contract; the slice helper has checked the null case.
        Some(unsafe { core::slice::from_raw_parts(ptr, len) })
    }
}

/// # Safety
///
/// Either
///
/// - `ptr` is `NULL`
/// - `ptr` and `len` satisfy the requirements of [`core::slice::from_raw_parts_mut`]
const unsafe fn slice_from_raw_parts_uninit_mut<'a, T>(
    ptr: *mut T,
    len: usize,
) -> Option<&'a mut [MaybeUninit<T>]> {
    if ptr.is_null() {
        None
    } else {
        // SAFETY: Non-null ptr spans len writable MaybeUninit<T> elements under the caller contract; the helper has checked null.
        Some(unsafe { core::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<T>>(), len) })
    }
}

#[cfg(test)]
mod allocator_policy_tests;

#[cfg(all(test, any(feature = "rust-allocator", feature = "c-allocator")))]
mod gzip_header_abi_tests;

#[cfg(test)]
mod checksum_abi_tests {
    use super::*;

    #[test]
    fn c_ulong_wrapping_conversion_preserves_low_address_width() {
        const ZERO_BOUND: c_ulong = compressBound(0);
        assert_eq!(ZERO_BOUND, compressBound_z(0) as c_ulong);

        // Use a wider independent arithmetic oracle. The previous
        // try_from(...).unwrap_or(MAX) expectation was incorrect if a C
        // unsigned long were ever wider than native usize: wrapping keeps
        // the low bits, not a saturating maximum.
        let native_mask = u128::try_from(usize::MAX).unwrap_or(u128::MAX);
        for raw in [
            0,
            c_ulong::from(1u8),
            c_ulong::from(u16::MAX),
            c_ulong::from(u32::MAX),
            c_ulong::MAX - 1,
            c_ulong::MAX,
        ] {
            assert_eq!(
                u128::try_from(c_ulong_to_usize_wrapping(raw)).unwrap_or(u128::MAX),
                u128::from(raw) & native_mask,
            );
        }
    }

    #[test]
    fn crc_offset_length_preserves_signed_32_and_64_bit_representations() {
        assert_eq!(crc_combine_length(0_i32), 0);
        assert_eq!(crc_combine_length(-1_i32), u64::MAX);
        assert_eq!(crc_combine_length(i32::MIN), 0xffff_ffff_8000_0000);
        assert_eq!(crc_combine_length(i32::MAX), 0x7fff_ffff);
        assert_eq!(crc_combine_length(-1_i64), u64::MAX);
        assert_eq!(crc_combine_length(i64::MIN), 0x8000_0000_0000_0000);
        assert_eq!(crc_combine_length(i64::MAX), 0x7fff_ffff_ffff_ffff);
    }

    #[test]
    fn checksum_arguments_preserve_low_32_bits_across_c_ulong_widths() {
        let canonical = c_ulong::from(0x1234_5678_u32);
        assert_eq!(checksum_word(canonical), 0x1234_5678);
        assert_eq!(checksum_word(c_ulong::MAX), u32::MAX);

        // LLP64 and 32-bit C ABIs cannot represent high bits beyond u32.
        // On LP64 verify that the same low checksum word produces identical
        // CRC32, Adler32 and combine results even with arbitrary upper bits.
        let wide = (c_ulong::MAX ^ c_ulong::from(u32::MAX)) | canonical;
        if wide != canonical {
            assert_eq!(checksum_word(wide), checksum_word(canonical));
            assert_eq!(
                crc32_combine(wide, canonical, 16),
                crc32_combine(canonical, canonical, 16)
            );
            assert_eq!(
                adler32_combine(wide, canonical, 16),
                adler32_combine(canonical, canonical, 16)
            );
            let input = b"checksum-abi";
            // SAFETY: both calls read the initialized, live input slice of its exact length.
            unsafe {
                assert_eq!(
                    crc32_z(wide, input.as_ptr(), input.len()),
                    crc32_z(canonical, input.as_ptr(), input.len())
                );
                assert_eq!(
                    adler32_z(wide, input.as_ptr(), input.len()),
                    adler32_z(canonical, input.as_ptr(), input.len())
                );
            }
        }
    }
}
