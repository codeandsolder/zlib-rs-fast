#[cfg(feature = "__internal-api")]
use core::ffi::c_long;
#[cfg(any(test, feature = "__internal-api"))]
use core::ffi::c_void;
use core::ffi::{c_char, c_int};
use core::mem::MaybeUninit;
use core::ops::ControlFlow;
use core::ptr::NonNull;

#[cfg(any(test, feature = "__internal-api"))]
mod back_io;
mod bitreader;
#[cfg(feature = "cuda")]
pub mod gpu_index;
#[cfg(any(test, feature = "__internal-api"))]
mod infback;
mod inffixed_tbl;
mod inftrees;
mod window;
mod writer;

use crate::abi_cursor::advance_abi_bytes;
use crate::allocate::{ALLOCATION_BLOCK_BYTES, AlignedAllocationBlock, Allocator};
use crate::c_api::internal_state;
#[cfg(any(test, feature = "__internal-api"))]
use crate::c_api::{in_func, out_func};
use crate::output_buffer::WritableBytes;
#[cfg(any(test, feature = "__internal-api"))]
use crate::output_buffer::assume_init_prefix;
use crate::state_ptr::StatePtr;
use crate::{
    Code, DEF_WBITS, InflateFlush, MAX_WBITS, ReturnCode,
    adler32::adler32,
    c_api::{CodecKind, Z_DEFLATED, gz_header, z_checksum, z_size, z_stream},
    inflate::writer::Writer,
};

use crate::crc32::{Crc32Fold, crc32};

#[cfg(any(test, feature = "__internal-api"))]
use self::window::BackWindow;
pub use self::window::Window;
use self::{
    bitreader::{BitBuffer, BitReader},
    inftrees::{CodeType, InflateTable, inflate_table},
};
#[cfg(any(test, feature = "__internal-api"))]
use crate::MIN_WBITS;

const INFLATE_STRICT: bool = false;

// RFC 1951 §3.2.7: the transmitted code-length alphabet uses this permutation.
// Both ordinary and callback inflate must use the same layout.
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Run-length instructions in the dynamic code-length alphabet (RFC 1951).
/// Extra bits are still read by the owning input cursor, so an incomplete
/// input chunk never partly mutates the decoder's code-length sequence.
#[derive(Clone, Copy)]
struct CodeLengthRepeat {
    extra_bits: u8,
    base_count: usize,
    previous: bool,
}

impl CodeLengthRepeat {
    const fn from_symbol(symbol: u16) -> Option<Self> {
        match symbol {
            16 => Some(Self {
                extra_bits: 2,
                base_count: 3,
                previous: true,
            }),
            17 => Some(Self {
                extra_bits: 3,
                base_count: 3,
                previous: false,
            }),
            18 => Some(Self {
                extra_bits: 7,
                base_count: 11,
                previous: false,
            }),
            _ => None,
        }
    }
}

/// Initialize callback-driven inflate directly from caller-owned scratch storage.
///
/// This is the raw boundary used by `libz-rs-sys::inflateBackInit_`: the caller window is allowed
/// to begin uninitialized and therefore must not first be represented as an ordinary [`Window`].
///
/// # Safety
///
/// When non-null, `window` must be writable for `1 << config.window_bits` bytes and remain uniquely
/// owned until `inflateBackEnd` finishes with the stream. Invalid window-bit values are rejected
/// before the required span length is calculated. The stream must also satisfy the
/// allocator and fresh-state contract of [init].
#[cfg(any(feature = "__internal-api", test))]
#[doc(hidden)]
pub unsafe fn back_init_raw(
    stream: &mut z_stream,
    config: InflateConfig,
    window: *mut u8,
) -> ReturnCode {
    if !(MIN_WBITS..=MAX_WBITS).contains(&config.window_bits) || window.is_null() {
        return ReturnCode::StreamError;
    }
    let len = 1usize << config.window_bits;
    // SAFETY: upheld by this function's caller contract after validating the requested length.
    let window = unsafe { BackWindow::from_raw_parts(window, len) };
    // SAFETY: the raw initialization caller guarantees the allocator contract.
    let alloc = unsafe { stream.resolve_allocator() };
    infback::back_init_window(stream, config, window, alloc)
}

/// Run callback-driven raw DEFLATE decompression.
///
/// # Safety
/// `strm.next_in` must be initialized. If non-null, `strm.avail_in` must also
/// be initialized and the pointer must be readable for that many bytes.
/// `in_` must provide readable, unchanged spans until its next invocation or this function returns.
/// `out` must not mutate or invalidate the caller-provided output window while this function runs.
/// Both descriptors must remain valid for their callback's use for the duration of the call.
#[cfg(any(test, feature = "__internal-api"))]
pub unsafe fn back(
    strm: &mut InflateStream,
    in_: in_func,
    in_desc: *mut c_void,
    out: out_func,
    out_desc: *mut c_void,
) -> ReturnCode {
    if strm.state.kind != CodecKind::Back {
        return ReturnCode::StreamError;
    }

    // SAFETY: `back` inherits zlib's input-span and callback contracts from its caller for this
    // invocation. Once bound, `decode_back` uses only safe cursor operations.
    let input = unsafe {
        let next = strm.next_in.assume_init();
        // inflateBack permits an uninitialized avail_in when next_in is null.
        let available = if next.is_null() {
            0
        } else {
            strm.avail_in.assume_init()
        };
        back_io::BackInput::new(next.cast_const(), available, in_, in_desc)
    };
    // SAFETY: same contract for the output callback and caller-owned window.
    let output = unsafe { back_io::BackOutput::new(out, out_desc) };

    infback::decode_back(strm, input, output)
}

// ABI layout is checked below. Caller-owned cursor fields may be uninitialized
// until the operation that actually consumes them; copying their storage does
// not read their values. All library-owned fields are initialized by init.
#[repr(C)]
pub struct InflateStream<'a> {
    pub(crate) next_in: MaybeUninit<*mut crate::c_api::Bytef>,
    pub(crate) avail_in: MaybeUninit<crate::c_api::uInt>,
    pub(crate) total_in: crate::c_api::z_size,
    pub(crate) next_out: MaybeUninit<*mut crate::c_api::Bytef>,
    pub(crate) avail_out: MaybeUninit<crate::c_api::uInt>,
    pub(crate) total_out: crate::c_api::z_size,
    pub(crate) msg: *mut c_char,
    pub(crate) state: StatePtr<State<'a>>,
    pub(crate) alloc: Allocator<'a>,
    pub(crate) data_type: c_int,
    pub(crate) adler: crate::c_api::z_checksum,
    pub(crate) reserved: crate::c_api::uLong,
}

crate::abi_cursor::assert_stream_layout!(InflateStream<'static>);

// This C ABI view contains caller-owned pointers and mutable inflate state.
// It deliberately does not claim Send or Sync; independent owned streams can
// be scheduled concurrently without sharing this borrowed raw-pointer view.

#[cfg(feature = "__internal-test")]
#[doc(hidden)]
pub const INFLATE_STATE_SIZE: usize = core::mem::size_of::<crate::inflate::State>();

#[cfg(feature = "__internal-test")]
#[doc(hidden)]
/// # Safety
///
/// The stream must be initialized for inflate, and its state pointer must
/// refer to a live, exclusively borrowed inflate State allocation.
pub unsafe fn set_mode_dict(strm: &mut z_stream) {
    // SAFETY: the caller guarantees an initialized inflate state, exclusively
    // borrowed through this z_stream for the duration of the assignment.
    unsafe { (*strm.state.cast::<State>()).mode = Mode::Dict };
}

#[cfg(feature = "__internal-test")]
#[doc(hidden)]
/// # Safety
///
/// The pointer must be non-null, aligned, and valid for exclusive access
/// to a live initialized inflate stream and its state allocation.
pub unsafe fn set_mode_sync(strm: *mut z_stream) {
    // SAFETY: the caller guarantees a non-null, exclusive z_stream and its
    // initialized inflate state, both live for the duration of this call.
    unsafe { (*(*strm).state.cast::<State>()).mode = Mode::Sync };
}

impl<'a> InflateStream<'a> {
    #[inline]
    unsafe fn from_stream_mut_kind(strm: *mut z_stream, kind: CodecKind) -> Option<&'a mut Self> {
        // SAFETY: inspect only initialized shell fields and the common kind
        // byte before creating any typed reference to the exclusive stream.
        unsafe { crate::c_api::checked_state(strm.cast_const(), kind)? };
        // SAFETY: InflateStream has an equivalent layout as z_stream and the caller supplied a
        // mutable raw pointer satisfying `pointer::as_mut`.
        unsafe { strm.cast::<InflateStream>().as_mut() }
    }

    /// Convert a regular `inflateInit*` stream. `BackInit` streams are deliberately rejected.
    #[inline]
    /// # Safety
    ///
    /// A non-null pointer must reference live stream storage with initialized
    /// library-owned fields and a null or live library-owned state pointer of
    /// any codec kind. Preserve these lifetimes without concurrent mutation.
    /// Caller cursor fields need not be initialized.
    #[must_use = "The returned option indicates whether the stream has the requested state."]
    #[cfg(feature = "__internal-api")]
    pub unsafe fn from_stream_ref(strm: *const z_stream) -> Option<&'a Self> {
        // SAFETY: the caller guarantees live initialized library-owned fields.
        unsafe { crate::c_api::checked_state(strm, CodecKind::Inflate)? };
        // SAFETY: the checked codec kind and equivalent ABI layout permit
        // the typed shared view; caller cursors can remain uninitialized.
        unsafe { strm.cast::<InflateStream>().as_ref() }
    }

    /// Convert a regular `inflateInit*` stream. `BackInit` streams are deliberately rejected.
    #[inline]
    /// # Safety
    ///
    /// A non-null pointer must reference live stream storage with initialized
    /// library-owned fields and a null or live library-owned state pointer of
    /// any codec kind. Preserve these lifetimes and exclusive access for the
    /// returned borrow; caller cursor fields need not be initialized.
    pub unsafe fn from_stream_mut(strm: *mut z_stream) -> Option<&'a mut Self> {
        // SAFETY: the caller supplies an exclusive live stream for this
        // borrow, and the kind-specific constructor rejects BackInit state.
        unsafe { Self::from_stream_mut_kind(strm, CodecKind::Inflate) }
    }

    /// Convert an `inflateBackInit*` stream. Regular inflate streams are rejected.
    #[inline]
    /// # Safety
    ///
    /// A non-null pointer must reference live stream storage with initialized
    /// library-owned fields and a null or live library-owned state pointer of
    /// any codec kind. For callback inflate, the window must remain live and
    /// exclusive. Preserve the stream and state lifetimes and exclusive access
    /// for the returned borrow; caller cursor fields need not be initialized.
    #[cfg(any(test, feature = "__internal-api"))]
    pub unsafe fn from_back_stream_mut(strm: *mut z_stream) -> Option<&'a mut Self> {
        // SAFETY: the caller owns the live BackInit state and window for the
        // returned borrow; the constructor checks the matching state kind.
        unsafe { Self::from_stream_mut_kind(strm, CodecKind::Back) }
    }

    /// Allocate and initialize a regular inflate stream.
    ///
    /// # Errors
    ///
    /// Reports invalid configuration/allocator contracts or failed allocation.
    pub fn new(config: InflateConfig) -> Result<Self, ReturnCode> {
        // SAFETY: the default ABI shell is fresh and uses only built-in callbacks.
        unsafe { Self::new_with_abi_stream(crate::c_api::z_stream::default(), config) }
    }

    /// Initialize an owned stream from caller-selected allocator callbacks.
    /// The public constructor uses the default callbacks; keeping this small
    /// internal boundary also lets tests verify releases with a counted C allocator.
    ///
    /// # Safety
    /// The caller must uphold the allocator and fresh-state contract of [init].
    unsafe fn new_with_abi_stream(
        mut inner: crate::c_api::z_stream,
        config: InflateConfig,
    ) -> Result<Self, ReturnCode> {
        // SAFETY: the caller guarantees the raw initialization contract.
        match unsafe { crate::inflate::init(&mut inner, config) } {
            ReturnCode::Ok => {}
            error => return Err(error),
        }

        // A successful init has selected both allocator callbacks and
        // installed a live, regular inflate state.
        // SAFETY: successful initialization selected the caller-guaranteed callbacks.
        let Some(alloc) = (unsafe { inner.resolve_allocator() }) else {
            return Err(ReturnCode::StreamError);
        };
        let Some(state) = core::ptr::NonNull::new(inner.state.cast::<State<'a>>()) else {
            return Err(ReturnCode::StreamError);
        };

        Ok(Self {
            next_in: MaybeUninit::new(inner.next_in.cast_mut()),
            avail_in: MaybeUninit::new(inner.avail_in),
            total_in: inner.total_in,
            next_out: MaybeUninit::new(inner.next_out),
            avail_out: MaybeUninit::new(inner.avail_out),
            total_out: inner.total_out,
            msg: inner.msg,
            // SAFETY: successful init created a live regular-inflate State.
            state: unsafe { StatePtr::new(state) },
            alloc,
            data_type: inner.data_type,
            adler: inner.adler,
            reserved: inner.reserved,
        })
    }
}

impl Drop for InflateStream<'_> {
    fn drop(&mut self) {
        let allocation_start = self.state.allocation_start;
        let total_allocation_size = self.state.total_allocation_size;
        // The window handles are non-owning. Regular history belongs to this
        // allocation; callback history belongs to the caller, not the allocator.
        // SAFETY: this live owner has the original address and exact size of
        // the exclusively owned state allocation.
        unsafe {
            self.alloc.deallocate(
                allocation_start,
                total_allocation_size / InflateAllocOffsets::ALIGN_SIZE,
            );
        }
    }
}

const MAX_BITS: u8 = 15; // maximum number of bits in a code
const MAX_LENGTH_EXTRA_BITS: u8 = 5;
const MAX_DIST_EXTRA_BITS: u8 = 13; // maximum number of extra distance bits

/// Decompresses `input` into the provided `output` buffer.
///
/// Whole-buffer decoding uses call-local state on the stack and the already
/// produced output as its history. It requires neither a heap allocation nor
/// a separate sliding window, including when allocator features are disabled.
///
/// Returns a subslice of `output` containing the decompressed bytes and a
/// [`ReturnCode`] indicating the result of the operation. Returns [`ReturnCode::BufError`] if
/// there is insufficient output space.
///
/// # Example
///
/// ```
/// # use zlib_rs::*;
/// # fn foo(compressed: &[u8]) {
/// let mut buffer = [0u8; 1024];
/// let (decompressed, rc) = decompress_slice(&mut buffer, compressed, InflateConfig::default());
/// assert_eq!(rc, ReturnCode::Ok);
/// # }
/// ```
pub fn decompress_slice<'a>(
    output: &'a mut [u8],
    input: &[u8],
    config: InflateConfig,
) -> (&'a mut [u8], ReturnCode) {
    let (_consumed, produced, ret) = uncompress2_into(output, input, config);
    (&mut output[..produced], ret)
}

/// Inflates into caller-owned, potentially uninitialized storage without
/// allocating decoder state. Returns only the initialized output prefix.
#[cfg(any(test, feature = "__internal-api"))]
pub fn uncompress<'a>(
    output: &'a mut [MaybeUninit<u8>],
    input: &[u8],
    config: InflateConfig,
) -> (&'a mut [u8], ReturnCode) {
    let (_consumed, produced, ret) = uncompress2_into(output, input, config);
    // SAFETY: `uncompress2_into` reports only bytes initialized by the inflate output cursor.
    let output = unsafe { assume_init_prefix(output, produced) };
    (output, ret)
}

/// Decompress into caller-owned storage, returning the number of *input bytes consumed*.
///
/// Any bytes after the end of the compressed stream are excluded from the count.
/// Like [`decompress_slice`], this uses stack-local decoder state and the caller's
/// output as history.
#[cfg(any(test, feature = "__internal-api"))]
pub fn uncompress2<'a>(
    output: &'a mut [MaybeUninit<u8>],
    input: &[u8],
    config: InflateConfig,
) -> (usize, &'a mut [u8], ReturnCode) {
    let (consumed, produced, ret) = uncompress2_into(output, input, config);
    // SAFETY: `uncompress2_into` reports only bytes initialized by the inflate output cursor.
    let output = unsafe { assume_init_prefix(output, produced) };
    (consumed, output, ret)
}

pub fn uncompress2_into<O: WritableBytes + ?Sized>(
    output: &mut O,
    input: &[u8],
    config: InflateConfig,
) -> (usize, usize, ReturnCode) {
    let Some(window) = parse_inflate_window_bits(config.window_bits) else {
        return (0, 0, ReturnCode::StreamError);
    };
    let mut state = State::new(CodecKind::Inflate);
    state.wrap = window.wrap;
    state.wbits = window.wbits;
    state.reset_decode();
    decode_whole(&mut state, output, input)
}

/// Stack-local whole-buffer decoder. The state owns no caller buffers or
/// history storage; repeated independent jobs reuse only table/scratch storage.
#[cfg(feature = "std")]
pub struct WholeDecoder {
    window: InflateWindowSelection,
    state: State<'static>,
}

#[cfg(feature = "std")]
impl WholeDecoder {
    pub(crate) fn new(config: InflateConfig) -> Option<Self> {
        Some(Self {
            window: parse_inflate_window_bits(config.window_bits)?,
            state: State::new(CodecKind::Inflate),
        })
    }

    pub(crate) fn decode<O: WritableBytes + ?Sized>(
        &mut self,
        output: &mut O,
        input: &[u8],
    ) -> (usize, usize, ReturnCode) {
        self.state.wrap = self.window.wrap;
        self.state.wbits = self.window.wbits;
        self.state.reset_decode();
        self.state.error_message = None;
        // The preceding stream may have ended in any decoder mode. Reset
        // the scalar cursor state; each new block initializes its own
        // reachable table entries and symbol scratch before reading them.
        self.state.length = 0;
        self.state.offset = 0;
        self.state.extra = 0;
        self.state.was = 0;
        self.state.ncode = 0;
        self.state.nlen = 0;
        self.state.ndist = 0;
        self.state.have = 0;
        decode_whole(&mut self.state, output, input)
    }
}

#[inline]
fn decode_whole<O: WritableBytes + ?Sized>(
    state: &mut State<'_>,
    output: &mut O,
    input: &[u8],
) -> (usize, usize, ReturnCode) {
    let output_len = output.len();
    // An empty destination still needs one byte to distinguish exhaustion
    // from an empty DEFLATE stream, as in the streaming ABI.
    let mut scratch = [0u8];
    let (dest, capacity) = if output_len == 0 {
        (scratch.as_mut_ptr(), scratch.len())
    } else {
        (output.byte_ptr(), output_len)
    };
    // A whole-buffer decoder never returns a resumable state to its caller.
    // All previous output remains in this same writer, so no history copy,
    // ABI cursor, or separately allocated ring is needed.
    let mut reader = BitReader::from_buffer(state.bit_buffer, input);
    // SAFETY: dest/capacity describes the exclusively borrowed caller
    // destination or the live one-byte stack scratch.
    let mut writer = unsafe { InflateOutput::new_uninit(dest, capacity) };
    writer.discards_tail = output_len != 0 && output.discards_tail();
    let status = state.dispatch(&mut reader, &mut writer, InflateFlush::NoFlush);
    let consumed = input.len() - reader.bytes_remaining();
    let written = writer.len();
    let produced = written.min(output_len);
    let ret = match status {
        ReturnCode::StreamEnd => ReturnCode::Ok,
        ReturnCode::NeedDict => ReturnCode::DataError,
        ReturnCode::Ok | ReturnCode::BufError => {
            if writer.remaining() != 0 || (output_len == 0 && written != 0) {
                ReturnCode::DataError
            } else {
                ReturnCode::BufError
            }
        }
        other => other,
    };
    (consumed, produced, ret)
}

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
pub enum Mode {
    Head,
    Flags,
    Time,
    Os,
    ExLen,
    Extra,
    Name,
    Comment,
    HCrc,
    #[cfg(any(test, feature = "__internal-api"))]
    Sync,
    Length,
    Type,
    TypeDo,
    Stored,
    CopyBlock,
    Check,
    Len_,
    Len,
    Lit,
    LenExt,
    Dist,
    DistExt,
    Match,
    Table,
    LenLens,
    CodeLens,
    DictId,
    Dict,
    Done,
    Bad,
}

#[derive(Default, Clone, Copy)]
enum Codes {
    #[default]
    Fixed,
    Len,
    Dist,
}

#[derive(Default, Clone, Copy)]
struct Table {
    codes: Codes,
    bits: usize,
}

#[derive(Clone, Copy)]
struct Flags(u8);

impl Default for Flags {
    fn default() -> Self {
        Self::SANE
    }
}

impl Flags {
    /// set if currently processing the last block
    const IS_LAST_BLOCK: Self = Self(0b0000_0001);

    /// set if a custom dictionary was provided
    const HAVE_DICT: Self = Self(0b0000_0010);

    /// if false, allow invalid distance too far
    const SANE: Self = Self(0b0000_0100);

    pub(crate) const fn contains(self, other: Self) -> bool {
        debug_assert!(other.0.is_power_of_two());

        self.0 & other.0 != 0
    }

    #[inline]
    pub(crate) const fn update(&mut self, other: Self, value: bool) {
        if value {
            *self = Self(self.0 | other.0);
        } else {
            *self = Self(self.0 & !other.0);
        }
    }
}

#[derive(Clone, Copy)]
enum GzipStringField {
    Name,
    Comment,
}

/// Caller-owned gzip-header storage. Copies share the registration; only
/// initialized input fields are read, and output-only fields are raw-written.
#[repr(transparent)]
#[derive(Clone, Copy)]
struct GzipHeaderOutput(NonNull<gz_header>);

impl GzipHeaderOutput {
    /// # Safety
    /// The caller guarantees the complete `get_header` contract for this
    /// registration and any copies.
    #[cfg(any(test, feature = "__internal-api"))]
    const unsafe fn new(head: NonNull<gz_header>) -> Self {
        Self(head)
    }

    fn set_done(self, done: i32) {
        // SAFETY: done is writable output storage, even before initialization.
        unsafe { (&raw mut (*self.0.as_ptr()).done).write(done) };
    }

    fn set_text(self, text: i32) {
        // SAFETY: text is writable output storage.
        unsafe { (&raw mut (*self.0.as_ptr()).text).write(text) };
    }

    fn set_time(self, time: z_size) {
        // SAFETY: time is writable output storage.
        unsafe { (&raw mut (*self.0.as_ptr()).time).write(time) };
    }

    fn set_os(self, xflags: i32, os: i32) {
        // SAFETY: both fields are writable output storage.
        unsafe {
            let head = self.0.as_ptr();
            (&raw mut (*head).xflags).write(xflags);
            (&raw mut (*head).os).write(os);
        }
    }

    fn set_extra_len(self, len: u16) {
        // SAFETY: extra_len is writable output storage.
        unsafe { (&raw mut (*self.0.as_ptr()).extra_len).write(u32::from(len)) };
    }

    fn clear_extra(self) {
        // SAFETY: the caller permits clearing absent metadata pointers.
        unsafe { (&raw mut (*self.0.as_ptr()).extra).write(core::ptr::null_mut()) };
    }

    fn clear_name(self) {
        // SAFETY: the caller permits clearing absent metadata pointers.
        unsafe { (&raw mut (*self.0.as_ptr()).name).write(core::ptr::null_mut()) };
    }

    fn clear_comment(self) {
        // SAFETY: the caller permits clearing absent metadata pointers.
        unsafe { (&raw mut (*self.0.as_ptr()).comment).write(core::ptr::null_mut()) };
    }

    fn finish(self, hcrc: i32) {
        // SAFETY: hcrc and done are writable output storage.
        unsafe {
            let head = self.0.as_ptr();
            (&raw mut (*head).hcrc).write(hcrc);
            (&raw mut (*head).done).write(1);
        }
    }

    /// Copy into a caller-owned gzip metadata field without crossing its capacity.
    ///
    /// The nested buffer contracts are established by the unsafe `get_header`
    /// boundary, while this helper confines raw writes to one checked operation.
    /// # Safety
    /// A non-null pointer must be exclusively writable for capacity bytes,
    /// disjoint from bytes and any other live references.
    unsafe fn write_bounded(ptr: *mut u8, capacity: usize, offset: usize, bytes: &[u8]) -> usize {
        if ptr.is_null() || offset >= capacity {
            return 0;
        }
        let count = bytes.len().min(capacity - offset);
        if count != 0 {
            // SAFETY: get_header requires this nested destination to be writable for
            // capacity bytes, disjoint from the caller input. The offset and count
            // bound this copy to that allocation.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(offset), count) };
        }
        count
    }

    fn write_extra(
        self,
        declared: u16,
        remaining_before: usize,
        bytes: &[u8],
    ) -> Result<(), ReturnCode> {
        // Progress belongs to decoder state, not the caller's output-only extra_len.
        let Some(written) = usize::from(declared).checked_sub(remaining_before) else {
            return Err(ReturnCode::StreamError);
        };
        if bytes.len() > remaining_before {
            return Err(ReturnCode::StreamError);
        }
        let head = self.0.as_ptr();
        // SAFETY: extra is a required initialized input pointer.
        let ptr = unsafe { (*head).extra };
        if !ptr.is_null() {
            // SAFETY: a non-null extra requires initialized extra_max and writable storage.
            unsafe { Self::write_bounded(ptr, (*head).extra_max as usize, written, bytes) };
        }
        Ok(())
    }

    fn write_string(self, field: GzipStringField, offset: usize, bytes: &[u8]) -> usize {
        let head = self.0.as_ptr();
        // SAFETY: both metadata pointers are required initialized inputs.
        let ptr = unsafe {
            match field {
                GzipStringField::Name => (*head).name,
                GzipStringField::Comment => (*head).comment,
            }
        };
        if ptr.is_null() {
            return 0;
        }
        // SAFETY: the selected non-null pointer requires an initialized capacity
        // and a writable span of that size, disjoint from the header and input.
        unsafe {
            let capacity = match field {
                GzipStringField::Name => (*head).name_max,
                GzipStringField::Comment => (*head).comm_max,
            };
            Self::write_bounded(ptr, capacity as usize, offset, bytes)
        }
    }
}

/// Consume a gzip NUL-terminated metadata field across any number of caller
/// input fragments. The stored count reflects only bytes that fit the destination,
/// while the input cursor and optional header CRC always account for the entire field.
fn consume_gzip_header_string(
    reader: &mut BitReader<'_>,
    header: Option<GzipHeaderOutput>,
    field: GzipStringField,
    stored: &mut usize,
    checksum: &mut u32,
    update_crc: bool,
) -> bool {
    let available = reader.as_slice();
    let terminator = available.iter().position(|&byte| byte == 0);
    let count = terminator.map_or(available.len(), |position| position + 1);
    let bytes = &available[..count];

    if let Some(header) = header {
        *stored += header.write_string(field, *stored, bytes);
    }
    if update_crc {
        *checksum = crc32(*checksum, bytes);
    }
    reader.advance(count);

    terminator.is_some()
}

#[repr(C, align(64))]
pub struct State<'a> {
    kind: CodecKind,
    /// Current inflate mode
    mode: Mode,

    flags: Flags,

    /// log base 2 of requested window size
    wbits: u8,

    /// bitflag
    ///
    /// - bit 0 true if zlib
    /// - bit 1 true if gzip
    /// - bit 2 true to validate check value
    wrap: u8,

    // allocated window if needed (capacity == 0 if unused)
    window: Window<'a>,

    //
    /// number of code length code lengths
    ncode: usize,
    /// number of length code lengths
    nlen: usize,
    /// number of distance code lengths
    ndist: usize,
    /// number of code lengths in lens[]
    have: usize,
    /// next available space in codes[]
    next: usize, // represented as an index, don't want a self-referential structure here

    // Only buffered bits persist across calls; caller input pointers are call-local.
    bit_buffer: BitBuffer,

    total: usize,

    /// length of a block to copy
    length: usize,
    /// distance back to copy the string from
    offset: usize,

    /// DEFLATE extra-bit count (at most 15 bits), stored in its native width.
    extra: u8,

    /// Original gzip XLEN, retained independently of the caller header output.
    gzip_extra_len: u16,

    /// bits back of last unprocessed length/lit
    back: usize,

    /// initial length of match
    was: usize,

    gzip_flags: i32,

    checksum: u32,
    crc_fold: Crc32Fold,

    error_message: Option<&'static str>,

    /// Caller-owned gzip-header destination. zlib permits `inflateCopy()` to duplicate this
    /// handle, so it must not be represented as a long-lived Rust `&mut` reference.
    head: Option<GzipHeaderOutput>,
    dmax: usize,

    /// table for length/literal codes
    len_table: Table,

    /// table for dist codes
    dist_table: Table,

    // During CodeLens, this holds the code-length alphabet (at most 128
    // root entries). Its lifetime ends before the dynamic literal/length
    // table is constructed in this same storage.
    len_codes: [Code; crate::ENOUGH_LENS],
    dist_codes: [Code; crate::ENOUGH_DISTS],

    /// temporary storage space for code lengths
    lens: [u16; 320],
    /// work area for code table building
    work: [u16; 288],

    allocation_start: *mut AlignedAllocationBlock,
    total_allocation_size: usize,

    // Back-only state stays at the cold tail so regular decode field offsets do not move.
    #[cfg(any(test, feature = "__internal-api"))]
    back_window: BackWindow<'a>,
}

const _: () = assert!(core::mem::offset_of!(State<'static>, kind) == 0);

impl State<'_> {
    fn new(kind: CodecKind) -> Self {
        Self {
            kind,
            flags: Flags::default(),
            wrap: 0,
            mode: Mode::Head,
            length: 0,

            len_table: Table::default(),
            dist_table: Table::default(),

            wbits: 0,
            offset: 0,
            extra: 0,
            gzip_extra_len: 0,
            back: 0,
            was: 0,

            bit_buffer: BitBuffer::default(),

            total: 0,

            window: Window::empty(),
            #[cfg(any(test, feature = "__internal-api"))]
            back_window: BackWindow::empty(),
            head: None,

            lens: [0u16; 320],
            work: [0u16; 288],

            ncode: 0,
            nlen: 0,
            ndist: 0,
            have: 0,
            next: 0,

            error_message: None,

            checksum: 0,
            crc_fold: Crc32Fold::new(),

            dmax: 0,
            gzip_flags: 0,

            len_codes: [Code::default(); crate::ENOUGH_LENS],
            dist_codes: [Code::default(); crate::ENOUGH_DISTS],

            allocation_start: core::ptr::null_mut(),
            total_allocation_size: 0,
        }
    }
}

#[cfg(any(test, feature = "__internal-api"))]
impl<'a> State<'a> {
    /// Clone regular inflate state while rebinding the destination-owned history window.
    ///
    /// The explicit field list keeps `inflateCopy` semantics reviewable: adding a new state field
    /// requires choosing whether it is copied or rebound instead of silently joining a raw memcpy.
    fn clone_rebound(
        &self,
        window: Window<'a>,
        allocation_start: *mut AlignedAllocationBlock,
        total_allocation_size: usize,
    ) -> Self {
        debug_assert!(self.back_window.is_empty());
        Self {
            kind: self.kind,
            mode: self.mode,
            flags: self.flags,
            wbits: self.wbits,
            wrap: self.wrap,
            window,
            back_window: BackWindow::empty(),
            ncode: self.ncode,
            nlen: self.nlen,
            ndist: self.ndist,
            have: self.have,
            next: self.next,
            bit_buffer: self.bit_buffer,
            total: self.total,
            length: self.length,
            offset: self.offset,
            extra: self.extra,
            gzip_extra_len: self.gzip_extra_len,
            back: self.back,
            was: self.was,
            gzip_flags: self.gzip_flags,
            checksum: self.checksum,
            crc_fold: self.crc_fold,
            error_message: self.error_message,
            head: self.head,
            dmax: self.dmax,
            len_table: self.len_table,
            dist_table: self.dist_table,
            len_codes: self.len_codes,
            dist_codes: self.dist_codes,
            lens: self.lens,
            work: self.work,
            allocation_start,
            total_allocation_size,
        }
    }
}

impl State<'_> {
    /// Record one transmitted code-length-alphabet entry in RFC 1951 order.
    const fn append_code_length_alphabet(&mut self, length: u16) {
        self.lens[CODE_LENGTH_ORDER[self.have]] = length;
        self.have += 1;
    }

    /// Append a decoded repeat instruction only if the complete run is valid.
    /// No partially initialized code lengths become visible on failure.
    fn append_code_length_repeat(
        &mut self,
        repeat: CodeLengthRepeat,
        extra_value: u64,
    ) -> Result<(), &'static str> {
        const BAD_REPEAT: &str = "invalid bit length repeat\0";
        let remaining = (self.nlen + self.ndist)
            .checked_sub(self.have)
            .ok_or(BAD_REPEAT)?;
        let extra = usize::try_from(extra_value).map_err(|_| BAD_REPEAT)?;
        let count = repeat.base_count.checked_add(extra).ok_or(BAD_REPEAT)?;
        if count > remaining {
            return Err(BAD_REPEAT);
        }
        let value = if repeat.previous {
            if self.have == 0 {
                return Err(BAD_REPEAT);
            }
            self.lens[self.have - 1]
        } else {
            0
        };
        self.lens[self.have..self.have + count].fill(value);
        self.have += count;
        Ok(())
    }

    /// Complete the code-length alphabet and construct its canonical table.
    /// Both inflate front-ends use the same validation and table metadata.
    fn finish_code_length_alphabet(&mut self) -> Result<(), &'static str> {
        while self.have < CODE_LENGTH_ORDER.len() {
            self.append_code_length_alphabet(0);
        }

        let InflateTable::Success { root, used } = inflate_table(
            CodeType::Codes,
            &self.lens[..CODE_LENGTH_ORDER.len()],
            &mut self.len_codes[..1 << 7],
            7,
            &mut self.work,
        ) else {
            return Err("invalid code lengths set\0");
        };

        self.next = used;
        self.len_table.codes = Codes::Len;
        self.len_table.bits = root;
        self.have = 0;
        Ok(())
    }

    /// Build the dynamic literal/length and distance tables after both length
    /// alphabets are decoded. The ordinary and callback decoders share the
    /// exact same validation, code-table sizes and error strings.
    fn finish_dynamic_trees(&mut self) -> Result<(), &'static str> {
        if self.lens[256] == 0 {
            return Err("invalid code -- missing end-of-block\0");
        }

        let InflateTable::Success { root, used } = inflate_table(
            CodeType::Lens,
            &self.lens[..self.nlen],
            &mut self.len_codes,
            10,
            &mut self.work,
        ) else {
            return Err("invalid literal/lengths set\0");
        };
        self.len_table.codes = Codes::Len;
        self.len_table.bits = root;
        self.next = used;

        let InflateTable::Success { root, used } = inflate_table(
            CodeType::Dists,
            &self.lens[self.nlen..][..self.ndist],
            &mut self.dist_codes,
            9,
            &mut self.work,
        ) else {
            return Err("invalid distances set\0");
        };
        self.dist_table.codes = Codes::Dist;
        self.dist_table.bits = root;
        self.next += used;
        Ok(())
    }

    const fn len_table_ref(&self) -> &[Code] {
        match self.len_table.codes {
            Codes::Fixed => &self::inffixed_tbl::LENFIX,
            Codes::Len => &self.len_codes,
            Codes::Dist => &self.dist_codes,
        }
    }

    const fn dist_table_ref(&self) -> &[Code] {
        match self.dist_table.codes {
            Codes::Fixed => &self::inffixed_tbl::DISTFIX,
            Codes::Len => &self.len_codes,
            Codes::Dist => &self.dist_codes,
        }
    }

    const fn len_table_get(&self, index: usize) -> Code {
        self.len_table_ref()[index]
    }

    #[cfg(any(test, feature = "__internal-api"))]
    const fn dist_table_get(&self, index: usize) -> Code {
        self.dist_table_ref()[index]
    }
}

// swaps endianness
const fn zswap32(q: u32) -> u32 {
    u32::from_be(q.to_le())
}

const INFLATE_FAST_MIN_HAVE: usize = 15;
// One outer iteration can produce two literals and one maximum-length match.
const INFLATE_FAST_MIN_LEFT: usize = 2 + crate::deflate::STD_MAX_MATCH;
// Two literal symbols, one length symbol, and one distance symbol, each
// up to MAX_BITS, followed by their maximum extra-bit fields.
const MAX_FAST_ITERATION_BITS: usize =
    4 * MAX_BITS as usize + MAX_LENGTH_EXTRA_BITS as usize + MAX_DIST_EXTRA_BITS as usize;
const MAX_FAST_ITERATION_BYTES: usize = MAX_FAST_ITERATION_BITS.div_ceil(8);
// Callback decoding counts raw input rather than the logical bit reservoir.
// One loop iteration performs at most two eight-byte refills.
const MAX_FAST_ITERATION_RAW_BYTES: usize = 2 * bitreader::MAX_REFILL_BYTES as usize;

/// Caller-output cursor for one ordinary inflate call.
///
/// The writer points into `z_stream.next_out` and therefore must not live in persistent `State`.
/// `accounted_remaining` preserves zlib's trailer bookkeeping: when checksum processing folds
/// bytes already produced in this call into `State::total`, later return accounting starts from
/// that checkpoint instead of counting those bytes twice.
struct InflateOutput<'a> {
    writer: Writer<'a>,
    accounted_remaining: usize,
    discards_tail: bool,
}

impl InflateOutput<'_> {
    const unsafe fn new_uninit(ptr: *mut u8, len: usize) -> Self {
        Self {
            // SAFETY: this private unsafe constructor carries the same live,
            // exclusive writable buffer contract as Writer::new_uninit.
            writer: unsafe { Writer::new_uninit(ptr, len) },
            accounted_remaining: len,
            discards_tail: false,
        }
    }

    #[inline]
    const fn mark_accounted(&mut self) {
        self.accounted_remaining = self.writer.remaining();
    }
    #[inline]
    const fn written_since_accounted(&self) -> usize {
        self.accounted_remaining - self.writer.remaining()
    }
    #[inline]
    const fn remaining(&self) -> usize {
        self.writer.remaining()
    }
    #[inline]
    const fn len(&self) -> usize {
        self.writer.len()
    }
    #[inline]
    const fn is_full(&self) -> bool {
        self.writer.is_full()
    }
    #[inline]
    fn filled(&self) -> &[u8] {
        self.writer.filled()
    }
    #[inline]
    const fn next_out(&mut self) -> *mut core::mem::MaybeUninit<u8> {
        self.writer.next_out()
    }
    #[inline]
    const fn push(&mut self, byte: u8) {
        self.writer.push(byte);
    }
    #[inline]
    fn extend(&mut self, bytes: &[u8]) {
        self.writer.extend(bytes);
    }
    #[inline]
    fn fill_zero(&mut self, len: usize) {
        self.writer.fill_zero(len);
    }
    #[inline]
    fn extend_from_window(&mut self, window: &Window<'_>, range: core::ops::Range<usize>) {
        self.writer.extend_from_window(window, range);
    }
    #[inline]
    fn copy_match(&mut self, offset_from_end: usize, length: usize) {
        self.writer.copy_match_fast(offset_from_end, length);
    }
}

#[derive(Debug, Clone, Copy)]
struct DispatchExit {
    mode: Mode,
    code: ReturnCode,
}

/// Outcome of wrapper-only decoding. A paused header retains its exact
/// submode without leaking a partial transition to the DEFLATE body.
#[derive(Debug, Clone, Copy)]
enum WrapperProgress {
    Ready(Mode),
    Paused(Mode),
}

#[derive(Debug, Clone, Copy)]
struct LenDecodeOutcome<'input> {
    mode: Mode,
    reader: BitReader<'input>,
    flow: ControlFlow<ReturnCode, ()>,
}

impl<'input> LenDecodeOutcome<'input> {
    const fn continue_with(mode: Mode, reader: BitReader<'input>) -> Self {
        Self {
            mode,
            reader,
            flow: ControlFlow::Continue(()),
        }
    }

    const fn break_with(mode: Mode, reader: BitReader<'input>, code: ReturnCode) -> Self {
        Self {
            mode,
            reader,
            flow: ControlFlow::Break(code),
        }
    }
}

#[inline]
fn need_bits_for_mode(
    reader: &mut BitReader<'_>,
    count: usize,
    mode: Mode,
) -> Result<(), DispatchExit> {
    reader
        .need_bits(count)
        .map_err(|code| DispatchExit { mode, code })
}

#[inline]
fn pull_byte_for_mode(reader: &mut BitReader<'_>, mode: Mode) -> Result<u8, DispatchExit> {
    reader
        .pull_byte()
        .map_err(|code| DispatchExit { mode, code })
}

#[derive(Debug, Clone, Copy)]
enum DistanceDecodeError {
    Input(ReturnCode),
    InvalidCode,
}

#[derive(Debug, Clone, Copy)]
struct DecodedDistance {
    offset: usize,
    extra: u8,
    back_bits: usize,
}

/// Emit a DEFLATE literal only if the decoded code is a real byte.
/// Malformed tables must not silently truncate a value above 255.
#[inline]
fn emit_literal(output: &mut InflateOutput<'_>, value: usize) -> Result<bool, &'static str> {
    let literal = u8::try_from(value).map_err(|_| "invalid literal/length code\0")?;
    if output.is_full() {
        return Ok(false);
    }
    output.push(literal);
    Ok(true)
}

#[inline]
fn consume_extra_bits(
    reader: &mut BitReader<'_>,
    extra: u8,
    value: &mut usize,
    back: &mut usize,
) -> Result<(), ReturnCode> {
    if extra != 0 {
        let width = usize::from(extra);
        reader.need_bits(width)?;
        *value += reader.bits_usize(width);
        reader.drop_bits(extra);
        *back += width;
    }
    Ok(())
}

/// Finish the optional length extra bits once, then remember the full match
/// length for inflateMark. Both decoder paths use this exact transition.
#[inline]
fn decode_length_extension(
    reader: &mut BitReader<'_>,
    extra: u8,
    length: &mut usize,
    was: &mut usize,
    back: &mut usize,
) -> Result<Mode, ReturnCode> {
    consume_extra_bits(reader, extra, length, back)?;
    *was = *length;
    Ok(Mode::Dist)
}

#[derive(Debug, Clone, Copy)]
enum DistanceExtensionError {
    Input(ReturnCode),
    TooFarBack,
}

/// Finish the distance extra bits and validate the DEFLATE window bound.
#[inline]
fn decode_distance_extension(
    reader: &mut BitReader<'_>,
    extra: u8,
    offset: &mut usize,
    back: &mut usize,
    dmax: usize,
) -> Result<Mode, DistanceExtensionError> {
    consume_extra_bits(reader, extra, offset, back).map_err(DistanceExtensionError::Input)?;
    if INFLATE_STRICT && *offset > dmax {
        return Err(DistanceExtensionError::TooFarBack);
    }
    Ok(Mode::Match)
}

/// Validate the two little-endian 16-bit words that prefix a stored
/// DEFLATE block. A failed complement check is a format error, not a
/// truncated or partially accepted length.
#[inline]
fn stored_block_length(header: u32) -> Option<u16> {
    let bytes = header.to_le_bytes();
    let len = u16::from_le_bytes([bytes[0], bytes[1]]);
    let complement = u16::from_le_bytes([bytes[2], bytes[3]]);
    (len == !complement).then_some(len)
}

/// gzip's ISIZE trailer is defined modulo 2^32, even when a decompression
/// has produced more than 4 GiB. Preserve the low four bytes explicitly on
/// both 32- and 64-bit hosts rather than requiring a fallible cast.
#[inline]
const fn gzip_isize(total: usize) -> u32 {
    let bytes = total.to_le_bytes();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// One complete Huffman symbol and the number of bits consumed to reach it.
/// Length alphabets have literal entries with op=0; distance alphabets use
/// op=0 for subtable links. All other lookup mechanics are identical.
#[derive(Debug, Clone, Copy)]
struct DecodedHuffmanCode {
    entry: Code,
    bits: usize,
}

#[inline]
fn decode_huffman_code<const LITERAL_LENGTH: bool>(
    reader: &mut BitReader<'_>,
    table: &[Code],
    table_bits: usize,
) -> Result<DecodedHuffmanCode, ReturnCode> {
    let mut here = loop {
        let here = table[reader.bits_usize(table_bits)];
        if here.bits <= reader.bits_in_buffer() {
            break here;
        }
        reader.pull_byte()?;
    };

    let prefix_bits = if here.op & 0xf0 == 0 && (!LITERAL_LENGTH || here.op != 0) {
        let last = here;
        here = loop {
            let bits = reader.bits_u16(usize::from(last.bits + last.op));
            let here = table[usize::from(last.val) + usize::from(bits >> last.bits)];
            if last.bits + here.bits <= reader.bits_in_buffer() {
                break here;
            }
            reader.pull_byte()?;
        };
        reader.drop_bits(last.bits);
        usize::from(last.bits)
    } else {
        0
    };

    reader.drop_bits(here.bits);
    Ok(DecodedHuffmanCode {
        entry: here,
        bits: prefix_bits + usize::from(here.bits),
    })
}

#[inline]
fn decode_distance_code(
    reader: &mut BitReader<'_>,
    table: &[Code],
    table_bits: usize,
) -> Result<DecodedDistance, DistanceDecodeError> {
    let decoded = decode_huffman_code::<false>(reader, table, table_bits)
        .map_err(DistanceDecodeError::Input)?;
    if decoded.entry.op & 64 != 0 {
        return Err(DistanceDecodeError::InvalidCode);
    }

    Ok(DecodedDistance {
        offset: usize::from(decoded.entry.val),
        extra: decoded.entry.op & MAX_BITS,
        back_bits: decoded.bits,
    })
}

/// Commit a fully decoded distance symbol. The lookup's Huffman-table
/// borrow has ended before these mutable state fields are updated.
#[inline]
const fn accept_distance_code(
    decoded: DecodedDistance,
    back: &mut usize,
    offset: &mut usize,
    extra: &mut u8,
) -> Mode {
    *back += decoded.back_bits;
    *offset = decoded.offset;
    *extra = decoded.extra;
    Mode::DistExt
}

#[inline]
fn copy_match_bytes(
    window: &Window<'_>,
    sane: bool,
    offset: usize,
    length: &mut usize,
    output: &mut InflateOutput<'_>,
) -> Result<bool, &'static str> {
    let left = output.remaining();
    let output_len = output.len();

    let copied = if offset > output_len {
        let mut from_end = offset - output_len;
        if from_end > window.have() {
            if sane {
                return Err("invalid distance too far back\0");
            }
            // Non-strict inflateUndermine is defined to synthesize zero
            // bytes for the history that precedes the initialized window.
            // The resumed Match state re-enters here with the remaining length.
            let missing = from_end - window.have();
            let copied = missing.min(*length).min(left);
            output.fill_zero(copied);
            *length -= copied;
            return Ok(*length == 0);
        }

        let wnext = window.next();
        let wsize = window.size();
        let from = if from_end > wnext {
            from_end -= wnext;
            wsize - from_end
        } else {
            wnext - from_end
        };

        let copied = Ord::min(Ord::min(from_end, *length), left);
        output.extend_from_window(window, from..from + copied);
        copied
    } else {
        let copied = Ord::min(*length, left);
        output.copy_match(offset, copied);
        copied
    };

    *length -= copied;
    Ok(*length == 0)
}

/// Copy a pending match until it finishes, the current output buffer fills,
/// or history validation fails. Narrow borrows preserve the slow decoder's
/// separately cached Huffman table references.
#[inline]
fn copy_pending_match(
    window: &Window<'_>,
    sane: bool,
    offset: usize,
    length: &mut usize,
    output: &mut InflateOutput<'_>,
) -> Result<bool, &'static str> {
    loop {
        if output.is_full() {
            return Ok(false);
        }
        if copy_match_bytes(window, sane, offset, length, output)? {
            return Ok(true);
        }
    }
}

/// Interpret a complete length-table symbol without mutating the Huffman
/// table storage or touching the caller's buffered input cursor.
#[inline]
fn accept_length_code(
    decoded: DecodedHuffmanCode,
    back: &mut usize,
    length: &mut usize,
    extra: &mut u8,
) -> Result<Mode, &'static str> {
    *back = decoded.bits;
    let here = decoded.entry;
    *length = usize::from(here.val);
    if here.op == 0 {
        return Ok(Mode::Lit);
    }
    if here.op & 32 != 0 {
        *back = usize::MAX;
        return Ok(Mode::Type);
    }
    if here.op & 64 != 0 {
        return Err("invalid literal/length code\0");
    }
    *extra = here.op & MAX_BITS;
    Ok(Mode::LenExt)
}

impl State<'_> {
    // This logic is split into its own function for two reasons
    //
    // - We get to load state to the stack; doing this in all cases is expensive, but doing it just
    //      for Len and related states is very helpful.
    // - The `-Cllvm-args=-enable-dfa-jump-thread` llvm arg is able to optimize this function, but
    //      not the entirity of `dispatch`. We get a massive boost from that pass.
    //
    // Resumed substates still enter directly through `dispatch`: routing all of them back through
    // this function measurably regresses tiny-chunk inflate. Shared inline primitives below this
    // boundary remove the duplicated decode/copy mechanics without changing that call shape.
    fn len_and_friends(
        &mut self,
        reader: &mut BitReader<'_>,
        output: &mut InflateOutput<'_>,
    ) -> ControlFlow<ReturnCode, ()> {
        let avail_in = reader.bytes_remaining();
        let avail_out = output.remaining();

        if avail_in >= INFLATE_FAST_MIN_HAVE && avail_out >= INFLATE_FAST_MIN_LEFT {
            inflate_fast_output(self, reader, output);
            match self.mode {
                Mode::Len => {}
                _ => return ControlFlow::Continue(()),
            }
        }

        let outcome = self.len_and_friends_inner(*reader, output);
        self.mode = outcome.mode;
        *reader = outcome.reader;
        outcome.flow
    }

    /// Decode an entire length symbol before committing its resumable state.
    fn decode_slow_length_code(
        &mut self,
        bit_reader: &mut BitReader<'_>,
    ) -> Result<Mode, DispatchExit> {
        let len_table = match self.len_table.codes {
            Codes::Fixed => &self::inffixed_tbl::LENFIX[..],
            Codes::Len => &self.len_codes,
            Codes::Dist => &self.dist_codes,
        };
        self.back = 0;
        let decoded = decode_huffman_code::<true>(bit_reader, len_table, self.len_table.bits)
            .map_err(|code| DispatchExit {
                mode: Mode::Len,
                code,
            })?;
        match accept_length_code(decoded, &mut self.back, &mut self.length, &mut self.extra) {
            Ok(next) => Ok(next),
            Err(msg) => {
                self.error_message = Some(msg);
                Err(DispatchExit {
                    mode: Mode::Bad,
                    code: ReturnCode::DataError,
                })
            }
        }
    }

    fn decode_slow_distance_code(
        &mut self,
        bit_reader: &mut BitReader<'_>,
    ) -> Result<Mode, DispatchExit> {
        let dist_table = match self.dist_table.codes {
            Codes::Fixed => &self::inffixed_tbl::DISTFIX[..],
            Codes::Len => &self.len_codes,
            Codes::Dist => &self.dist_codes,
        };
        match decode_distance_code(bit_reader, dist_table, self.dist_table.bits) {
            Ok(decoded) => Ok(accept_distance_code(
                decoded,
                &mut self.back,
                &mut self.offset,
                &mut self.extra,
            )),
            Err(DistanceDecodeError::Input(code)) => Err(DispatchExit {
                mode: Mode::Dist,
                code,
            }),
            Err(DistanceDecodeError::InvalidCode) => {
                self.error_message = Some("invalid distance code\0");
                Err(DispatchExit {
                    mode: Mode::Bad,
                    code: ReturnCode::DataError,
                })
            }
        }
    }

    fn decode_slow_distance_extension(
        &mut self,
        bit_reader: &mut BitReader<'_>,
    ) -> Result<Mode, DispatchExit> {
        match decode_distance_extension(
            bit_reader,
            self.extra,
            &mut self.offset,
            &mut self.back,
            self.dmax,
        ) {
            Ok(next) => Ok(next),
            Err(DistanceExtensionError::Input(code)) => Err(DispatchExit {
                mode: Mode::DistExt,
                code,
            }),
            Err(DistanceExtensionError::TooFarBack) => {
                self.error_message = Some("invalid distance code too far back\0");
                Err(DispatchExit {
                    mode: Mode::Bad,
                    code: ReturnCode::DataError,
                })
            }
        }
    }

    fn len_and_friends_inner<'input>(
        &mut self,
        mut bit_reader: BitReader<'input>,
        output: &mut InflateOutput<'_>,
    ) -> LenDecodeOutcome<'input> {
        let mut mode = self.mode;

        loop {
            mode = 'top: {
                match mode {
                    Mode::Len => {
                        let avail_in = bit_reader.bytes_remaining();
                        let avail_out = output.remaining();

                        // The fast decoder may emit a maximum-length DEFLATE match before it
                        // rechecks output space, so keep the complete fast-path reserve available.
                        if avail_in >= INFLATE_FAST_MIN_HAVE && avail_out >= INFLATE_FAST_MIN_LEFT {
                            self.mode = mode;
                            inflate_fast_output(self, &mut bit_reader, output);
                            return LenDecodeOutcome::continue_with(self.mode, bit_reader);
                        }

                        match self.decode_slow_length_code(&mut bit_reader) {
                            Ok(Mode::Type) => {
                                return LenDecodeOutcome::continue_with(Mode::Type, bit_reader);
                            }
                            Ok(next) => break 'top next,
                            Err(exit) => {
                                return LenDecodeOutcome::break_with(
                                    exit.mode, bit_reader, exit.code,
                                );
                            }
                        }
                    }
                    Mode::Lit => match emit_literal(output, self.length) {
                        Ok(true) => break 'top Mode::Len,
                        Ok(false) => {
                            return LenDecodeOutcome::break_with(
                                Mode::Lit,
                                bit_reader,
                                ReturnCode::Ok,
                            );
                        }
                        Err(msg) => {
                            self.error_message = Some(msg);
                            return LenDecodeOutcome::break_with(
                                Mode::Bad,
                                bit_reader,
                                ReturnCode::DataError,
                            );
                        }
                    },
                    Mode::LenExt => match decode_length_extension(
                        &mut bit_reader,
                        self.extra,
                        &mut self.length,
                        &mut self.was,
                        &mut self.back,
                    ) {
                        Ok(next) => break 'top next,
                        Err(code) => {
                            return LenDecodeOutcome::break_with(Mode::LenExt, bit_reader, code);
                        }
                    },
                    Mode::Dist => match self.decode_slow_distance_code(&mut bit_reader) {
                        Ok(next) => break 'top next,
                        Err(exit) => {
                            return LenDecodeOutcome::break_with(exit.mode, bit_reader, exit.code);
                        }
                    },
                    Mode::DistExt => match self.decode_slow_distance_extension(&mut bit_reader) {
                        Ok(next) => break 'top next,
                        Err(exit) => {
                            return LenDecodeOutcome::break_with(exit.mode, bit_reader, exit.code);
                        }
                    },
                    Mode::Match => match copy_pending_match(
                        &self.window,
                        self.flags.contains(Flags::SANE),
                        self.offset,
                        &mut self.length,
                        output,
                    ) {
                        Ok(true) => break 'top Mode::Len,
                        Ok(false) => {
                            return LenDecodeOutcome::break_with(
                                Mode::Match,
                                bit_reader,
                                ReturnCode::Ok,
                            );
                        }
                        Err(msg) => {
                            self.error_message = Some(msg);
                            return LenDecodeOutcome::break_with(
                                Mode::Bad,
                                bit_reader,
                                ReturnCode::DataError,
                            );
                        }
                    },
                    other => unreachable!("len decoder entered non-literal/match state: {other:?}"),
                }
            }
        }
    }

    /// Header errors must publish the Bad mode on return, including when
    /// parsing is resumed after a partial input chunk.
    const fn invalid_header(&mut self, msg: &'static str) -> DispatchExit {
        DispatchExit {
            mode: Mode::Bad,
            code: self.bad(msg),
        }
    }

    /// Read the wrapper's leading two bytes, dispatching zlib or gzip without
    /// touching payload input. Header-only work remains off the inflate hot path.
    fn decode_wrapper_head(
        &mut self,
        bit_reader: &mut BitReader<'_>,
    ) -> Result<Mode, DispatchExit> {
        if self.wrap == 0 {
            return Ok(Mode::TypeDo);
        }
        need_bits_for_mode(bit_reader, 16, Mode::Head)?;

        if (self.wrap & 2) != 0 && bit_reader.hold() == 0x8b1f {
            if self.wbits == 0 {
                self.wbits = 15;
                self.window.set_size(1 << self.wbits);
            }
            self.checksum = crc32(
                crate::CRC32_INITIAL_VALUE,
                &bit_reader.bits_u16(16).to_le_bytes(),
            );
            bit_reader.init_bits();
            return Ok(Mode::Flags);
        }

        if let Some(header) = self.head {
            header.set_done(-1);
        }

        if (self.wrap & 1) == 0
            || !((bit_reader.bits(8) << 8) + (bit_reader.hold() >> 8)).is_multiple_of(31)
        {
            return Err(self.invalid_header("incorrect header check\0"));
        }
        if i32::from(bit_reader.bits_u16(4)) != Z_DEFLATED {
            return Err(self.invalid_header("unknown compression method\0"));
        }

        bit_reader.drop_bits(4);
        let len = bit_reader.bits_u16(4).to_le_bytes()[0] + 8;
        if i32::from(len) > MAX_WBITS || (self.wbits != 0 && len > self.wbits) {
            return Err(self.invalid_header("invalid window size\0"));
        }
        if self.wbits == 0 {
            self.wbits = len;
            self.window.set_size(1 << len);
        }

        self.dmax = 1 << len;
        self.gzip_flags = 0;
        self.checksum = crate::ADLER32_INITIAL_VALUE;
        let has_dictionary = bit_reader.hold() & 0x200 != 0;
        bit_reader.init_bits();
        Ok(if has_dictionary {
            Mode::DictId
        } else {
            Mode::Type
        })
    }

    fn decode_gzip_flags(&mut self, bit_reader: &mut BitReader<'_>) -> Result<Mode, DispatchExit> {
        need_bits_for_mode(bit_reader, 16, Mode::Flags)?;
        let bytes = bit_reader.bits_u16(16).to_le_bytes();
        self.gzip_flags = i32::from(u16::from_le_bytes(bytes));
        if self.gzip_flags & 0xff != Z_DEFLATED {
            return Err(self.invalid_header("unknown compression method\0"));
        }
        if self.gzip_flags & 0xe000 != 0 {
            return Err(self.invalid_header("unknown header flags set\0"));
        }

        if let Some(head) = self.head {
            head.set_text(i32::from(bytes[1] & 1));
        }
        if self.gzip_flags & 0x0200 != 0 && self.wrap & 4 != 0 {
            self.checksum = crc32(self.checksum, &bytes);
        }
        bit_reader.init_bits();
        Ok(Mode::Time)
    }

    fn decode_gzip_time(&mut self, bit_reader: &mut BitReader<'_>) -> Result<Mode, DispatchExit> {
        need_bits_for_mode(bit_reader, 32, Mode::Time)?;
        let timestamp = bit_reader.bits_u32(32);
        if let Some(head) = self.head {
            head.set_time(z_size::from(timestamp));
        }
        if self.gzip_flags & 0x0200 != 0 && self.wrap & 4 != 0 {
            self.checksum = crc32(self.checksum, &timestamp.to_le_bytes());
        }
        bit_reader.init_bits();
        Ok(Mode::Os)
    }

    fn decode_gzip_os(&mut self, bit_reader: &mut BitReader<'_>) -> Result<Mode, DispatchExit> {
        need_bits_for_mode(bit_reader, 16, Mode::Os)?;
        let bytes = bit_reader.bits_u16(16).to_le_bytes();
        if let Some(head) = self.head {
            head.set_os(i32::from(bytes[0]), i32::from(bytes[1]));
        }
        if self.gzip_flags & 0x0200 != 0 && self.wrap & 4 != 0 {
            self.checksum = crc32(self.checksum, &bytes);
        }
        bit_reader.init_bits();
        Ok(Mode::ExLen)
    }

    fn decode_gzip_extra_length(
        &mut self,
        reader: &mut BitReader<'_>,
    ) -> Result<Mode, DispatchExit> {
        if self.gzip_flags & 0x0400 != 0 {
            need_bits_for_mode(reader, 16, Mode::ExLen)?;
            let extra_len = reader.bits_u16(16);
            self.gzip_extra_len = extra_len;
            self.length = usize::from(extra_len);
            if let Some(head) = self.head {
                head.set_extra_len(extra_len);
            }
            if self.gzip_flags & 0x0200 != 0 && self.wrap & 4 != 0 {
                self.checksum = crc32(self.checksum, &extra_len.to_le_bytes());
            }
            reader.init_bits();
        } else if let Some(head) = self.head {
            head.clear_extra();
        }
        Ok(Mode::Extra)
    }

    /// None means the field is still incomplete, so the caller must return
    /// Ok without advancing the persistent gzip header mode.
    fn decode_gzip_extra(
        &mut self,
        reader: &mut BitReader<'_>,
    ) -> Result<Option<Mode>, DispatchExit> {
        if self.gzip_flags & 0x0400 != 0 {
            let available = self.length.min(reader.bytes_remaining());
            if available > 0 {
                let bytes = &reader.as_slice()[..available];
                if let Some(head) = self.head {
                    head.write_extra(self.gzip_extra_len, self.length, bytes)
                        .map_err(|code| DispatchExit {
                            mode: Mode::Extra,
                            code,
                        })?;
                }
                if self.gzip_flags & 0x0200 != 0 && self.wrap & 4 != 0 {
                    self.checksum = crc32(self.checksum, bytes);
                }
                reader.advance(available);
                self.length -= available;
            }
            if self.length != 0 {
                return Ok(None);
            }
        }
        self.length = 0;
        Ok(Some(Mode::Name))
    }

    /// Consume the optional name or comment until its NUL byte appears.
    /// Incomplete metadata yields None with its mode and cursor intact.
    fn decode_gzip_string(
        &mut self,
        reader: &mut BitReader<'_>,
        field: GzipStringField,
    ) -> Option<Mode> {
        let (flag, next) = match field {
            GzipStringField::Name => (0x0800, Mode::Comment),
            GzipStringField::Comment => (0x1000, Mode::HCrc),
        };
        if self.gzip_flags & flag != 0 {
            if !consume_gzip_header_string(
                reader,
                self.head,
                field,
                &mut self.length,
                &mut self.checksum,
                self.gzip_flags & 0x0200 != 0 && self.wrap & 4 != 0,
            ) {
                return None;
            }
        } else if let Some(head) = self.head {
            match field {
                GzipStringField::Name => head.clear_name(),
                GzipStringField::Comment => head.clear_comment(),
            }
        }
        if matches!(field, GzipStringField::Name) {
            self.length = 0;
        }
        Some(next)
    }

    fn decode_gzip_header_crc(&mut self, reader: &mut BitReader<'_>) -> Result<Mode, DispatchExit> {
        if self.gzip_flags & 0x0200 != 0 {
            need_bits_for_mode(reader, 16, Mode::HCrc)?;
            let checksum_bytes = self.checksum.to_le_bytes();
            let expected = u16::from_le_bytes([checksum_bytes[0], checksum_bytes[1]]);
            if self.wrap & 4 != 0 && reader.bits_u16(16) != expected {
                return Err(self.invalid_header("header crc mismatch\0"));
            }
            reader.init_bits();
        }

        if let Some(head) = self.head {
            head.finish((self.gzip_flags >> 9) & 1);
        }

        // Header CRC accumulation ends here; initialize data CRC state.
        if self.wrap & 4 != 0 && self.gzip_flags != 0 {
            self.crc_fold = Crc32Fold::new();
            self.checksum = crate::CRC32_INITIAL_VALUE;
        }
        Ok(Mode::Type)
    }

    fn dispatch(
        &mut self,
        bit_reader: &mut BitReader<'_>,
        output: &mut InflateOutput<'_>,
        flush: InflateFlush,
    ) -> ReturnCode {
        let mode = self.mode;
        match self.dispatch_inner(bit_reader, output, flush, mode) {
            Ok((mode, code)) | Err(DispatchExit { mode, code }) => {
                self.mode = mode;
                code
            }
        }
    }

    /// Decode the next DEFLATE block header. The final-block marker and
    /// Huffman table selection belong to this state transition, not its caller.
    fn decode_block_type(&mut self, bit_reader: &mut BitReader<'_>) -> Result<Mode, DispatchExit> {
        if self.flags.contains(Flags::IS_LAST_BLOCK) {
            bit_reader.next_byte_boundary();
            return Ok(Mode::Check);
        }

        need_bits_for_mode(bit_reader, 3, Mode::TypeDo)?;
        let last = bit_reader.bits(1) != 0;
        self.flags.update(Flags::IS_LAST_BLOCK, last);
        bit_reader.drop_bits(1);
        let block_type = bit_reader.bits(2);
        bit_reader.drop_bits(2);

        match block_type {
            0b00 => Ok(Mode::Stored),
            0b01 => {
                self.len_table = Table {
                    codes: Codes::Fixed,
                    bits: 9,
                };
                self.dist_table = Table {
                    codes: Codes::Fixed,
                    bits: 5,
                };
                Ok(Mode::Len_)
            }
            0b10 => Ok(Mode::Table),
            0b11 => Err(DispatchExit {
                mode: Mode::Bad,
                code: self.bad("invalid block type\0"),
            }),
            _ => unreachable!("two buffered bits yield only values 0..=3"),
        }
    }

    /// Verify the trailer checksum only after its complete 32-bit field is
    /// available. Account for the current output exactly once on resume.
    fn decode_data_checksum(
        &mut self,
        bit_reader: &mut BitReader<'_>,
        output: &mut InflateOutput<'_>,
    ) -> Result<Mode, DispatchExit> {
        if self.wrap != 0 {
            need_bits_for_mode(bit_reader, 32, Mode::Check)?;
            let verify_checksum =
                self.wrap & 4 != 0 && !cfg!(feature = "__internal-fuzz-disable-checksum");
            // Even without verification, the trailer and output count must advance.
            self.total = self.total.wrapping_add(output.len());

            if verify_checksum {
                if self.gzip_flags != 0 {
                    self.crc_fold.fold(output.filled());
                    self.checksum = self.crc_fold.finish();
                } else {
                    self.checksum = adler32(self.checksum, output.filled());
                }
            }

            let given_checksum = if self.gzip_flags != 0 {
                bit_reader.bits_u32(32)
            } else {
                zswap32(bit_reader.bits_u32(32))
            };
            output.mark_accounted();

            if verify_checksum && given_checksum != self.checksum {
                return Err(DispatchExit {
                    mode: Mode::Bad,
                    code: self.bad("incorrect data check\0"),
                });
            }
            bit_reader.init_bits();
        }
        Ok(Mode::Length)
    }

    /// Read and validate the complete stored block LEN/NLEN header before
    /// advancing to the payload. A short header remains in Stored.
    fn decode_stored_header(
        &mut self,
        bit_reader: &mut BitReader<'_>,
    ) -> Result<Mode, DispatchExit> {
        bit_reader.next_byte_boundary();
        need_bits_for_mode(bit_reader, 32, Mode::Stored)?;
        let hold = bit_reader.bits_u32(32);
        let Some(length) = stored_block_length(hold) else {
            return Err(DispatchExit {
                mode: Mode::Bad,
                code: self.bad("invalid stored block lengths\0"),
            });
        };
        self.length = usize::from(length);
        bit_reader.init_bits();
        Ok(Mode::CopyBlock)
    }

    /// A stored payload is byte-aligned and needs at most one contiguous copy
    /// per public inflate call. None signals input/output exhaustion.
    fn copy_stored_payload(
        &mut self,
        reader: &mut BitReader<'_>,
        output: &mut InflateOutput<'_>,
    ) -> Option<Mode> {
        if self.length == 0 {
            return Some(Mode::Type);
        }
        let count = self
            .length
            .min(output.remaining())
            .min(reader.bytes_remaining());
        if count == 0 {
            return None;
        }

        output.extend(&reader.as_slice()[..count]);
        reader.advance(count);
        self.length -= count;
        (self.length == 0).then_some(Mode::Type)
    }

    /// Decode a complete dynamic Huffman table header or keep Table on
    /// starvation. Check symbol-count limits before altering table storage.
    fn decode_dynamic_table_header(
        &mut self,
        reader: &mut BitReader<'_>,
    ) -> Result<Mode, DispatchExit> {
        need_bits_for_mode(reader, 14, Mode::Table)?;
        self.nlen = reader.bits_usize(5) + 257;
        reader.drop_bits(5);
        self.ndist = reader.bits_usize(5) + 1;
        reader.drop_bits(5);
        self.ncode = reader.bits_usize(4) + 4;
        reader.drop_bits(4);

        if self.nlen > 286 || self.ndist > 30 {
            return Err(DispatchExit {
                mode: Mode::Bad,
                code: self.bad("too many length or distance symbols\0"),
            });
        }
        self.have = 0;
        Ok(Mode::LenLens)
    }

    /// Read the code-length alphabet incrementally, publishing the next mode
    /// only once all symbols and their Huffman table are validated.
    fn decode_code_length_alphabet(
        &mut self,
        reader: &mut BitReader<'_>,
    ) -> Result<Mode, DispatchExit> {
        while self.have < self.ncode {
            need_bits_for_mode(reader, 3, Mode::LenLens)?;
            self.append_code_length_alphabet(reader.bits_u16(3));
            reader.drop_bits(3);
        }
        if let Err(msg) = self.finish_code_length_alphabet() {
            return Err(DispatchExit {
                mode: Mode::Bad,
                code: self.bad(msg),
            });
        }
        Ok(Mode::CodeLens)
    }

    /// Complete the dynamic literal/length and distance alphabets. Input
    /// starvation preserves the `CodeLens` mode and the partial symbol count.
    fn decode_code_lengths(&mut self, bit_reader: &mut BitReader<'_>) -> Result<(), DispatchExit> {
        while self.have < self.nlen + self.ndist {
            let here = loop {
                let bits = bit_reader.bits_usize(self.len_table.bits);
                let here = self.len_table_get(bits);
                if here.bits <= bit_reader.bits_in_buffer() {
                    break here;
                }

                pull_byte_for_mode(bit_reader, Mode::CodeLens)?;
            };

            let here_bits = here.bits;
            match here.val {
                0..=15 => {
                    bit_reader.drop_bits(here_bits);
                    self.lens[self.have] = here.val;
                    self.have += 1;
                }
                symbol => {
                    let Some(repeat) = CodeLengthRepeat::from_symbol(symbol) else {
                        return Err(DispatchExit {
                            mode: Mode::Bad,
                            code: self.bad("invalid bit length repeat\0"),
                        });
                    };
                    need_bits_for_mode(
                        bit_reader,
                        usize::from(here_bits) + usize::from(repeat.extra_bits),
                        Mode::CodeLens,
                    )?;
                    bit_reader.drop_bits(here_bits);
                    let extra = bit_reader.bits(usize::from(repeat.extra_bits));
                    bit_reader.drop_bits(repeat.extra_bits);
                    if let Err(msg) = self.append_code_length_repeat(repeat, extra) {
                        return Err(DispatchExit {
                            mode: Mode::Bad,
                            code: self.bad(msg),
                        });
                    }
                }
            }
        }

        if let Err(msg) = self.finish_dynamic_trees() {
            return Err(DispatchExit {
                mode: Mode::Bad,
                code: self.bad(msg),
            });
        }
        Ok(())
    }

    /// Read the RFC 1950 dictionary Adler-32 without exposing a partially
    /// consumed identifier to callers. A short read retains `DictId`.
    fn decode_dictionary_id(&mut self, reader: &mut BitReader<'_>) -> Result<Mode, DispatchExit> {
        need_bits_for_mode(reader, 32, Mode::DictId)?;
        self.checksum = zswap32(reader.bits_u32(32));
        reader.init_bits();
        Ok(Mode::Dict)
    }

    /// Verify a gzip ISIZE trailer only after its entire field is available.
    /// RFC 1952 stores the decoded byte count modulo 2^32.
    fn decode_output_length(&mut self, reader: &mut BitReader<'_>) -> Result<Mode, DispatchExit> {
        if self.wrap != 0 && self.gzip_flags != 0 {
            need_bits_for_mode(reader, 32, Mode::Length)?;
            if self.wrap & 4 != 0 && reader.bits_u32(32) != gzip_isize(self.total) {
                return Err(DispatchExit {
                    mode: Mode::Bad,
                    code: self.bad("incorrect length check\0"),
                });
            }
            reader.init_bits();
        }
        Ok(Mode::Done)
    }

    /// Complete the RFC 1950/1952 header state machine before dispatching
    /// payload blocks. A partially received gzip extra/name/comment field
    /// remains in the same mode with its input position preserved.
    fn decode_wrapper_states(
        &mut self,
        reader: &mut BitReader<'_>,
        mut mode: Mode,
    ) -> Result<WrapperProgress, DispatchExit> {
        loop {
            mode = match mode {
                Mode::Head => self.decode_wrapper_head(reader)?,
                Mode::Flags => self.decode_gzip_flags(reader)?,
                Mode::Time => self.decode_gzip_time(reader)?,
                Mode::Os => self.decode_gzip_os(reader)?,
                Mode::ExLen => self.decode_gzip_extra_length(reader)?,
                Mode::Extra => match self.decode_gzip_extra(reader)? {
                    Some(next) => next,
                    None => return Ok(WrapperProgress::Paused(Mode::Extra)),
                },
                Mode::Name => {
                    let Some(next) = self.decode_gzip_string(reader, GzipStringField::Name) else {
                        return Ok(WrapperProgress::Paused(Mode::Name));
                    };
                    next
                }
                Mode::Comment => {
                    let Some(next) = self.decode_gzip_string(reader, GzipStringField::Comment)
                    else {
                        return Ok(WrapperProgress::Paused(Mode::Comment));
                    };
                    next
                }
                Mode::HCrc => self.decode_gzip_header_crc(reader)?,
                next => return Ok(WrapperProgress::Ready(next)),
            };
        }
    }

    /// Block framing can either enter the next state or pause at a flush
    /// boundary; in the latter case the caller publishes the exact pending mode.
    fn dispatch_block_mode(
        &mut self,
        bit_reader: &mut BitReader<'_>,
        output: &mut InflateOutput<'_>,
        flush: InflateFlush,
        mode: Mode,
    ) -> Result<ControlFlow<(Mode, ReturnCode), Mode>, DispatchExit> {
        match mode {
            Mode::Type => match flush {
                InflateFlush::Block | InflateFlush::Trees => {
                    Ok(ControlFlow::Break((Mode::Type, ReturnCode::Ok)))
                }
                InflateFlush::NoFlush | InflateFlush::SyncFlush | InflateFlush::Finish => {
                    Ok(ControlFlow::Continue(Mode::TypeDo))
                }
            },
            Mode::TypeDo => {
                let next = self.decode_block_type(bit_reader)?;
                if flush == InflateFlush::Trees && matches!(next, Mode::Len_) {
                    Ok(ControlFlow::Break((next, ReturnCode::Ok)))
                } else {
                    Ok(ControlFlow::Continue(next))
                }
            }
            Mode::Stored => {
                let next = self.decode_stored_header(bit_reader)?;
                if flush == InflateFlush::Trees {
                    Ok(ControlFlow::Break((next, ReturnCode::Ok)))
                } else {
                    Ok(ControlFlow::Continue(next))
                }
            }
            Mode::CopyBlock => Ok(self.copy_stored_payload(bit_reader, output).map_or(
                ControlFlow::Break((Mode::CopyBlock, ReturnCode::Ok)),
                ControlFlow::Continue,
            )),
            Mode::Check => self
                .decode_data_checksum(bit_reader, output)
                .map(ControlFlow::Continue),
            _ => unreachable!("only block framing states enter dispatch_block_mode"),
        }
    }

    /// Both literal and back-reference emission may pause when caller output
    /// fills; an incomplete emission retains its precise mode and cursor.
    fn emit_pending_payload(
        &mut self,
        output: &mut InflateOutput<'_>,
        mode: Mode,
    ) -> Result<Option<Mode>, DispatchExit> {
        let written = match mode {
            Mode::Lit => emit_literal(output, self.length),
            Mode::Match => copy_pending_match(
                &self.window,
                self.flags.contains(Flags::SANE),
                self.offset,
                &mut self.length,
                output,
            ),
            _ => unreachable!("only pending payload states enter emit_pending_payload"),
        };
        match written {
            Ok(true) => Ok(Some(Mode::Len)),
            Ok(false) => Ok(None),
            Err(msg) => Err(DispatchExit {
                mode: Mode::Bad,
                code: self.bad(msg),
            }),
        }
    }

    fn dispatch_inner(
        &mut self,
        bit_reader: &mut BitReader<'_>,
        output: &mut InflateOutput<'_>,
        flush: InflateFlush,
        mut mode: Mode,
    ) -> Result<(Mode, ReturnCode), DispatchExit> {
        let ret = 'label: loop {
            mode = 'blk: {
                match mode {
                    Mode::Head
                    | Mode::Flags
                    | Mode::Time
                    | Mode::Os
                    | Mode::ExLen
                    | Mode::Extra
                    | Mode::Name
                    | Mode::Comment
                    | Mode::HCrc => match self.decode_wrapper_states(bit_reader, mode)? {
                        WrapperProgress::Ready(next) => break 'blk next,
                        WrapperProgress::Paused(pending) => {
                            mode = pending;
                            break 'label ReturnCode::Ok;
                        }
                    },
                    Mode::Type | Mode::TypeDo | Mode::Stored | Mode::CopyBlock | Mode::Check => {
                        match self.dispatch_block_mode(bit_reader, output, flush, mode)? {
                            ControlFlow::Continue(next) => break 'blk next,
                            ControlFlow::Break((paused, code)) => {
                                mode = paused;
                                break 'label code;
                            }
                        }
                    }
                    Mode::Len_ => {
                        break 'blk Mode::Len;
                    }
                    Mode::Len => {
                        self.mode = mode;
                        let val = self.len_and_friends(bit_reader, output);
                        mode = self.mode;
                        match val {
                            ControlFlow::Break(return_code) => break 'label return_code,
                            ControlFlow::Continue(()) => continue 'label,
                        }
                    }
                    Mode::LenExt => {
                        break 'blk decode_length_extension(
                            bit_reader,
                            self.extra,
                            &mut self.length,
                            &mut self.was,
                            &mut self.back,
                        )
                        .map_err(|code| DispatchExit {
                            mode: Mode::LenExt,
                            code,
                        })?;
                    }
                    Mode::Lit | Mode::Match => match self.emit_pending_payload(output, mode)? {
                        Some(next) => break 'blk next,
                        None => break 'label ReturnCode::Ok,
                    },
                    Mode::Dist => break 'blk self.decode_slow_distance_code(bit_reader)?,
                    Mode::DistExt => break 'blk self.decode_slow_distance_extension(bit_reader)?,
                    Mode::Table => break 'blk self.decode_dynamic_table_header(bit_reader)?,
                    Mode::LenLens => {
                        break 'blk self.decode_code_length_alphabet(bit_reader)?;
                    }
                    Mode::CodeLens => {
                        self.decode_code_lengths(bit_reader)?;
                        mode = Mode::Len_;
                        if flush == InflateFlush::Trees {
                            break 'label ReturnCode::Ok;
                        }
                        break 'blk Mode::Len_;
                    }
                    Mode::Dict => {
                        if !self.flags.contains(Flags::HAVE_DICT) {
                            break 'label ReturnCode::NeedDict;
                        }

                        self.checksum = crate::ADLER32_INITIAL_VALUE;

                        break 'blk Mode::Type;
                    }
                    Mode::DictId => break 'blk self.decode_dictionary_id(bit_reader)?,
                    Mode::Done => {
                        // Inflate stream terminated properly.
                        break 'label ReturnCode::StreamEnd;
                    }
                    Mode::Bad => {
                        let msg = "repeated call with bad state\0";
                        self.error_message = Some(msg);

                        break 'label ReturnCode::DataError;
                    }
                    #[cfg(any(test, feature = "__internal-api"))]
                    Mode::Sync => {
                        break 'label ReturnCode::StreamError;
                    }
                    Mode::Length => {
                        mode = self.decode_output_length(bit_reader)?;
                        break 'label ReturnCode::StreamEnd;
                    }
                };
            }
        };

        Ok((mode, ret))
    }

    const fn bad(&mut self, msg: &'static str) -> ReturnCode {
        self.error_message = Some(msg);
        ReturnCode::DataError
    }

    /// Stored in the `z_stream.data_type` field
    fn decoding_state(&self) -> i32 {
        let bit_reader_bits = i32::from(self.bit_buffer.bits_in_buffer());
        debug_assert!(bit_reader_bits < 64);

        let last = if self.flags.contains(Flags::IS_LAST_BLOCK) {
            64
        } else {
            0
        };

        let mode = match self.mode {
            Mode::Type => 128,
            Mode::Len_ | Mode::CopyBlock => 256,
            _ => 0,
        };

        bit_reader_bits | last | mode
    }
}

/// Compile-time output policy for the shared DEFLATE fast decoder.
///
/// Ordinary inflate may consult circular history, while inflateBack uses the
/// caller's previous full output window. Generic dispatch specializes the hot loop.
trait FastDecodeOutput {
    fn push(&mut self, byte: u8);
    fn remaining(&self) -> usize;
    fn copy_back_reference(
        &mut self,
        state: &State<'_>,
        distance: usize,
        length: usize,
    ) -> Result<(), &'static str>;
}

impl FastDecodeOutput for InflateOutput<'_> {
    #[inline]
    fn push(&mut self, byte: u8) {
        self.writer.push(byte);
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.writer.remaining()
    }

    #[inline]
    fn copy_back_reference(
        &mut self,
        state: &State<'_>,
        dist: usize,
        len: usize,
    ) -> Result<(), &'static str> {
        if dist <= self.len() {
            self.copy_match(dist, len);
            return Ok(());
        }
        copy_fast_match_from_history(self, state, dist, len)
    }
}

/// Whole-buffer vector destinations publish only the logical prefix, so
/// an in-capacity match store may also initialize discarded bytes. Keep
/// that policy in a separate monomorphization of the fast decoder.
struct DiscardedTailOutput<'a, 'b>(&'a mut InflateOutput<'b>);

impl FastDecodeOutput for DiscardedTailOutput<'_, '_> {
    #[inline]
    fn push(&mut self, byte: u8) {
        self.0.writer.push(byte);
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.0.writer.remaining()
    }

    #[inline]
    fn copy_back_reference(
        &mut self,
        state: &State<'_>,
        dist: usize,
        len: usize,
    ) -> Result<(), &'static str> {
        if dist <= self.0.len() {
            self.0.writer.copy_match_discarding_tail::<16>(dist, len);
            return Ok(());
        }
        copy_fast_match_from_history(self.0, state, dist, len)
    }
}

#[inline]
fn inflate_fast_output(
    state: &mut State<'_>,
    reader: &mut BitReader<'_>,
    output: &mut InflateOutput<'_>,
) {
    if output.discards_tail {
        inflate_fast_help_impl::<true, _>(state, reader, &mut DiscardedTailOutput(output));
    } else {
        inflate_fast_help_impl::<true, _>(state, reader, output);
    }
}

/// The ordinary fast decoder usually finds the whole reference in the output
/// produced during this call. Keep history reconstruction and invalid-distance
/// handling out of that common in-output match-copy path.
#[cold]
#[inline(never)]
fn copy_fast_match_from_history(
    output: &mut InflateOutput<'_>,
    state: &State<'_>,
    dist: usize,
    mut len: usize,
) -> Result<(), &'static str> {
    let written = output.len();
    debug_assert!(dist > written);
    let window_size = state.window.size();

    if dist - written > state.window.have() {
        if state.flags.contains(Flags::SANE) {
            return Err("invalid distance too far back\0");
        }
        // Missing prehistory is materialized as zero bytes only for the
        // permissive inflateUndermine mode, never read from uninitialized
        // memory. Fast inflate has space for the full DEFLATE match.
        let mut remaining = len;
        while remaining != 0 {
            copy_match_bytes(&state.window, false, dist, &mut remaining, output)?;
        }
        return Ok(());
    }

    let mut op = dist - written;
    let mut from;

    let window_next = state.window.next();
    if window_next == 0 {
        from = window_size - op;
    } else if window_next >= op {
        from = window_next - op;
    } else {
        op -= window_next;
        from = window_size - op;
        if op < len {
            len -= op;
            output.extend_from_window(&state.window, from..from + op);
            from = 0;
            op = window_next;
        }
    }

    let copy = op.min(len);
    output.extend_from_window(&state.window, from..from + copy);
    if op < len {
        output.copy_match(dist, len - op);
    }
    Ok(())
}

#[cfg(any(test, feature = "__internal-api"))]
impl FastDecodeOutput for writer::BackWriter<'_> {
    #[inline]
    fn push(&mut self, byte: u8) {
        writer::BackWriter::push(self, byte);
    }

    #[inline]
    fn remaining(&self) -> usize {
        writer::BackWriter::remaining(self)
    }

    #[inline]
    fn copy_back_reference(
        &mut self,
        state: &State<'_>,
        distance: usize,
        length: usize,
    ) -> Result<(), &'static str> {
        self.copy_match(state.flags.contains(Flags::SANE), distance, length)
    }
}

/// Decode a complete distance code and copy its match before leaving the fast path.
#[inline]
fn decode_fast_distance<O: FastDecodeOutput>(
    state: &State,
    bit_reader: &mut BitReader<'_>,
    output: &mut O,
    dcode: &[Code],
    dmask: u16,
    len: u16,
) -> Result<(), &'static str> {
    let mut here = dcode[BitBuffer::lookup_index(bit_reader.hold(), dmask)];

    // The preceding fast literal/length read guarantees eight input bytes
    // for a refill, even when the distance needs its maximum extra bits.
    if bit_reader.bits_in_buffer() < MAX_BITS + MAX_DIST_EXTRA_BITS {
        debug_assert!(bit_reader.bytes_remaining() >= 8);
        bit_reader.refill();
    }

    loop {
        bit_reader.drop_bits(here.bits);
        let op = here.op;
        if op & 16 != 0 {
            let op = op & MAX_BITS;
            let dist = here.val + bit_reader.bits_u16(usize::from(op));
            if INFLATE_STRICT && usize::from(dist) > state.dmax {
                return Err("invalid distance too far back\0");
            }
            bit_reader.drop_bits(op);
            output.copy_back_reference(state, usize::from(dist), usize::from(len))?;
            return Ok(());
        }
        if op & 64 != 0 {
            return Err("invalid distance code\0");
        }
        // A second-level distance code is followed without advancing the
        // bit reader twice: the next loop iteration drops the entry width.
        here = dcode[usize::from(here.val + bit_reader.bits_u16(usize::from(op)))];
    }
}

/// The code-width checks are shared by both fast decoder lookup tables.
#[inline]
fn fast_huffman_masks(state: &State) -> Option<(u16, u16)> {
    Some((
        BitBuffer::huffman_mask(state.len_table.bits)?,
        BitBuffer::huffman_mask(state.dist_table.bits)?,
    ))
}

/// Continue the fast loop using a reserved iteration, or reserve a new group.
#[inline]
fn fast_iteration_continues<const COUNT_BUFFERED_INPUT: bool, O: FastDecodeOutput>(
    quota: &mut usize,
    reader: &BitReader<'_>,
    output: &O,
) -> bool {
    if *quota != 0 {
        *quota -= 1;
        return true;
    }
    // Logical whole bytes decrease by at most rounded-up bit consumption;
    // raw input decreases by at most both refills' combined advancement.
    // Reserve the entry minima in addition to every unchecked continuation.
    let (remaining, bytes_per_iteration) = if COUNT_BUFFERED_INPUT {
        (
            reader.bytes_remaining_including_buffer(),
            MAX_FAST_ITERATION_BYTES,
        )
    } else {
        (reader.bytes_remaining(), MAX_FAST_ITERATION_RAW_BYTES)
    };
    let left = output.remaining();
    if remaining < INFLATE_FAST_MIN_HAVE || left < INFLATE_FAST_MIN_LEFT {
        return false;
    }
    *quota = ((remaining - INFLATE_FAST_MIN_HAVE) / bytes_per_iteration)
        .min((left - INFLATE_FAST_MIN_LEFT) / INFLATE_FAST_MIN_LEFT);
    true
}

/// Fast literal/length/distance decoder.
///
/// Callers enter only when at least `INFLATE_FAST_MIN_HAVE` bytes and
/// `INFLATE_FAST_MIN_LEFT` output bytes are available. The helper retains those fast-path
/// invariants with assertions in the checked reader/output primitives rather than an unsafe
/// caller contract.
#[inline]
fn inflate_fast_help_impl<const COUNT_BUFFERED_INPUT: bool, O: FastDecodeOutput>(
    state: &mut State,
    reader: &mut BitReader<'_>,
    output: &mut O,
) {
    // Keep the hot input cursor and reservoir in one local value. This avoids
    // making every refill/lookup update the caller's borrowed cursor.
    let mut bit_reader = *reader;
    debug_assert!(bit_reader.bytes_remaining() >= 15);

    let lcode = state.len_table_ref();
    let dcode = state.dist_table_ref();

    // Validate table widths once per decoder invocation; retain bounded
    // u16 masks for the entire hot loop, avoiding per-symbol validation.
    let Some((lmask, dmask)) = fast_huffman_masks(state) else {
        state.mode = Mode::Bad;
        state.error_message = Some("invalid Huffman decode table width\0");
        return;
    };

    let mut bad = None;
    let mut quota = 0usize;

    if bit_reader.bits_in_buffer() < 10 {
        // The entry precondition already guarantees 15 unread input bytes.
        bit_reader.refill();
    }

    'outer: loop {
        // This condition is ensured above for the first iteration of the `outer` loop. For
        // subsequent iterations, the loop continuation condition is
        // `bit_reader.bytes_remaining_including_buffer() > 15`. And because the buffer
        // contributes at most 7 bytes to the result of bit_reader.bytes_remaining_including_buffer(),
        // that means that the slice contains at least 8 bytes.
        debug_assert!(
            bit_reader.bytes_remaining() >= 8
                && bit_reader.bytes_remaining_including_buffer() >= 15
        );

        debug_assert!(output.remaining() >= INFLATE_FAST_MIN_LEFT);
        let mut here = {
            let bits = bit_reader.bits_in_buffer();
            let hold = bit_reader.hold();

            // Safety: As described in the comments for the debug_assert at the start of
            // the `outer` loop, it is guaranteed that `bit_reader.bytes_remaining() >= 8` here,
            // which satisfies `refill`'s eight-byte requirement. And, because the total
            // number of bytes in `bit_reader`'s buffer plus its slice is at least 15, and
            // `refill` moves at most 7 bytes from the slice to the buffer, the slice will still
            // contain at least 8 bytes after this `refill` call.
            bit_reader.refill();
            // After the refill, there will be at least 8 bytes left in the bit_reader's slice.
            debug_assert!(bit_reader.bytes_remaining() >= 8);

            // in most cases, the read can be interleaved with the logic
            // based on benchmarks this matters in practice. wild.
            if bits as usize >= state.len_table.bits {
                lcode[BitBuffer::lookup_index(hold, lmask)]
            } else {
                lcode[BitBuffer::lookup_index(bit_reader.hold(), lmask)]
            }
        };

        if here.op == 0 {
            let Ok(literal) = u8::try_from(here.val) else {
                bad = Some("invalid literal/length code\0");
                state.mode = Mode::Bad;
                break 'outer;
            };
            output.push(literal);
            bit_reader.drop_bits(here.bits);
            here = lcode[BitBuffer::lookup_index(bit_reader.hold(), lmask)];

            if here.op == 0 {
                let Ok(literal) = u8::try_from(here.val) else {
                    bad = Some("invalid literal/length code\0");
                    state.mode = Mode::Bad;
                    break 'outer;
                };
                output.push(literal);
                bit_reader.drop_bits(here.bits);
                here = lcode[BitBuffer::lookup_index(bit_reader.hold(), lmask)];
            }
        }

        'dolen: loop {
            bit_reader.drop_bits(here.bits);
            let op = here.op;

            if op == 0 {
                let Ok(literal) = u8::try_from(here.val) else {
                    bad = Some("invalid literal/length code\0");
                    state.mode = Mode::Bad;
                    break 'outer;
                };
                output.push(literal);
            } else if op & 16 != 0 {
                let op = op & MAX_BITS;
                let len = here.val + bit_reader.bits_u16(usize::from(op));
                bit_reader.drop_bits(op);

                if let Err(msg) =
                    decode_fast_distance(state, &mut bit_reader, output, dcode, dmask, len)
                {
                    bad = Some(msg);
                    state.mode = Mode::Bad;
                    break 'outer;
                }
            } else if (op & 64) == 0 {
                // 2nd level length code
                here = lcode[usize::from(here.val + bit_reader.bits_u16(usize::from(op)))];
                continue 'dolen;
            } else if op & 32 != 0 {
                // end of block
                state.mode = Mode::Type;
                break 'outer;
            } else {
                bad = Some("invalid literal/length code\0");
                state.mode = Mode::Bad;
                break 'outer;
            }

            break 'dolen;
        }

        if fast_iteration_continues::<COUNT_BUFFERED_INPUT, _>(&mut quota, &bit_reader, output) {
            continue;
        }

        break 'outer;
    }

    // return unused bytes (on entry, bits < 8, so in won't go too far back)
    bit_reader.return_unused_bytes();
    *reader = bit_reader;

    if let Some(error_message) = bad {
        debug_assert!(matches!(state.mode, Mode::Bad));
        state.bad(error_message);
    }
}

#[cfg(any(test, feature = "__internal-api"))]
pub fn prime(stream: &mut InflateStream, bits: i32, value: i32) -> ReturnCode {
    if bits < 0 {
        stream.state.bit_buffer.init_bits();
    } else if bits != 0 {
        let Ok(width) = u8::try_from(bits) else {
            return ReturnCode::StreamError;
        };
        if width > 16
            || usize::from(stream.state.bit_buffer.bits_in_buffer()) + usize::from(width) > 32
        {
            return ReturnCode::StreamError;
        }
        // Preserve the signed C argument's bit pattern before extending it
        // to the unsigned bit-reservoir representation.
        stream
            .state
            .bit_buffer
            .prime(width, u64::from(value.cast_unsigned()));
    }

    ReturnCode::Ok
}

// Future changes to Inflate State alignment must remain compatible with the
// common typed allocation unit used for both regular and callback modes.
const _: () = assert!(core::mem::align_of::<State<'static>>() <= ALLOCATION_BLOCK_BYTES);

struct InflateAllocOffsets {
    total_size: usize,
    window_pos: Option<usize>,
}

impl InflateAllocOffsets {
    const ALIGN_SIZE: usize = ALLOCATION_BLOCK_BYTES;

    fn with_window() -> Self {
        Self::new(true)
    }

    #[cfg(any(test, feature = "__internal-api"))]
    fn state_only() -> Self {
        Self::new(false)
    }

    fn new(with_window: bool) -> Self {
        use core::mem::size_of;

        // State occupies byte offset zero of the typed aligned allocation.
        // The optional history window follows at the next aligned offset.
        let mut curr_size = size_of::<State>();

        let window_pos = with_window.then(|| {
            let pos = curr_size.next_multiple_of(Self::ALIGN_SIZE);
            curr_size = pos + (1 << MAX_WBITS);
            pos
        });

        // Typed storage supplies the required alignment; reserve no leading slack.
        let total_size = curr_size.next_multiple_of(Self::ALIGN_SIZE);

        Self {
            total_size,
            window_pos,
        }
    }

    /// Allocate typed, cache-line-aligned storage using the common allocator.
    /// Custom C allocators are aligned within the allocator itself.
    fn allocate_storage(&self, alloc: &Allocator<'_>) -> Option<NonNull<AlignedAllocationBlock>> {
        alloc.allocate_slice_raw::<AlignedAllocationBlock>(self.total_size / Self::ALIGN_SIZE)
    }

    /// Allocate and place one inflate state using this layout.
    ///
    /// For the ordinary layout this also creates the owned history window. For the
    /// state-only layout (used by `inflateBack`) any caller-owned back window already stored in
    /// `state` is preserved. Raw alignment, placement, and allocation metadata stay confined here.
    fn allocate_state<'a>(
        &self,
        alloc: &Allocator<'a>,
        mut state: State<'a>,
    ) -> Option<NonNull<State<'a>>> {
        let allocation_start = self.allocate_storage(alloc)?;

        if let Some(window_pos) = self.window_pos {
            // SAFETY: `window_pos` is computed inside this allocation and leaves enough room for
            // the complete regular history window. The backing bytes begin uninitialized; Window
            // exposes only history proven initialized by `extend`.
            let window_allocation =
                unsafe { allocation_start.as_ptr().cast::<u8>().add(window_pos) };
            // SAFETY: allocation layout reserves 1 << MAX_WBITS writable bytes
            // at window_pos; Window never exposes uninitialized history.
            state.window = unsafe { Window::from_raw_parts(window_allocation, 1 << MAX_WBITS) };
        }

        state.allocation_start = allocation_start.as_ptr();
        state.total_allocation_size = self.total_size;

        let state_ptr = allocation_start.cast::<State<'a>>();
        // SAFETY: this fresh typed allocation starts at a valid State-aligned
        // address and has room for the full State. No State has been placed here.
        unsafe { state_ptr.as_ptr().write(state) };
        Some(state_ptr)
    }

    /// Snapshot a live regular inflate state into independent state + window storage.
    #[cfg(any(test, feature = "__internal-api"))]
    fn clone_state<'a>(
        &self,
        alloc: &Allocator<'a>,
        source: &State<'a>,
    ) -> Result<NonNull<State<'a>>, ReturnCode> {
        // The clone below reads the source history through a raw allocation-backed view.
        // Reject inconsistent state before acquiring destination storage or copying bytes.
        let window_pos = self.window_pos.ok_or(ReturnCode::StreamError)?;
        if source.kind != CodecKind::Inflate
            || source.total_allocation_size != self.total_size
            || !source.back_window.is_empty()
            || source.window.capacity() != 1 << MAX_WBITS
        {
            return Err(ReturnCode::StreamError);
        }

        let allocation_start = self.allocate_storage(alloc).ok_or(ReturnCode::MemError)?;
        // SAFETY: the ordinary layout reserves exactly the source window backing length at
        // `window_pos`, and the fresh destination allocation cannot overlap the source.
        let window_allocation = unsafe { allocation_start.as_ptr().cast::<u8>().add(window_pos) };
        // SAFETY: the independent destination allocation has sufficient
        // window capacity; clone_to copies only initialized history bytes.
        let window = unsafe { source.window.clone_to(window_allocation) };

        let state = source.clone_rebound(window, allocation_start.as_ptr(), self.total_size);

        let state_ptr = allocation_start.cast::<State<'a>>();
        // SAFETY: this fresh typed allocation starts at a valid State-aligned
        // address and has room for the full State. No State has been placed here.
        unsafe { state_ptr.as_ptr().write(state) };
        Ok(state_ptr)
    }
}

/// Configuration for decompresssion.
///
/// Used with [`decompress_slice`].
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct InflateConfig {
    pub window_bits: i32,
}

impl Default for InflateConfig {
    fn default() -> Self {
        Self {
            window_bits: DEF_WBITS,
        }
    }
}

/// Validated DEFLATE window selection, including the zlib wrapper mode.
/// Four wrapper modes exist: raw (0), zlib (5), gzip (6),
/// and zlib/gzip autodetection (7). The gzip and autodetect flag forms
/// each encode their window size in the low four bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InflateWindowSelection {
    wrap: u8,
    wbits: u8,
}

fn parse_inflate_window_bits(bits: i32) -> Option<InflateWindowSelection> {
    let (wrap, width) = match bits {
        -15..=-8 => (0, -bits),
        0 | 8..=15 => (5, bits),
        24..=31 => (6, bits - 16),
        // 32 is zlib's autodetect form with window size inferred from the header.
        32 | 40..=47 => (7, bits - 32),
        _ => return None,
    };
    Some(InflateWindowSelection {
        wrap,
        wbits: u8::try_from(width).ok()?,
    })
}

/// Initialize the raw ABI decompression stream.
///
/// # Safety
/// The stream must not own an unreleased codec state. Any supplied allocator
/// callbacks and context must satisfy [`Allocator::from_callbacks`] until the
/// resulting state and its copies have been released.
#[cfg_attr(
    feature = "__internal-api",
    doc = r"
Raw stream initialization requires an unsafe caller:

```compile_fail,E0133
use zlib_rs::{c_api::z_stream, inflate::{self, InflateConfig}};
let mut raw = z_stream::default();
let _ = inflate::init(&mut raw, InflateConfig::default());
```
"
)]
pub unsafe fn init(stream: &mut z_stream, config: InflateConfig) -> ReturnCode {
    stream.msg = core::ptr::null_mut();

    // Reject invalid formats before selecting allocators or allocating state.
    if parse_inflate_window_bits(config.window_bits).is_none() {
        return ReturnCode::StreamError;
    }

    // SAFETY: the initialization caller guarantees the raw callback contract.
    let Some(alloc) = (unsafe { stream.resolve_allocator() }) else {
        return ReturnCode::StreamError;
    };

    let state = State::new(CodecKind::Inflate);
    let allocs = InflateAllocOffsets::with_window();
    let Some(state_allocation) = allocs.allocate_state(&alloc, state) else {
        return ReturnCode::MemError;
    };
    stream.state = state_allocation.as_ptr().cast::<internal_state>();

    // SAFETY: `allocate_state` initialized a regular `State` behind the ABI state pointer.
    let Some(typed) = (unsafe { InflateStream::from_stream_mut(stream) }) else {
        return ReturnCode::StreamError;
    };
    let ret = reset_with_config(typed, config);
    if ret != ReturnCode::Ok {
        // SAFETY: the typed borrow has ended, and this fresh C shell owns
        // the allocation above. Detach and release on a failed reset.
        let _ = unsafe { end_abi(stream) };
    }
    ret
}

pub fn reset_with_config(stream: &mut InflateStream, config: InflateConfig) -> ReturnCode {
    let Some(window) = parse_inflate_window_bits(config.window_bits) else {
        return ReturnCode::StreamError;
    };

    // Do not mutate either field until both the wrapper kind and its
    // encoded history-window width have been fully validated.
    stream.state.wrap = window.wrap;
    stream.state.wbits = window.wbits;
    let size = if window.wbits == 0 {
        1 << MAX_WBITS
    } else {
        1 << window.wbits
    };
    stream.state.window.set_size(size);

    reset(stream)
}

pub fn reset(stream: &mut InflateStream) -> ReturnCode {
    // reset the state of the window
    stream.state.window.clear();

    stream.state.error_message = None;

    reset_keep(stream)
}

pub fn reset_keep(stream: &mut InflateStream) -> ReturnCode {
    stream.total_in = 0;
    stream.total_out = 0;
    stream.msg = core::ptr::null_mut();
    let state = &mut *stream.state;
    if state.wrap != 0 {
        // to support ill-conceived Java test suite
        stream.adler = (state.wrap & 1).into();
    }
    state.reset_decode();
    ReturnCode::Ok
}

impl State<'_> {
    /// Reset payload and wrapper decoding without changing the bound history.
    fn reset_decode(&mut self) {
        self.total = 0;
        self.mode = Mode::Head;
        self.checksum = crate::ADLER32_INITIAL_VALUE;
        self.flags.update(Flags::IS_LAST_BLOCK, false);
        self.flags.update(Flags::HAVE_DICT, false);
        self.flags.update(Flags::SANE, true);
        self.gzip_flags = -1;
        self.gzip_extra_len = 0;
        self.dmax = 32768;
        self.head = None;
        self.bit_buffer = BitBuffer::default();
        self.next = 0;
        self.len_table = Table::default();
        self.dist_table = Table::default();
        self.back = usize::MAX;
    }
}

#[must_use = "The count describes the current decode table."]
#[cfg(feature = "__internal-api")]
pub fn codes_used(stream: &InflateStream) -> usize {
    stream.state.next
}

/// Bind a caller-owned input span; null-and-empty is a valid C representation.
///
/// # Safety
/// A nonnull pointer with a nonzero length must remain readable for the
/// returned borrow, whose lifetime belongs to the caller.
const unsafe fn caller_input<'a>(
    pointer: *const u8,
    available: crate::c_api::uInt,
) -> Option<&'a [u8]> {
    if available == 0 {
        return Some(&[]);
    }
    if pointer.is_null() {
        return None;
    }
    // SAFETY: the caller supplies readable input of the advertised length.
    Some(unsafe { core::slice::from_raw_parts(pointer, available as usize) })
}

/// Bind one zlib ABI input/output pair and run ordinary inflate.
///
/// # Safety
/// Any non-null input span must be readable for `avail_in` bytes and any non-null output span must
/// be writable for `avail_out` bytes. Overlapping input/output, shell or codec allocation
/// ranges and unrepresentable extents are rejected before accessing the buffers. Registered
/// header storage must remain disjoint. Null input with zero length is valid; null output
/// is rejected before it is dereferenced.
pub unsafe fn inflate(stream: &mut InflateStream, flush: InflateFlush) -> ReturnCode {
    // SAFETY: inflate requires all four cursor fields to be initialized.
    let (next_in, avail_in, next_out, avail_out) = unsafe {
        (
            stream.next_in.assume_init(),
            stream.avail_in.assume_init(),
            stream.next_out.assume_init(),
            stream.avail_out.assume_init(),
        )
    };
    if next_out.is_null()
        || !crate::abi_span::stream_buffers_disjoint(
            core::ptr::from_ref(stream),
            stream.state.allocation_start.cast(),
            stream.state.total_allocation_size,
            (next_in, avail_in as usize),
            (next_out, avail_out as usize),
        )
    {
        return ReturnCode::StreamError;
    }
    // SAFETY: the public inflate contract guarantees a live readable input span.
    let Some(input) = (unsafe { caller_input(next_in, avail_in) }) else {
        return ReturnCode::StreamError;
    };
    // SAFETY: the public inflate contract guarantees a live writable output span.
    let output = unsafe { InflateOutput::new_uninit(next_out.cast(), avail_out as usize) };

    inflate_bound_io(stream, next_in, input, output, flush)
}

/// Safe per-call inflate core after the caller's raw input/output spans have been bound to typed
/// cursors. No raw caller buffer is dereferenced or materialized below this boundary.
fn inflate_bound_io(
    stream: &mut InflateStream,
    mut next_in: *mut u8,
    input: &[u8],
    mut output: InflateOutput<'_>,
    flush: InflateFlush,
) -> ReturnCode {
    let initial_avail_in = input.len();
    let Ok(mut avail_in) = u32::try_from(initial_avail_in) else {
        return ReturnCode::StreamError;
    };
    let state = &mut *stream.state;

    // skip check
    if matches!(state.mode, Mode::Type) {
        state.mode = Mode::TypeDo;
    }

    let mut bit_reader = BitReader::from_buffer(state.bit_buffer, input);
    let err = state.dispatch(&mut bit_reader, &mut output, flush);

    let in_read = initial_avail_in - bit_reader.bytes_remaining();
    let out_written = output.written_since_accounted();
    // The shared ABI cursor preserves null input on zero consumption and wraps C totals.
    advance_abi_bytes(&mut next_in, &mut avail_in, &mut stream.total_in, in_read);
    stream.next_in.write(next_in);
    stream.avail_in.write(avail_in);
    state.total = state.total.wrapping_add(out_written);
    stream.total_out = state.total as _;

    state.bit_buffer = bit_reader.into_buffer();

    // The output cursor was constructed from a C uInt count. Preserve that range
    // even if a future internal caller supplies a larger independent cursor.
    let Ok(remaining) = u32::try_from(output.remaining()) else {
        return ReturnCode::StreamError;
    };
    stream.avail_out.write(remaining);
    stream.next_out.write(output.next_out().cast::<u8>());

    stream.adler = z_checksum::from(state.checksum);

    let valid_mode = match state.mode {
        Mode::Bad => false,
        #[cfg(any(test, feature = "__internal-api"))]
        Mode::Sync => false,
        _ => true,
    };
    let must_update_window = state.window.size() != 0
        || (out_written != 0
            && valid_mode
            && (!matches!(state.mode, Mode::Check | Mode::Length)
                || !matches!(flush, InflateFlush::Finish)));

    let update_checksum =
        state.wrap & 4 != 0 && !cfg!(feature = "__internal-fuzz-disable-checksum");

    if must_update_window {
        state.window.extend(
            &output.filled()[..out_written],
            state.gzip_flags,
            update_checksum,
            &mut state.checksum,
            &mut state.crc_fold,
        );
    }

    if let Some(msg) = state.error_message {
        assert!(msg.ends_with('\0'));
        stream.msg = msg.as_ptr().cast_mut().cast::<core::ffi::c_char>();
    }

    stream.data_type = state.decoding_state();

    if ((in_read == 0 && out_written == 0) || flush == InflateFlush::Finish)
        && err == ReturnCode::Ok
    {
        ReturnCode::BufError
    } else {
        err
    }
}

#[cfg(any(test, feature = "__internal-api"))]
const fn syncsearch(mut got: usize, buf: &[u8]) -> (usize, usize) {
    let len = buf.len();
    let mut next = 0;

    while next < len && got < 4 {
        if buf[next] == if got < 2 { 0 } else { 0xff } {
            got += 1;
        } else if buf[next] != 0 {
            got = 0;
        } else {
            got = 4 - got;
        }
        next += 1;
    }

    (got, next)
}

/// Find a recoverable full-flush marker in the caller's raw input.
///
/// # Safety
/// Both input cursor fields must be initialized. If `avail_in` is nonzero,
/// `next_in` must point to that many readable bytes.
/// Buffers may be replaced between calls.
#[cfg(any(test, feature = "__internal-api"))]
pub unsafe fn sync(stream: &mut InflateStream) -> ReturnCode {
    // SAFETY: the caller supplies initialized cursor fields and a live readable input span.
    let (mut next_in, mut avail_in) =
        unsafe { (stream.next_in.assume_init(), stream.avail_in.assume_init()) };
    if !crate::abi_span::stream_buffers_disjoint(
        core::ptr::from_ref(stream),
        stream.state.allocation_start.cast(),
        stream.state.total_allocation_size,
        (next_in, avail_in as usize),
        (core::ptr::null_mut(), 0),
    ) {
        return ReturnCode::StreamError;
    }
    let state = &mut *stream.state;
    // SAFETY: the caller supplies a readable span of the advertised length.
    let Some(input) = (unsafe { caller_input(next_in, avail_in) }) else {
        return ReturnCode::StreamError;
    };
    if input.is_empty() && state.bit_buffer.bits_in_buffer() < 8 {
        return ReturnCode::BufError;
    }
    /* if first time, start search in bit buffer */
    if !matches!(state.mode, Mode::Sync) {
        state.mode = Mode::Sync;

        let (buf, len) = state.bit_buffer.start_sync_search();

        (state.have, _) = syncsearch(0, &buf[..len]);
    }

    let len;
    (state.have, len) = syncsearch(state.have, input);
    advance_abi_bytes(&mut next_in, &mut avail_in, &mut stream.total_in, len);
    stream.next_in.write(next_in);
    stream.avail_in.write(avail_in);

    /* return no joy or set up to restart inflate() on a new block */
    if state.have != 4 {
        return ReturnCode::DataError;
    }

    if state.gzip_flags == -1 {
        state.wrap = 0; /* if no header yet, treat as raw */
    } else {
        state.wrap &= !4; /* no point in computing a check value now */
    }

    let flags = state.gzip_flags;
    // The next inflate call reconstructs total_out from this full-width count.
    // reset() clears it, so preserve it alongside the public ABI counters.
    let total = state.total;
    let total_in = stream.total_in;
    let total_out = stream.total_out;

    reset(stream);

    stream.total_in = total_in;
    stream.total_out = total_out;
    stream.state.total = total;

    stream.state.gzip_flags = flags;
    stream.state.mode = Mode::Type;

    ReturnCode::Ok
}

/*
  Returns true if inflate is currently at the end of a block generated by
  Z_SYNC_FLUSH or Z_FULL_FLUSH. This function is used by one PPP
  implementation to provide an additional safety check. PPP uses
  Z_SYNC_FLUSH but removes the length bytes of the resulting empty stored
  block. When decompressing, PPP checks that at the end of input packet,
  inflate is waiting for these length bytes.
*/
#[must_use = "The boolean reports whether the decoder is at a synchronization point."]
#[cfg(feature = "__internal-api")]
pub fn sync_point(stream: &InflateStream) -> bool {
    matches!(stream.state.mode, Mode::Stored) && stream.state.bit_buffer.bits_in_buffer() == 0
}

#[cfg(any(test, feature = "__internal-api"))]
pub fn copy<'a>(
    dest: &mut MaybeUninit<InflateStream<'a>>,
    source: &InflateStream<'a>,
) -> ReturnCode {
    if source.state.kind != CodecKind::Inflate {
        return ReturnCode::StreamError;
    }

    // `inflateCopy` snapshots decoder state; zlib does not require live input/output pointers.
    // The allocation helper keeps the transient duplicated raw window handle private and returns
    // only after the copied state owns independent window storage.
    let allocs = InflateAllocOffsets::with_window();
    let copy = match allocs.clone_state(&source.alloc, &source.state) {
        Ok(copy) => copy,
        Err(code) => return code,
    };

    // Build the destination ABI shell explicitly around the cloned state allocation.
    dest.write(InflateStream {
        next_in: source.next_in,
        avail_in: source.avail_in,
        total_in: source.total_in,
        next_out: source.next_out,
        avail_out: source.avail_out,
        total_out: source.total_out,
        msg: source.msg,
        // SAFETY: `clone_state` returns a live initialized `State` in an allocation owned by this
        // destination stream.
        state: unsafe { StatePtr::new(copy) },
        alloc: source.alloc,
        data_type: source.data_type,
        adler: source.adler,
        reserved: source.reserved,
    });

    ReturnCode::Ok
}

#[cfg(feature = "__internal-api")]
pub fn undermine(stream: &mut InflateStream, subvert: i32) -> ReturnCode {
    stream.state.flags.update(Flags::SANE, subvert == 0);

    ReturnCode::Ok
}

/// Configures whether the checksum is calculated and checked.
#[cfg(feature = "__internal-api")]
pub fn validate(stream: &mut InflateStream, check: bool) -> ReturnCode {
    if check && stream.state.wrap != 0 {
        stream.state.wrap |= 0b100;
    } else {
        stream.state.wrap &= !0b100;
    }

    ReturnCode::Ok
}

#[must_use = "The returned mark describes the current inflate position."]
#[cfg(feature = "__internal-api")]
pub fn mark(stream: &InflateStream) -> c_long {
    // inflateMark inspects only the initialized state machine. The caller may
    // legitimately detach or replace input/output buffers between inflate calls.
    let state = &*stream.state;

    let length = match state.mode {
        Mode::CopyBlock => state.length,
        Mode::Match => state.was - state.length,
        _ => 0,
    };

    // The high part is a count of bits back, with usize::MAX representing -1
    // before the first block. Valid code lengths and stored-block lengths fit
    // in the low 16 bits, regardless of the platform's C long width.
    let back = if state.back == usize::MAX {
        -1
    } else {
        let Ok(back) = c_long::try_from(state.back) else {
            return -65_536;
        };
        back
    };
    let Ok(length) = c_long::try_from(length) else {
        return -65_536;
    };
    back.wrapping_shl(16).wrapping_add(length)
}

pub fn set_dictionary(stream: &mut InflateStream, dictionary: &[u8]) -> ReturnCode {
    if stream.state.wrap != 0 && !matches!(stream.state.mode, Mode::Dict) {
        return ReturnCode::StreamError;
    }

    // check for correct dictionary identifier
    if matches!(stream.state.mode, Mode::Dict) {
        let dictid = adler32(1, dictionary);

        if dictid != stream.state.checksum {
            return ReturnCode::DataError;
        }
    }

    let state = &mut *stream.state;
    state.window.extend(
        dictionary,
        state.gzip_flags,
        false,
        &mut state.checksum,
        &mut state.crc_fold,
    );

    state.flags.update(Flags::HAVE_DICT, true);

    ReturnCode::Ok
}

/// End a raw C inflater, detaching it before releasing its allocation.
/// # Safety
/// A non-null pointer must designate exclusively accessible C stream storage
/// with initialized library-owned fields and a null or live library-owned
/// state of any kind. No typed borrow or owned Rust stream may alias it.
pub unsafe fn end_abi(raw: *mut z_stream) -> ReturnCode {
    // SAFETY: the caller supplies the raw C shell contract; only ordinary
    // inflate state is accepted by the kind-specific ownership transfer.
    unsafe { end_abi_kind(raw, CodecKind::Inflate) }
}

/// End a raw callback inflater without releasing the caller's history window.
/// # Safety
/// Same raw C shell contract as [`end_abi`]; a live callback window must remain
/// valid until the operation completes.
#[cfg(any(test, feature = "__internal-api"))]
pub unsafe fn back_end_abi(raw: *mut z_stream) -> ReturnCode {
    // SAFETY: the caller supplies the raw C shell and callback-window contract.
    unsafe { end_abi_kind(raw, CodecKind::Back) }
}

/// # Safety
/// The caller must uphold `end_abi`'s raw shell contract and pass an inflate kind.
unsafe fn end_abi_kind(raw: *mut z_stream, kind: CodecKind) -> ReturnCode {
    // SAFETY: both inflate kinds use the verified InflateStream ABI layout.
    let Some(owner) = (unsafe { crate::c_api::take_abi_stream::<InflateStream<'_>>(raw, kind) })
    else {
        return ReturnCode::StreamError;
    };
    drop(owner);
    ReturnCode::Ok
}

/// # Safety
///
/// The caller must guarantee:
///
/// * A non-null `head` points to aligned, writable header storage. Only the three metadata
///   pointers and capacities corresponding to non-null pointers need initialization.
///   The header remains valid and exclusively writable while this stream or
///   any `inflateCopy` clone may still populate it. The caller must not access the destination
///   concurrently with such an inflate operation, and copied streams sharing it must not inflate
///   concurrently with each other.
///     - If `head.extra` is not NULL, it must be writable for at least `head.extra_max` bytes
///     - if `head.name` is not NULL, it must be writable for at least `head.name_max` bytes
///     - if `head.comment` is not NULL, it must be writable for at least `head.comm_max` bytes
/// * The header and nested destinations must be disjoint from the codec state and caller
///   input/output spans of every inflate call that writes into them. Nested destinations
///   must also be disjoint from the header itself and remain valid at their advertised capacities.
#[cfg(any(test, feature = "__internal-api"))]
pub unsafe fn get_header(stream: &mut InflateStream<'_>, head: *mut gz_header) -> ReturnCode {
    if (stream.state.wrap & 2) == 0 {
        return ReturnCode::StreamError;
    }

    stream.state.head = NonNull::new(head).map(|head| {
        // SAFETY: this function's contract establishes the header and nested-buffer invariants.
        let output = unsafe { GzipHeaderOutput::new(head) };
        output.set_done(0);
        output
    });
    ReturnCode::Ok
}

/// Return the sliding dictionary as at most two contiguous segments in logical input order.
///
/// Raw caller-buffer handling belongs to the C ABI layer; the inflate core exposes only checked
/// slices over the initialized circular window.
#[must_use = "The returned bytes describe the current history."]
#[cfg(any(test, feature = "__internal-api"))]
pub fn dictionary<'stream>(stream: &'stream InflateStream<'_>) -> (&'stream [u8], &'stream [u8]) {
    stream.state.window.dictionary_segments()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn end_and_assert_detached(raw: &mut z_stream) {
        // SAFETY: the fixture exclusively owns a live C shell.
        assert_eq!(unsafe { end_abi(raw) }, ReturnCode::Ok);
        assert!(raw.state.is_null());
    }

    /// # Safety
    /// The caller must keep window storage and callbacks alive until the stream ends.
    unsafe fn back_init(
        stream: &mut z_stream,
        config: InflateConfig,
        window: Window<'_>,
    ) -> ReturnCode {
        // SAFETY: the fixture caller guarantees the raw allocator contract.
        let alloc = unsafe { stream.resolve_allocator() };
        infback::back_init_window(
            stream,
            config,
            BackWindow::from_window_storage(window),
            alloc,
        )
    }
    use crate::allocate::{MisalignedAlloc, misaligned_alloc_callback, misaligned_free_callback};

    #[test]
    fn fast_decoder_rejects_invalid_table_width_before_consuming_input_or_output() {
        let input = [0xa5u8; 32];
        let mut output_bytes = [core::mem::MaybeUninit::<u8>::uninit(); 260];

        for (len_bits, dist_bits) in [(16, 5), (9, 16), (usize::MAX, 5)] {
            let mut state = State::new(CodecKind::Inflate);
            state.len_table = Table {
                codes: Codes::Fixed,
                bits: len_bits,
            };
            state.dist_table = Table {
                codes: Codes::Fixed,
                bits: dist_bits,
            };
            let mut reader = BitReader::from_buffer(BitBuffer::default(), &input);
            // SAFETY: the stack array is writable for exactly its declared length;
            // InflateOutput tracks the initialized prefix and no other borrow exists.
            let mut output = unsafe {
                InflateOutput::new_uninit(output_bytes.as_mut_ptr().cast(), output_bytes.len())
            };

            inflate_fast_help_impl::<true, _>(&mut state, &mut reader, &mut output);

            assert!(matches!(state.mode, Mode::Bad));
            assert_eq!(
                state.error_message,
                Some("invalid Huffman decode table width\0")
            );
            assert_eq!(reader.bytes_remaining(), input.len());
            assert_eq!(reader.bits_in_buffer(), 0);
            assert_eq!(output.len(), 0);
        }
    }

    #[test]
    fn fast_decoder_rejects_invalid_literal_in_each_decode_branch() {
        let mut output_storage = [core::mem::MaybeUninit::<u8>::uninit(); 260];

        // First literal, second consecutive literal, and an indirect literal
        // reached through a subtable all must reject out-of-byte-range values.
        for (case, invalid_literal) in [(0, 256), (0, u16::MAX), (1, 256), (2, u16::MAX)] {
            let mut state = State::new(CodecKind::Inflate);
            state.len_table = Table {
                codes: Codes::Len,
                bits: 1,
            };
            state.dist_table = Table {
                codes: Codes::Fixed,
                bits: 5,
            };
            let invalid = Code {
                op: 0,
                bits: 1,
                val: invalid_literal,
            };
            let mut input = [0u8; 32];
            state.len_codes[..4].fill(invalid);
            match case {
                0 => {}
                1 => {
                    // First symbol is a literal 'A'; second is invalid.
                    state.len_codes[0].val = u16::from(b'A');
                    input[0] = 0b10;
                }
                2 => {
                    // First lookup redirects to a subtable containing the
                    // invalid literal rather than a normal primary leaf.
                    state.len_codes[0] = Code {
                        op: 1,
                        bits: 1,
                        val: 2,
                    };
                }
                _ => unreachable!("the test defines only three lookup scenarios"),
            }

            let mut reader = BitReader::from_buffer(BitBuffer::default(), &input);
            // SAFETY: the stack array is exclusively writable for 260 bytes;
            // the output cursor tracks initialized bytes in its prefix.
            let mut output = unsafe {
                InflateOutput::new_uninit(output_storage.as_mut_ptr().cast(), output_storage.len())
            };

            inflate_fast_help_impl::<true, _>(&mut state, &mut reader, &mut output);

            assert!(matches!(state.mode, Mode::Bad));
            assert_eq!(state.error_message, Some("invalid literal/length code\0"));
            assert_eq!(output.len(), usize::from(case == 1));
        }
    }

    #[test]
    fn slow_huffman_lookup_retains_prefix_on_partial_subtable_input() -> Result<(), ReturnCode> {
        let invalid = Code {
            op: 64,
            bits: 1,
            val: 0,
        };
        let mut table = [invalid; 4];
        table[0] = Code {
            op: 1,
            bits: 1,
            val: 2,
        };
        table[2] = Code {
            op: 16,
            bits: 8,
            val: 1,
        };

        let mut first = BitReader::from_buffer(BitBuffer::default(), &[0]);
        assert_eq!(
            decode_huffman_code::<false>(&mut first, &table, 1).err(),
            Some(ReturnCode::Ok)
        );
        assert_eq!(first.bits_in_buffer(), 8);
        assert_eq!(first.bytes_remaining(), 0);

        let next_byte = [0u8];
        let mut resumed = BitReader::from_buffer(first.into_buffer(), &next_byte);
        let decoded = decode_huffman_code::<false>(&mut resumed, &table, 1)?;
        assert_eq!(decoded.entry.val, 1);
        assert_eq!(decoded.bits, 9);
        assert_eq!(resumed.bits_in_buffer(), 7);
        assert_eq!(resumed.bytes_remaining(), 0);

        // In a literal/length alphabet, op=0 is a literal rather than
        // a subtable pointer; it must consume only the root code bits.
        let literals = [Code {
            op: 0,
            bits: 1,
            val: 255,
        }; 2];
        let literal_input = [0u8];
        let mut literal_reader = BitReader::from_buffer(BitBuffer::default(), &literal_input);
        let literal = decode_huffman_code::<true>(&mut literal_reader, &literals, 1)?;
        assert_eq!(literal.entry.val, 255);
        assert_eq!(literal.bits, 1);
        assert_eq!(literal_reader.bits_in_buffer(), 7);
        Ok(())
    }

    #[test]
    fn malformed_literal_value_cannot_truncate_to_a_byte() {
        let mut bytes = [0xa5u8; 4];
        // SAFETY: the stack array remains live, uniquely writable, and
        // the output cursor tracks the initialized prefix.
        let mut output = unsafe { InflateOutput::new_uninit(bytes.as_mut_ptr(), bytes.len()) };
        assert_eq!(
            emit_literal(&mut output, 256),
            Err("invalid literal/length code\0")
        );
        assert_eq!(output.len(), 0);
        assert_eq!(bytes, [0xa5; 4]);
        assert_eq!(emit_literal(&mut output, 255), Ok(true));
        assert_eq!(output.filled(), &[255]);
        assert_eq!(&bytes[1..], &[0xa5; 3]);
    }

    #[test]
    fn stored_payload_copy_preserves_all_chunk_boundaries_and_output_canaries() {
        for size in [0usize, 1, 3, 257, 65_535] {
            let source: Vec<u8> = (0u8..=250).cycle().take(size).collect();
            for chunk in [1usize, 2, 7, 53, 4096] {
                let mut state = State::new(CodecKind::Inflate);
                state.length = size;
                let mut copied = Vec::with_capacity(size);
                loop {
                    let count = (size - copied.len()).min(chunk);
                    let mut input = BitReader::from_buffer(
                        BitBuffer::default(),
                        &source[copied.len()..copied.len() + count],
                    );
                    let mut destination = vec![0xa5; chunk + 3];
                    let (step, written) = {
                        // SAFETY: destination is exclusively writable for chunk bytes,
                        // and the three canary bytes are outside the output span.
                        let mut output =
                            unsafe { InflateOutput::new_uninit(destination.as_mut_ptr(), chunk) };
                        let step = state.copy_stored_payload(&mut input, &mut output);
                        (step, output.filled().to_vec())
                    };
                    assert_eq!(input.bytes_remaining(), 0);
                    assert_eq!(written.len(), count);
                    assert_eq!(&destination[chunk..], &[0xa5; 3]);
                    copied.extend_from_slice(&written);
                    assert_eq!(state.length, size - copied.len());
                    if copied.len() == size {
                        assert!(matches!(step, Some(Mode::Type)));
                        break;
                    }
                    assert!(step.is_none());
                }
                assert_eq!(copied, source, "size={size} chunk={chunk}");
            }
        }
    }

    #[test]
    fn dynamic_table_header_requires_complete_bits_before_updating_counts() {
        let mut state = State::new(CodecKind::Inflate);
        state.nlen = 999;
        state.ndist = 999;
        state.ncode = 999;
        state.have = 42;

        let first_byte = [0u8];
        let mut first = BitReader::from_buffer(BitBuffer::default(), &first_byte);
        assert!(matches!(
            state.decode_dynamic_table_header(&mut first),
            Err(DispatchExit {
                mode: Mode::Table,
                code: ReturnCode::Ok
            })
        ));
        assert_eq!(
            (state.nlen, state.ndist, state.ncode, state.have),
            (999, 999, 999, 42)
        );

        let next_byte = [0u8];
        let mut resumed = BitReader::from_buffer(first.into_buffer(), &next_byte);
        assert!(matches!(
            state.decode_dynamic_table_header(&mut resumed),
            Ok(Mode::LenLens)
        ));
        assert_eq!(
            (state.nlen, state.ndist, state.ncode, state.have),
            (257, 1, 4, 0)
        );

        let invalid_header = [30u8, 0];
        let mut invalid = BitReader::from_buffer(BitBuffer::default(), &invalid_header);
        assert!(matches!(
            state.decode_dynamic_table_header(&mut invalid),
            Err(DispatchExit {
                mode: Mode::Bad,
                code: ReturnCode::DataError
            })
        ));
        assert_eq!(
            state.error_message,
            Some("too many length or distance symbols\0")
        );
    }

    #[test]
    fn wrapper_states_resume_incomplete_extra_name_and_comment_fields() {
        for (mode, flag, remaining, first, second) in [
            (Mode::Extra, 0x0400, 4usize, &b"ab"[..], &b"cd"[..]),
            (Mode::Name, 0x0800, 0, &b"header"[..], &b"\0"[..]),
            (Mode::Comment, 0x1000, 0, &b"comment"[..], &b"\0"[..]),
        ] {
            let mut state = State::new(CodecKind::Inflate);
            state.gzip_flags = flag;
            state.length = remaining;
            let mut first_reader = BitReader::from_buffer(BitBuffer::default(), first);
            assert!(
                matches!(
                    state.decode_wrapper_states(&mut first_reader, mode),
                    Ok(WrapperProgress::Paused(pending)) if core::mem::discriminant(&pending) == core::mem::discriminant(&mode)
                ),
                "incomplete field must retain its gzip header mode"
            );
            assert_eq!(first_reader.bytes_remaining(), 0);
            if remaining != 0 {
                assert_eq!(state.length, remaining - first.len());
            }

            let mut resumed = BitReader::from_buffer(first_reader.into_buffer(), second);
            assert!(matches!(
                state.decode_wrapper_states(&mut resumed, mode),
                Ok(WrapperProgress::Ready(Mode::Type))
            ));
            assert_eq!(resumed.bytes_remaining(), 0);
            assert_eq!(state.length, 0);
        }
    }

    #[test]
    fn dictionary_identifier_split_preserves_previous_checksum_until_complete() {
        let mut state = State::new(CodecKind::Inflate);
        state.checksum = 0xfeed_cafe;
        let first_bytes = [0x12, 0x34, 0x56];
        let mut first = BitReader::from_buffer(BitBuffer::default(), &first_bytes);
        assert!(matches!(
            state.decode_dictionary_id(&mut first),
            Err(DispatchExit {
                mode: Mode::DictId,
                code: ReturnCode::Ok
            })
        ));
        assert_eq!(state.checksum, 0xfeed_cafe);

        let last_byte = [0x78];
        let mut resumed = BitReader::from_buffer(first.into_buffer(), &last_byte);
        assert!(matches!(
            state.decode_dictionary_id(&mut resumed),
            Ok(Mode::Dict)
        ));
        assert_eq!(state.checksum, 0x1234_5678);
        assert_eq!(resumed.bits_in_buffer(), 0);
        assert_eq!(resumed.bytes_remaining(), 0);
    }

    #[test]
    fn gzip_size_trailer_handles_partial_input_mismatch_and_unchecked_mode() {
        let total = 0x1234_5678usize;
        let first_bytes = [0x78, 0x56];
        let second_bytes = [0x34, 0x12];
        let mut state = State::new(CodecKind::Inflate);
        state.wrap = 4;
        state.gzip_flags = 1;
        state.total = total;
        let mut first = BitReader::from_buffer(BitBuffer::default(), &first_bytes);
        assert!(matches!(
            state.decode_output_length(&mut first),
            Err(DispatchExit {
                mode: Mode::Length,
                code: ReturnCode::Ok
            })
        ));
        assert!(state.error_message.is_none());
        assert_eq!(first.bits_in_buffer(), 16);

        let mut resumed = BitReader::from_buffer(first.into_buffer(), &second_bytes);
        assert!(matches!(
            state.decode_output_length(&mut resumed),
            Ok(Mode::Done)
        ));
        assert_eq!(resumed.bits_in_buffer(), 0);
        assert_eq!(resumed.bytes_remaining(), 0);

        let corrupt = [0x79, 0x56, 0x34, 0x12];
        let mut invalid = BitReader::from_buffer(BitBuffer::default(), &corrupt);
        assert!(matches!(
            state.decode_output_length(&mut invalid),
            Err(DispatchExit {
                mode: Mode::Bad,
                code: ReturnCode::DataError
            })
        ));
        assert_eq!(state.error_message, Some("incorrect length check\0"));

        state.wrap = 1;
        state.error_message = None;
        let mut unchecked = BitReader::from_buffer(BitBuffer::default(), &corrupt);
        assert!(matches!(
            state.decode_output_length(&mut unchecked),
            Ok(Mode::Done)
        ));
        assert_eq!(unchecked.bits_in_buffer(), 0);
    }

    #[test]
    fn stored_block_length_matches_all_65536_wire_lengths() {
        for value in u16::MIN..=u16::MAX {
            let header = u32::from(value) | (u32::from(!value) << 16);
            assert_eq!(stored_block_length(header), Some(value));
            assert_eq!(stored_block_length(header ^ (1 << 16)), None);
            assert_eq!(stored_block_length(header ^ 1), None);
        }
    }

    #[test]
    fn trees_flush_resumes_stored_payload_after_length_header() {
        let input = [3, 0, 0xfc, 0xff, b'a', b'b', b'c'];
        let mut state = State::new(CodecKind::Inflate);
        state.mode = Mode::Stored;
        let mut reader = BitReader::from_buffer(BitBuffer::default(), &input);
        let mut destination = [0u8; 8];
        // SAFETY: destination is exclusively writable for its full stack allocation;
        // only its initialized prefix is observed before returning.
        let mut output =
            unsafe { InflateOutput::new_uninit(destination.as_mut_ptr(), destination.len()) };

        assert_eq!(
            state.dispatch(&mut reader, &mut output, InflateFlush::Trees),
            ReturnCode::Ok
        );
        assert!(matches!(state.mode, Mode::CopyBlock));
        assert_eq!(state.length, 3);
        assert_eq!(reader.as_slice(), b"abc");
        assert_eq!(output.len(), 0);

        assert_eq!(
            state.dispatch(&mut reader, &mut output, InflateFlush::NoFlush),
            ReturnCode::Ok
        );
        assert_eq!(output.filled(), b"abc");
        assert_eq!(state.length, 0);
    }

    #[test]
    fn trees_flush_stored_payload_resumes_through_stream_api() -> Result<(), &'static str> {
        // A final raw stored block containing abc, delivered in two input spans.
        let mut prefix = [0x01u8];
        let mut payload = [3, 0, 0xfc, 0xff, b'a', b'b', b'c'];
        let mut destination = [0xa5u8; 8];
        let mut raw = z_stream::default();
        assert_eq!(
            // SAFETY: this fresh stream uses live allocator callbacks.
            unsafe { init(&mut raw, InflateConfig { window_bits: -15 }) },
            ReturnCode::Ok
        );
        // SAFETY: init created an exclusively borrowed regular inflate state.
        let stream = unsafe { InflateStream::from_stream_mut(&raw mut raw) }
            .ok_or("raw inflate stream was not initialized")?;
        stream.next_out.write(destination.as_mut_ptr());
        stream.avail_out.write(8);

        stream.next_in.write(prefix.as_mut_ptr());
        stream.avail_in.write(1);
        // SAFETY: both input spans and output allocation stay live and disjoint.
        let status = unsafe { inflate(stream, InflateFlush::NoFlush) };
        assert_eq!(status, ReturnCode::Ok);
        assert!(matches!(stream.state.mode, Mode::Stored));
        assert_eq!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { stream.avail_in.assume_init() },
            0
        );

        stream.next_in.write(payload.as_mut_ptr());
        stream.avail_in.write(7);
        // SAFETY: payload and destination are live, disjoint, and lengths are exact.
        let status = unsafe { inflate(stream, InflateFlush::Trees) };
        assert_eq!(status, ReturnCode::Ok);
        assert!(matches!(stream.state.mode, Mode::CopyBlock));
        assert_eq!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { stream.avail_in.assume_init() },
            3
        );
        assert_eq!(stream.total_out, 0);

        // SAFETY: the ABI pointers now address the valid unconsumed payload suffix.
        let status = unsafe { inflate(stream, InflateFlush::NoFlush) };
        assert_eq!(status, ReturnCode::StreamEnd);
        assert_eq!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { stream.avail_in.assume_init() },
            0
        );
        assert_eq!(stream.total_out, 3);
        assert_eq!(&destination[..3], b"abc");
        assert_eq!(&destination[3..], &[0xa5; 5]);
        end_and_assert_detached(&mut raw);
        Ok(())
    }

    #[test]
    fn gzip_isize_uses_modulo_32_bit_wire_length() {
        assert_eq!(gzip_isize(0), 0);
        assert_eq!(gzip_isize(usize::from(u16::MAX)), u32::from(u16::MAX));
        #[cfg(target_pointer_width = "64")]
        {
            let over_4gib = u64::from(u32::MAX) + 4097;
            assert_eq!(usize::try_from(over_4gib).ok().map(gzip_isize), Some(4096));
        }
    }

    #[test]
    fn dynamic_code_length_runs_validate_without_partial_writes() -> Result<(), &'static str> {
        let mut state = State::new(CodecKind::Inflate);
        state.nlen = 257;
        state.ndist = 1;
        state.lens[0] = 7;
        state.have = 1;

        let previous = CodeLengthRepeat::from_symbol(16).ok_or("missing previous repeat")?;
        let short_zero = CodeLengthRepeat::from_symbol(17).ok_or("missing short zero repeat")?;
        let long_zero = CodeLengthRepeat::from_symbol(18).ok_or("missing long zero repeat")?;

        state.append_code_length_repeat(previous, 0)?;
        assert_eq!(&state.lens[..4], &[7, 7, 7, 7]);
        state.append_code_length_repeat(previous, 3)?;
        assert_eq!(&state.lens[4..10], &[7; 6]);

        state.append_code_length_repeat(short_zero, 7)?;
        assert_eq!(&state.lens[10..20], &[0; 10]);
        state.append_code_length_repeat(long_zero, 127)?;
        assert_eq!(&state.lens[20..158], &[0; 138]);
        assert_eq!(state.have, 158);

        // Both long and short repeats reject a run crossing the alphabet
        // boundary without changing the preceding decoded prefix or cursor.
        state.have = 257;
        state.lens[257] = 0xa5;
        assert_eq!(
            state.append_code_length_repeat(short_zero, 0),
            Err("invalid bit length repeat\0")
        );
        assert_eq!(
            state.append_code_length_repeat(long_zero, 0),
            Err("invalid bit length repeat\0")
        );
        assert_eq!(state.have, 257);
        assert_eq!(state.lens[257], 0xa5);

        state.have = 0;
        assert_eq!(
            state.append_code_length_repeat(previous, 0),
            Err("invalid bit length repeat\0")
        );
        assert_eq!(state.have, 0);
        assert!(CodeLengthRepeat::from_symbol(19).is_none());
        Ok(())
    }

    #[test]
    fn inflate_prime_keeps_signed_bit_patterns_and_rejects_overflow_without_mutation()
    -> Result<(), &'static str> {
        let mut raw = z_stream::default();
        assert_eq!(
            // SAFETY: this fresh stream uses live allocator callbacks.
            unsafe { init(&mut raw, InflateConfig::default()) },
            ReturnCode::Ok
        );
        // SAFETY: init succeeded and the state is exclusively borrowed for this test.
        let stream = unsafe { InflateStream::from_stream_mut(&raw mut raw) }
            .ok_or("freshly initialized inflate stream was not usable")?;

        for width in [17, 32, 256, i32::MAX] {
            let before = stream.state.bit_buffer;
            assert_eq!(prime(stream, width, -1), ReturnCode::StreamError);
            assert_eq!(stream.state.bit_buffer, before);
        }

        assert_eq!(prime(stream, 16, -1), ReturnCode::Ok);
        assert_eq!(stream.state.bit_buffer.hold(), 0xffff);
        assert_eq!(stream.state.bit_buffer.bits_in_buffer(), 16);

        assert_eq!(prime(stream, 16, i32::MIN), ReturnCode::Ok);
        assert_eq!(stream.state.bit_buffer.hold(), 0xffff);
        assert_eq!(stream.state.bit_buffer.bits_in_buffer(), 32);

        let before = stream.state.bit_buffer;
        assert_eq!(prime(stream, 1, 1), ReturnCode::StreamError);
        assert_eq!(stream.state.bit_buffer, before);
        assert_eq!(prime(stream, 0, 5), ReturnCode::Ok);
        assert_eq!(stream.state.bit_buffer, before);

        assert_eq!(prime(stream, -1, 0), ReturnCode::Ok);
        assert_eq!(stream.state.bit_buffer, BitBuffer::default());
        assert_eq!(prime(stream, 16, i32::MIN), ReturnCode::Ok);
        assert_eq!(stream.state.bit_buffer.hold(), 0);
        end_and_assert_detached(&mut raw);
        Ok(())
    }

    #[test]
    fn inflate_window_selection_accepts_only_complete_format_encodings() {
        for bits in -64..=100 {
            let expected = matches!(bits, -15..=-8 | 0 | 8..=15 | 24..=31 | 32 | 40..=47);
            assert_eq!(
                parse_inflate_window_bits(bits).is_some(),
                expected,
                "window bits {bits}",
            );

            if !expected {
                let mut raw = z_stream::default();
                // Rejection must leave the fresh stream unconfigured and
                // must not allocate a new state.
                let alloc_before = (raw.zalloc.is_some(), raw.zfree.is_some(), raw.opaque);
                assert_eq!(
                    // SAFETY: this fresh stream uses live allocator callbacks.
                    unsafe { init(&mut raw, InflateConfig { window_bits: bits }) },
                    ReturnCode::StreamError,
                );
                assert!(raw.state.is_null());
                assert_eq!(
                    (raw.zalloc.is_some(), raw.zfree.is_some(), raw.opaque),
                    alloc_before
                );
                assert!(matches!(
                    InflateStream::new(InflateConfig { window_bits: bits }),
                    Err(ReturnCode::StreamError)
                ));
            }
        }

        for (bits, wrap, wbits) in [
            (-15, 0, 15),
            (-8, 0, 8),
            (0, 5, 0),
            (8, 5, 8),
            (15, 5, 15),
            (24, 6, 8),
            (31, 6, 15),
            (32, 7, 0),
            (40, 7, 8),
            (47, 7, 15),
        ] {
            assert_eq!(
                parse_inflate_window_bits(bits),
                Some(InflateWindowSelection { wrap, wbits }),
            );
        }
        assert!(parse_inflate_window_bits(i32::MIN).is_none());
        assert!(parse_inflate_window_bits(i32::MAX).is_none());
    }

    #[test]
    fn inflate_init_reports_allocator_failure_without_exposing_state() {
        unsafe extern "C" fn reject(
            _context: *mut c_void,
            _count: core::ffi::c_uint,
            _size: core::ffi::c_uint,
        ) -> *mut c_void {
            core::ptr::null_mut()
        }
        unsafe extern "C" fn unused_free(_context: *mut c_void, _ptr: *mut c_void) {}

        let mut raw = z_stream {
            zalloc: Some(reject),
            zfree: Some(unused_free),
            ..z_stream::default()
        };

        assert_eq!(
            // SAFETY: this fresh stream uses live allocator callbacks.
            unsafe { init(&mut raw, InflateConfig::default()) },
            ReturnCode::MemError
        );
        assert!(raw.state.is_null());
        assert!(raw.msg.is_null());
    }

    #[test]
    fn successful_fallible_inflate_stream_construction_can_be_ended() -> Result<(), ReturnCode> {
        let stream = InflateStream::new(InflateConfig::default())?;
        drop(stream);
        Ok(())
    }

    #[test]
    fn owned_inflate_stream_releases_custom_allocation_exactly_once() -> Result<(), ReturnCode> {
        // Test unconditional Drop across misaligned custom allocations.
        // Misaligned callbacks also exercise the generic C allocator's
        // alignment-prefix path, not just its normal Rust allocator fast path.
        for remainder in [1usize, 31, 63] {
            let mut context = MisalignedAlloc {
                remainder,
                modulus: ALLOCATION_BLOCK_BYTES,
                fill: 0,
                allocations: 0,
                frees: 0,
                buffers: Vec::new(),
            };
            let raw = z_stream {
                zalloc: Some(misaligned_alloc_callback),
                zfree: Some(misaligned_free_callback),
                opaque: (&raw mut context).cast(),
                ..z_stream::default()
            };
            // SAFETY: the fixture keeps its allocator and context valid until release.
            let owned =
                unsafe { InflateStream::new_with_abi_stream(raw, InflateConfig::default()) }?;
            assert_eq!(context.allocations, 1);
            assert_eq!(context.frees, 0);
            assert_eq!(context.buffers.len(), 1);

            drop(owned);
            assert_eq!(context.frees, 1);
            assert_eq!(context.buffers, []);
        }
        Ok(())
    }

    #[test]
    fn invalid_inflate_reconfiguration_preserves_existing_state() -> Result<(), &'static str> {
        let mut raw = z_stream::default();
        assert_eq!(
            // SAFETY: this fresh stream uses live allocator callbacks.
            unsafe { init(&mut raw, InflateConfig::default()) },
            ReturnCode::Ok
        );
        // SAFETY: init succeeded and the state is exclusively borrowed for this test.
        let stream = unsafe { InflateStream::from_stream_mut(&raw mut raw) }
            .ok_or("freshly initialized inflate stream was not usable")?;
        let initial_wrap = stream.state.wrap;
        let initial_window_bits = stream.state.wbits;
        let initial_buffer = stream.state.bit_buffer;

        for window_bits in [
            -16,
            -7,
            -1,
            1,
            7,
            16,
            17,
            23,
            33,
            39,
            48,
            64,
            i32::MIN,
            i32::MAX,
        ] {
            assert_eq!(
                reset_with_config(stream, InflateConfig { window_bits }),
                ReturnCode::StreamError,
                "invalid window bits {window_bits}",
            );
            assert_eq!(stream.state.wrap, initial_wrap);
            assert_eq!(stream.state.wbits, initial_window_bits);
            assert_eq!(stream.state.bit_buffer, initial_buffer);
        }
        end_and_assert_detached(&mut raw);
        Ok(())
    }

    #[test]
    fn gzip_header_fields_clip_storage_but_consume_all_fragments() {
        let mut extra = [0xa5_u8; 6];
        let mut name = [0xa5_u8; 5];
        let mut comment = [0xa5_u8; 6];
        let mut header = gz_header {
            extra: extra.as_mut_ptr(),
            extra_len: 8,
            extra_max: 4,
            name: name.as_mut_ptr(),
            name_max: 3,
            comment: comment.as_mut_ptr(),
            comm_max: 4,
            ..gz_header::default()
        };

        // SAFETY: every nested pointer refers to its independent, uniquely
        // writable stack buffer, with capacities no larger than those buffers.
        let destination = unsafe { GzipHeaderOutput::new(NonNull::from(&mut header)) };
        assert_eq!(destination.write_extra(8, 8, b"abc"), Ok(()));
        assert_eq!(destination.write_extra(8, 5, b"defgh"), Ok(()));
        // Invalid fragment ordering and overlong fragments must leave the
        // already-written caller buffer untouched.
        assert_eq!(
            destination.write_extra(8, 9, b"x"),
            Err(ReturnCode::StreamError)
        );
        assert_eq!(
            destination.write_extra(8, 1, b"xy"),
            Err(ReturnCode::StreamError)
        );
        assert_eq!(extra, *b"abcd\xa5\xa5");
        assert_eq!(header.extra_len, 8);

        let mut checksum = crate::CRC32_INITIAL_VALUE;
        let mut stored = 0;
        let mut first = BitReader::from_buffer(BitBuffer::default(), b"abc");
        assert!(!consume_gzip_header_string(
            &mut first,
            Some(destination),
            GzipStringField::Name,
            &mut stored,
            &mut checksum,
            true,
        ));
        assert_eq!(first.as_slice(), []);
        assert_eq!(stored, 3);

        let mut second = BitReader::from_buffer(BitBuffer::default(), b"def\0trailing");
        assert!(consume_gzip_header_string(
            &mut second,
            Some(destination),
            GzipStringField::Name,
            &mut stored,
            &mut checksum,
            true,
        ));
        assert_eq!(second.as_slice(), b"trailing");
        assert_eq!(stored, 3);
        assert_eq!(name, *b"abc\xa5\xa5");
        assert_eq!(checksum, crc32(crate::CRC32_INITIAL_VALUE, b"abcdef\0"));

        stored = 0;
        let mut third = BitReader::from_buffer(BitBuffer::default(), b"you\0unused");
        assert!(consume_gzip_header_string(
            &mut third,
            Some(destination),
            GzipStringField::Comment,
            &mut stored,
            &mut checksum,
            false,
        ));
        assert_eq!(third.as_slice(), b"unused");
        assert_eq!(stored, 4);
        assert_eq!(comment, *b"you\0\xa5\xa5");
        assert_eq!(checksum, crc32(crate::CRC32_INITIAL_VALUE, b"abcdef\0"));

        // The same bounded write must handle a missing destination without
        // touching memory or losing the input cursor's progress.
        destination.clear_comment();
        let mut missing = BitReader::from_buffer(BitBuffer::default(), b"skip\0rest");
        stored = 0;
        assert!(consume_gzip_header_string(
            &mut missing,
            Some(destination),
            GzipStringField::Comment,
            &mut stored,
            &mut checksum,
            false,
        ));
        assert_eq!(stored, 0);
        assert_eq!(missing.as_slice(), b"rest");
    }

    #[test]
    fn non_strict_missing_history_is_initialized_as_zero_without_panic() -> Result<(), &'static str>
    {
        let mut output_bytes = [0xa5u8; 32];
        // SAFETY: the stack array is valid and uniquely writable for 32 bytes.
        let mut output = unsafe { InflateOutput::new_uninit(output_bytes.as_mut_ptr(), 32) };
        let window = Window::empty();
        let mut remaining = 10;
        assert_eq!(
            copy_match_bytes(&window, true, 3, &mut remaining, &mut output),
            Err("invalid distance too far back\0"),
        );
        assert_eq!(output.len(), 0);

        while remaining != 0 {
            copy_match_bytes(&window, false, 3, &mut remaining, &mut output)?;
        }
        assert_eq!(output.filled(), &[0; 10]);
        assert_eq!(&output_bytes[10..], &[0xa5; 22]);
        Ok(())
    }

    #[test]
    fn non_strict_missing_history_rejoins_initialized_window_and_output() -> Result<(), &'static str>
    {
        let mut window_storage = [0xa5u8; 8];
        let mut window = Window::from_initialized_slice(&mut window_storage);
        let mut checksum = 1;
        window.extend(
            &[10, 11, 12, 13],
            0,
            false,
            &mut checksum,
            &mut Crc32Fold::new(),
        );
        let mut output_bytes = [0xa5u8; 16];
        // SAFETY: the stack array is valid and uniquely writable for 16 bytes.
        let mut output = unsafe { InflateOutput::new_uninit(output_bytes.as_mut_ptr(), 16) };
        let mut remaining = 9;
        while remaining != 0 {
            copy_match_bytes(&window, false, 6, &mut remaining, &mut output)?;
        }
        assert_eq!(output.filled(), &[0, 0, 10, 11, 12, 13, 0, 0, 10]);
        assert_eq!(&output_bytes[9..], &[0xa5; 7]);
        Ok(())
    }

    #[test]
    fn uncompress2_reports_bytes_consumed_including_with_trailing_input() {
        let plain = b"input accounting must report bytes consumed, not bytes remaining";
        let mut storage = vec![0; crate::compress_bound(plain.len())];
        let (compressed, code) =
            crate::compress_slice(&mut storage, plain, crate::DeflateConfig::default());
        assert_eq!(code, ReturnCode::Ok);
        let compressed = compressed.to_vec();

        for trailing in [0, 3, 13] {
            let mut input = compressed.clone();
            input.extend(core::iter::repeat_n(0xa5, trailing));
            let mut storage = vec![MaybeUninit::<u8>::uninit(); plain.len()];
            let (consumed, decoded, code) =
                uncompress2(&mut storage, &input, InflateConfig::default());
            assert_eq!(code, ReturnCode::Ok);
            assert_eq!(decoded, plain);
            assert_eq!(consumed, compressed.len(), "trailing {trailing} bytes");
        }
    }

    #[test]
    fn whole_buffer_decode_matches_streaming_at_every_input_prefix() -> Result<(), ReturnCode> {
        // Independent zlib raw, zlib-wrapped and gzip fixtures.
        let expected: Vec<u8> = (0..512)
            .map(|i| u8::try_from(i * i % 37 + 65).unwrap_or_default())
            .collect();
        for (window_bits, input) in [
            (
                -15,
                &[
                    0x73, 0x74, 0x72, 0xf5, 0x0a, 0x8c, 0x4a, 0xf5, 0x8d, 0xf1, 0x88, 0xf6, 0x4e,
                    0x0a, 0xf3, 0x71, 0x49, 0x8e, 0x8f, 0x8d, 0x8d, 0x4f, 0x76, 0xf1, 0x09, 0x4b,
                    0xf2, 0x8e, 0xf6, 0x88, 0xf1, 0x4d, 0x8d, 0x0a, 0xf4, 0x72, 0x75, 0x72, 0x1c,
                    0x55, 0x34, 0x5c, 0x15, 0x01, 0x00,
                ][..],
            ),
            (
                15,
                &[
                    0x78, 0x9c, 0x73, 0x74, 0x72, 0xf5, 0x0a, 0x8c, 0x4a, 0xf5, 0x8d, 0xf1, 0x88,
                    0xf6, 0x4e, 0x0a, 0xf3, 0x71, 0x49, 0x8e, 0x8f, 0x8d, 0x8d, 0x4f, 0x76, 0xf1,
                    0x09, 0x4b, 0xf2, 0x8e, 0xf6, 0x88, 0xf1, 0x4d, 0x8d, 0x0a, 0xf4, 0x72, 0x75,
                    0x72, 0x1c, 0x55, 0x34, 0x5c, 0x15, 0x01, 0x00, 0x4b, 0xdf, 0xa6, 0x12,
                ][..],
            ),
            (
                31,
                &[
                    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x73, 0x74, 0x72,
                    0xf5, 0x0a, 0x8c, 0x4a, 0xf5, 0x8d, 0xf1, 0x88, 0xf6, 0x4e, 0x0a, 0xf3, 0x71,
                    0x49, 0x8e, 0x8f, 0x8d, 0x8d, 0x4f, 0x76, 0xf1, 0x09, 0x4b, 0xf2, 0x8e, 0xf6,
                    0x88, 0xf1, 0x4d, 0x8d, 0x0a, 0xf4, 0x72, 0x75, 0x72, 0x1c, 0x55, 0x34, 0x5c,
                    0x15, 0x01, 0x00, 0x49, 0x47, 0x14, 0xb7, 0x00, 0x02, 0x00, 0x00,
                ][..],
            ),
        ] {
            let config = InflateConfig { window_bits };
            for n in 0..=input.len() {
                for cap in [0, 1, 2, 7, 31, 259, 260, 511, 512, 528] {
                    let mut direct = vec![MaybeUninit::new(0xa5); cap + 16];
                    let mut streamed = vec![0xa5; cap.max(1) + 16];
                    let (consumed, decoded, code) =
                        uncompress2(&mut direct[..cap], &input[..n], config);
                    let mut stream = InflateStream::new(config)?;
                    stream.next_in.write(input.as_ptr().cast_mut());
                    stream
                        .avail_in
                        .write(u32::try_from(n).map_err(|_| ReturnCode::StreamError)?);
                    stream.next_out.write(streamed.as_mut_ptr());
                    stream
                        .avail_out
                        .write(u32::try_from(cap.max(1)).map_err(|_| ReturnCode::StreamError)?);
                    let err = loop {
                        // SAFETY: each cursor describes an exclusive, live output
                        // span or the bounded immutable input prefix above.
                        let status = unsafe { inflate(&mut stream, InflateFlush::NoFlush) };
                        if status != ReturnCode::Ok {
                            break status;
                        }
                    };
                    let written =
                        usize::try_from(stream.total_out).map_err(|_| ReturnCode::StreamError)?;
                    let used = n - usize::try_from(
                        // SAFETY: this fixture initialized the cursor field before use.
                        unsafe { stream.avail_in.assume_init() },
                    )
                    .map_err(|_| ReturnCode::StreamError)?;
                    let expected_status = match err {
                        ReturnCode::StreamEnd => ReturnCode::Ok,
                        ReturnCode::NeedDict => ReturnCode::DataError,
                        ReturnCode::BufError
                            if
                            // SAFETY: this fixture initialized the cursor field before use.
                            unsafe { stream.avail_out.assume_init() } != 0 || (cap == 0 && written != 0) =>
                        {
                            ReturnCode::DataError
                        }
                        other => other,
                    };
                    assert_eq!(
                        (consumed, decoded.len(), code),
                        (used, written.min(cap), expected_status)
                    );
                    assert_eq!(decoded, &streamed[..written.min(cap)]);
                    if n == input.len() && cap >= expected.len() {
                        assert_eq!(decoded, expected);
                    }
                    let written = decoded.len();
                    // SAFETY: every slot originally contained 0xa5; decode
                    // writes bytes and never deinitializes the destination.
                    let direct = unsafe { direct.assume_init_ref() };
                    assert_eq!(&direct[written..], &vec![0xa5; cap + 16 - written]);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn whole_slice_invalid_configuration_preserves_caller_storage() {
        for window_bits in [16, 17, 48, i32::MIN, i32::MAX] {
            let config = InflateConfig { window_bits };
            let mut destination = [0xa5u8; 64];
            let (decoded, status) = decompress_slice(&mut destination, b"invalid", config);
            assert_eq!(status, ReturnCode::StreamError);
            assert_eq!(decoded, &[]);
            assert_eq!(destination, [0xa5; 64]);

            let mut uninitialized = [MaybeUninit::new(0xa5u8); 64];
            let (consumed, decoded, status) = uncompress2(&mut uninitialized, b"invalid", config);
            assert_eq!(status, ReturnCode::StreamError);
            assert_eq!(consumed, 0);
            assert_eq!(decoded, &[]);
            // SAFETY: every slot was initialized to 0xa5 before calling
            // uncompress2; the failed initializer cannot uninitialize it.
            let untouched = uninitialized.map(|byte| unsafe { byte.assume_init() });
            assert_eq!(untouched, [0xa5; 64]);
        }
    }

    #[test]
    fn whole_slice_inflate_distinguishes_empty_stream_from_exhausted_output() {
        // RFC1950 stream containing no uncompressed bytes.
        const EMPTY_STREAM: &[u8] = &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01];
        let mut empty_dest: [MaybeUninit<u8>; 0] = [];
        let (consumed, decoded, code) =
            uncompress2(&mut empty_dest, EMPTY_STREAM, InflateConfig::default());
        assert_eq!(code, ReturnCode::Ok);
        assert_eq!(consumed, EMPTY_STREAM.len());
        assert_eq!(decoded, []);

        let mut compressed = [0u8; 128];
        let (encoded, code) = crate::compress_slice(
            &mut compressed,
            b"nonempty",
            crate::DeflateConfig::default(),
        );
        assert_eq!(code, ReturnCode::Ok);
        let (consumed, decoded, code) =
            uncompress2(&mut empty_dest, encoded, InflateConfig::default());
        assert_eq!(code, ReturnCode::DataError);
        assert!(consumed <= encoded.len());
        assert_eq!(decoded, []);
    }

    #[test]
    fn inflate_sync_total_in_wraps_like_unsigned_c_counter() -> Result<(), &'static str> {
        let mut raw = z_stream::default();
        assert_eq!(
            // SAFETY: this fresh stream uses live allocator callbacks.
            unsafe { init(&mut raw, InflateConfig::default()) },
            ReturnCode::Ok
        );
        let mut marker = [0u8, 0, 0xff, 0xff];
        // SAFETY: init succeeded and the stream owns a live, exclusively borrowed inflate state.
        let stream = unsafe { InflateStream::from_stream_mut(&raw mut raw) }
            .ok_or("freshly initialized inflate stream was not usable")?;
        stream.next_in.write(marker.as_mut_ptr());
        stream.avail_in.write(4); // Four-byte stored-block sync marker.
        stream.total_in = z_size::MAX - 1;

        // SAFETY: the marker is a live, readable caller input span.
        assert_eq!(unsafe { sync(stream) }, ReturnCode::Ok);
        assert_eq!(stream.total_in, 2);
        assert_eq!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { stream.avail_in.assume_init() },
            0
        );
        end_and_assert_detached(&mut raw);
        Ok(())
    }

    #[test]
    fn inflate_sync_rebinds_disjoint_buffers_and_preserves_null_input() -> Result<(), &'static str>
    {
        let mut raw = z_stream::default();
        assert_eq!(
            // SAFETY: this fresh stream uses live allocator callbacks.
            unsafe { init(&mut raw, InflateConfig::default()) },
            ReturnCode::Ok
        );
        let mut marker = [0u8, 0, 0xff, 0xff];
        // SAFETY: the initialized stream owns a live exclusively borrowed inflate state.
        let stream = unsafe { InflateStream::from_stream_mut(&raw mut raw) }
            .ok_or("initialized inflate stream is unavailable")?;
        stream.total_in = z_size::MAX - 2;

        for index in 0..marker.len() {
            stream.next_in.write(marker[index..].as_mut_ptr());
            stream.avail_in.write(1);
            // SAFETY: the supplied byte is readable for this call.
            let result = unsafe { sync(stream) };
            assert_eq!(
                result,
                if index == 3 {
                    ReturnCode::Ok
                } else {
                    ReturnCode::DataError
                }
            );
            assert_eq!(
                // SAFETY: this fixture initialized the cursor field before use.
                unsafe { stream.avail_in.assume_init() },
                0
            );
            assert_eq!(
                // SAFETY: this fixture initialized the cursor field before use.
                unsafe { stream.next_in.assume_init() },
                marker[index..].as_mut_ptr().wrapping_add(1)
            );
            assert_eq!(
                stream.total_in,
                (z_size::MAX - 2).wrapping_add(index as z_size + 1)
            );

            if index == 0 {
                stream.next_in.write(core::ptr::null_mut());
                // SAFETY: zero available bytes require no input allocation.
                assert_eq!(unsafe { sync(stream) }, ReturnCode::BufError);
                assert!(
                    // SAFETY: this fixture initialized the cursor field before use.
                    unsafe { stream.next_in.assume_init() }.is_null()
                );
                assert_eq!(
                    // SAFETY: this fixture initialized the cursor field before use.
                    unsafe { stream.avail_in.assume_init() },
                    0
                );
                assert_eq!(stream.total_in, z_size::MAX - 1);
            }
        }
        end_and_assert_detached(&mut raw);
        Ok(())
    }

    #[test]
    fn inflate_total_in_wraps_like_unsigned_c_counter() -> Result<(), &'static str> {
        // An empty RFC1950 zlib stream is eight bytes long, and creates no output.
        let mut input = [0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01];
        let mut output = [0u8; 1];
        let mut raw = z_stream::default();
        assert_eq!(
            // SAFETY: this fresh stream uses live allocator callbacks.
            unsafe { init(&mut raw, InflateConfig::default()) },
            ReturnCode::Ok
        );
        // SAFETY: init succeeded and the stream owns a live, exclusively borrowed inflate state.
        let stream = unsafe { InflateStream::from_stream_mut(&raw mut raw) }
            .ok_or("freshly initialized inflate stream was not usable")?;
        stream.next_in.write(input.as_mut_ptr());
        stream.avail_in.write(8); // Eight-byte RFC1950 empty stream.
        stream.next_out.write(output.as_mut_ptr());
        stream.avail_out.write(1);
        stream.total_in = z_size::MAX - 1;

        // SAFETY: the input and output spans remain live and non-overlapping for this call.
        let status = unsafe { inflate(stream, InflateFlush::Finish) };
        assert_eq!(status, ReturnCode::StreamEnd);
        assert_eq!(stream.total_in, 6);
        assert_eq!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { stream.avail_in.assume_init() },
            0
        );
        end_and_assert_detached(&mut raw);
        Ok(())
    }

    #[test]
    fn end_leaves_null_abi_state_pointer() {
        let mut raw = z_stream::default();
        assert_eq!(
            // SAFETY: this fresh stream uses live allocator callbacks.
            unsafe { init(&mut raw, InflateConfig::default()) },
            ReturnCode::Ok
        );
        end_and_assert_detached(&mut raw);
        // SAFETY: the raw shell remains initialized, with its state detached.
        assert_eq!(unsafe { end_abi(&raw mut raw) }, ReturnCode::StreamError);
    }

    #[test]
    fn inflate_copy_rejects_inconsistent_owned_window_before_allocating() -> Result<(), &'static str>
    {
        let mut raw = z_stream::default();
        assert_eq!(
            // SAFETY: this fresh stream uses live allocator callbacks.
            unsafe { init(&mut raw, InflateConfig::default()) },
            ReturnCode::Ok
        );
        // SAFETY: successful init created one exclusive, live regular inflate state.
        let stream = unsafe { InflateStream::from_stream_mut(&raw mut raw) }
            .ok_or("regular inflate state missing")?;
        let original_window = core::mem::replace(&mut stream.state.window, Window::empty());
        let mut destination = MaybeUninit::<InflateStream>::uninit();
        assert_eq!(copy(&mut destination, stream), ReturnCode::StreamError);
        stream.state.window = original_window;

        end_and_assert_detached(&mut raw);
        Ok(())
    }

    #[test]
    fn aligned_inflate_storage_handles_custom_allocator_residues() -> Result<(), &'static str> {
        for remainder in 0..ALLOCATION_BLOCK_BYTES {
            let mut ctx = MisalignedAlloc {
                remainder,
                modulus: ALLOCATION_BLOCK_BYTES,
                fill: 0,
                allocations: 0,
                frees: 0,
                buffers: Vec::new(),
            };
            let source = {
                // SAFETY: this fixture uses a fresh stream and retains its allocator context until release.
                unsafe {
                    InflateStream::new_with_abi_stream(
                        z_stream {
                            zalloc: Some(misaligned_alloc_callback),
                            zfree: Some(misaligned_free_callback),
                            opaque: (&raw mut ctx).cast(),
                            ..z_stream::default()
                        },
                        InflateConfig::default(),
                    )
                }
            }
            .map_err(|_| "custom allocator failed to initialize native inflater")?;
            assert_eq!(source.state.as_ptr().addr() % ALLOCATION_BLOCK_BYTES, 0);
            assert_eq!(
                source.state.window.as_ptr().addr() % ALLOCATION_BLOCK_BYTES,
                0
            );
            // Both layouts put State at the exact typed allocation start, and
            // the ordinary owned window at its sole computed aligned offset.
            let layout = InflateAllocOffsets::with_window();
            let window_pos = layout.window_pos.ok_or("regular window offset missing")?;
            assert_eq!(
                source.state.as_ptr().addr(),
                source.state.allocation_start.addr()
            );
            assert_eq!(source.state.total_allocation_size, layout.total_size);
            assert_eq!(
                source.state.window.as_ptr().addr(),
                source.state.allocation_start.addr() + window_pos
            );

            let mut cloned_raw = MaybeUninit::<InflateStream>::uninit();
            assert_eq!(copy(&mut cloned_raw, &source), ReturnCode::Ok);
            // SAFETY: successful copy constructed every field, including an
            // independently allocated native state. Owning the cloned value
            // releases it automatically if an invariant check fails.
            let cloned = unsafe { cloned_raw.assume_init() };
            assert_eq!(cloned.state.as_ptr().addr() % ALLOCATION_BLOCK_BYTES, 0);
            assert_eq!(
                cloned.state.window.as_ptr().addr() % ALLOCATION_BLOCK_BYTES,
                0
            );
            assert_ne!(cloned.state.as_ptr(), source.state.as_ptr());
            assert_ne!(cloned.state.window.as_ptr(), source.state.window.as_ptr());
            assert_eq!(
                cloned.state.as_ptr().addr(),
                cloned.state.allocation_start.addr()
            );
            assert_eq!(
                cloned.state.window.as_ptr().addr(),
                cloned.state.allocation_start.addr() + window_pos
            );
            drop(cloned);
            drop(source);

            let mut back_raw = z_stream {
                zalloc: Some(misaligned_alloc_callback),
                zfree: Some(misaligned_free_callback),
                opaque: (&raw mut ctx).cast(),
                ..z_stream::default()
            };
            let mut caller_window = vec![0u8; 1usize << MIN_WBITS];
            let back_window = Window::from_initialized_slice(&mut caller_window);
            assert_eq!(
                {
                    // SAFETY: this fixture uses a fresh stream and retains its allocator context until release.
                    unsafe {
                        back_init(
                            &mut back_raw,
                            InflateConfig {
                                window_bits: MIN_WBITS,
                            },
                            back_window,
                        )
                    }
                },
                ReturnCode::Ok
            );
            // SAFETY: successful back_init created an exclusive inflater state; back_end
            // detaches the caller-provided history window before releasing that state.
            let back = (unsafe { InflateStream::from_back_stream_mut(&raw mut back_raw) })
                .ok_or("callback inflater state missing")?;
            assert_eq!(back.state.as_ptr().addr() % ALLOCATION_BLOCK_BYTES, 0);
            assert_eq!(
                back.state.as_ptr().addr(),
                back.state.allocation_start.addr()
            );
            assert_eq!(
                back.state.total_allocation_size,
                InflateAllocOffsets::state_only().total_size
            );
            // SAFETY: the callback shell is exclusively owned and its window remains live.
            assert_eq!(unsafe { back_end_abi(&raw mut back_raw) }, ReturnCode::Ok);
            assert_eq!(ctx.allocations, 3, "allocations at remainder {remainder}");
            assert_eq!(ctx.frees, 3, "frees at remainder {remainder}");
            assert!(ctx.buffers.is_empty(), "outstanding memory at {remainder}");
        }
        Ok(())
    }

    #[test]
    fn callback_inflate_sets_and_clears_stream_error_messages() -> Result<(), &'static str> {
        unsafe extern "C" fn no_more_input(_descriptor: *mut c_void, next: *mut *const u8) -> u32 {
            // SAFETY: the callback receives a valid output slot for the next input span.
            unsafe { *next = core::ptr::null() };
            0
        }

        unsafe extern "C" fn accept_output(
            _descriptor: *mut c_void,
            _buffer: *mut u8,
            _length: u32,
        ) -> i32 {
            0
        }

        // Match stock zlib's messages and verify that a later successful
        // inflateBack on the same initialized stream clears the previous error.
        let bad_type = [0x07u8];
        let bad_stored_length = [0x01, 1, 0, 0, 0, b'A'];
        let empty_stored_block = [0x01, 0, 0, 0xff, 0xff];
        let cases: [(&[u8], ReturnCode, Option<&str>); 3] = [
            (&bad_type, ReturnCode::DataError, Some("invalid block type")),
            (
                &bad_stored_length,
                ReturnCode::DataError,
                Some("invalid stored block lengths"),
            ),
            (&empty_stored_block, ReturnCode::StreamEnd, None),
        ];

        let mut window_bytes = vec![0u8; 1usize << MIN_WBITS];
        let mut raw = z_stream::default();
        assert_eq!(
            {
                // SAFETY: this fixture uses a fresh stream and retains its allocator context until release.
                unsafe {
                    back_init(
                        &mut raw,
                        InflateConfig {
                            window_bits: MIN_WBITS,
                        },
                        Window::from_initialized_slice(&mut window_bytes),
                    )
                }
            },
            ReturnCode::Ok,
        );

        for (source, expected_status, expected_message) in cases {
            raw.next_in = source.as_ptr().cast_mut();
            raw.avail_in = u32::try_from(source.len()).map_err(|_| "invalid test length")?;

            // SAFETY: back_init initialized this callback-only stream, and
            // source/window storage remain live throughout the invocation.
            let back = unsafe { InflateStream::from_back_stream_mut(&raw mut raw) }
                .ok_or("missing callback decoder")?;
            // SAFETY: callbacks respect their pointer contracts, and no output
            // storage is mutated while the decoder owns its window.
            let status = unsafe {
                super::back(
                    back,
                    no_more_input,
                    core::ptr::null_mut(),
                    accept_output,
                    core::ptr::null_mut(),
                )
            };
            assert_eq!(status, expected_status);

            let message = if back.msg.is_null() {
                None
            } else {
                // SAFETY: decoder errors use static, NUL-terminated messages;
                // the live stream still owns the state during inspection.
                Some(
                    unsafe { core::ffi::CStr::from_ptr(back.msg) }
                        .to_str()
                        .map_err(|_| "invalid error message encoding")?,
                )
            };
            assert_eq!(message, expected_message);
        }

        // SAFETY: the callback shell is exclusively owned and its window remains live.
        assert_eq!(unsafe { back_end_abi(&raw mut raw) }, ReturnCode::Ok);
        Ok(())
    }

    #[test]
    fn rejected_full_output_callback_is_invoked_once() -> Result<(), &'static str> {
        struct OutputCalls {
            count: usize,
            lengths: Vec<usize>,
        }

        unsafe extern "C" fn reject_output(
            descriptor: *mut core::ffi::c_void,
            _bytes: *mut u8,
            length: u32,
        ) -> i32 {
            // SAFETY: the test passes a live, exclusively borrowed OutputCalls
            // descriptor which remains valid throughout the back() call.
            let calls = unsafe { &mut *descriptor.cast::<OutputCalls>() };
            calls.count += 1;
            calls.lengths.push(length as usize);
            1
        }

        unsafe extern "C" fn no_more_input(
            _descriptor: *mut core::ffi::c_void,
            next: *mut *const u8,
        ) -> u32 {
            // SAFETY: zlib's input callback contract supplies a writable pointer slot.
            unsafe { *next = core::ptr::null() };
            0
        }

        // A stored block just longer than the callback window forces the
        // full-window output callback before the stream reaches its final block.
        let window_size = 1usize << MIN_WBITS;
        let payload_len = u16::try_from(window_size + 1).map_err(|_| "window too large")?;
        let mut encoded = vec![1u8]; // final, stored DEFLATE block
        encoded.extend_from_slice(&payload_len.to_le_bytes());
        encoded.extend_from_slice(&(!payload_len).to_le_bytes());
        encoded.extend(core::iter::repeat_n(0x5au8, usize::from(payload_len)));

        let mut storage = vec![0xa5; window_size];
        let mut raw = z_stream::default();
        let window = Window::from_initialized_slice(&mut storage);
        assert_eq!(
            {
                // SAFETY: this fixture uses a fresh stream and retains its allocator context until release.
                unsafe {
                    back_init(
                        &mut raw,
                        InflateConfig {
                            window_bits: MIN_WBITS,
                        },
                        window,
                    )
                }
            },
            ReturnCode::Ok,
        );
        raw.next_in = encoded.as_mut_ptr();
        raw.avail_in = u32::try_from(encoded.len()).map_err(|_| "encoded input too large")?;

        let mut calls = OutputCalls {
            count: 0,
            lengths: Vec::new(),
        };
        // SAFETY: back_init returned a live callback inflater; encoded and
        // caller window remain allocated and exclusively borrowed, and the
        // callbacks obey their input/output buffer lifetime contracts.
        let back = unsafe { InflateStream::from_back_stream_mut(&raw mut raw) }
            .ok_or("missing callback decoder")?;
        // SAFETY: the typed callback stream owns a live initialized state,
        // the input and output storage remain valid for the entire call,
        // and the callbacks honor their respective span contracts.
        let status = unsafe {
            super::back(
                back,
                no_more_input,
                core::ptr::null_mut(),
                reject_output,
                (&raw mut calls).cast(),
            )
        };
        let remaining =
        // SAFETY: this fixture initialized the cursor field before use.
        unsafe { back.avail_in.assume_init() };
        // SAFETY: the callback shell is exclusively owned and its window remains live.
        assert_eq!(unsafe { back_end_abi(&raw mut raw) }, ReturnCode::Ok);

        assert_eq!(status, ReturnCode::BufError);
        assert_eq!(
            calls.count, 1,
            "the rejected full window must not be delivered again"
        );
        assert_eq!(calls.lengths, [window_size]);
        assert_eq!(remaining, 1);
        Ok(())
    }

    #[test]
    fn inflate_copy_owns_independent_state_and_window_storage() -> Result<(), ReturnCode> {
        let source = InflateStream::new(InflateConfig::default())?;
        let source_state = source.state.as_ptr();
        let source_window = source.state.window.as_ptr();

        let mut copied = MaybeUninit::<InflateStream>::uninit();
        assert_eq!(copy(&mut copied, &source), ReturnCode::Ok);
        // SAFETY: successful native copy initialized the entire independent
        // stream. Owning it ensures Drop frees its allocation on any failure.
        let copied = unsafe { copied.assume_init() };

        assert_ne!(source_state, copied.state.as_ptr());
        assert_ne!(source_window, copied.state.window.as_ptr());
        assert_eq!(
            source.state.total_allocation_size,
            copied.state.total_allocation_size
        );

        drop(copied);
        drop(source);
        Ok(())
    }

    #[test]
    fn configured_history_capacity_survives_copy_and_reset() -> Result<(), ReturnCode> {
        // Distinguish logical history from the full reserved allocation,
        // including shrinking and growing it repeatedly without reallocating.
        let mut source = InflateStream::new(InflateConfig::default())?;
        let storage = source.state.window.as_ptr();
        let input: Vec<u8> = (0u32..32768)
            .map(|i| (i.wrapping_mul(41) ^ (i >> 8)).to_le_bytes()[0])
            .collect();
        for width in (8..=15).chain((8..=15).rev()) {
            assert_eq!(
                reset_with_config(
                    &mut source,
                    InflateConfig {
                        window_bits: -width
                    }
                ),
                ReturnCode::Ok
            );
            let capacity = 1 << width;
            assert_eq!(source.state.window.as_ptr(), storage);
            assert_eq!(source.state.window.size(), capacity);
            assert_eq!(source.state.window.have(), 0);
            assert_eq!(set_dictionary(&mut source, &input), ReturnCode::Ok);
            // Cross the ring boundary as well, so clone preserves both
            // logical capacity and nonzero write cursor.
            assert_eq!(set_dictionary(&mut source, b"next"), ReturnCode::Ok);
            let expected = [&input[input.len() - capacity + 4..], b"next"].concat();
            let segments: [&[u8]; 2] = dictionary(&source).into();
            assert_eq!(segments.concat(), expected);
            let mut dest = MaybeUninit::uninit();
            assert_eq!(copy(&mut dest, &source), ReturnCode::Ok);
            // SAFETY: successful copy initializes an independently owned stream.
            let mut dest = unsafe { dest.assume_init() };
            assert_eq!(dest.state.window.size(), capacity);
            assert_ne!(dest.state.window.as_ptr(), storage);
            let segments: [&[u8]; 2] = dictionary(&dest).into();
            assert_eq!(segments.concat(), expected);
            assert_eq!(reset_keep(&mut dest), ReturnCode::Ok);
            let segments: [&[u8]; 2] = dictionary(&dest).into();
            assert_eq!(segments.concat(), expected);
        }
        Ok(())
    }

    #[test]
    fn configured_small_gzip_window_limits_cross_call_history() -> Result<(), ReturnCode> {
        // Independently constructed gzip: 1024 stored bytes followed by a
        // fixed-Huffman length-three, distance-1024 match. Python zlib
        // verifies the checksum, complete output and small-window failure.
        let mut input = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff, 0, 0, 4, 0xff, 0xfb];
        let plain: Vec<u8> = (0u32..1024)
            .map(|i| (i * 41 + 7).to_le_bytes()[0])
            .collect();
        input.extend_from_slice(&plain);
        input.extend_from_slice(&[
            0x03, 0xe6, 0x7f, 0x00, 0x51, 0x62, 0x5b, 0x9f, 0x03, 0x04, 0x00, 0x00,
        ]);
        let expected = [&plain[..], &plain[..3]].concat();
        for (bits, expected_status) in [
            (25, ReturnCode::DataError),
            (26, ReturnCode::StreamEnd),
            (31, ReturnCode::StreamEnd),
            (32, ReturnCode::StreamEnd),
        ] {
            let mut stream = InflateStream::new(InflateConfig { window_bits: bits })?;
            stream.next_in.write(input.as_ptr().cast_mut());
            stream
                .avail_in
                .write(u32::try_from(input.len()).map_err(|_| ReturnCode::StreamError)?);
            let mut decoded = Vec::new();
            let mut chunk = [0u8; 256];
            let status = loop {
                stream.next_out.write(chunk.as_mut_ptr());
                stream.avail_out.write(256);
                // SAFETY: input is immutable and live; output is the exclusive
                // 256-byte chunk rebound before every call.
                let status = unsafe { inflate(&mut stream, InflateFlush::NoFlush) };
                let written = chunk.len() -
                // SAFETY: this fixture initialized the cursor field before use.
                unsafe { stream.avail_out.assume_init() } as usize;
                decoded.extend_from_slice(&chunk[..written]);
                if !matches!(status, ReturnCode::Ok) {
                    break status;
                }
                assert!(
                    written != 0 ||
                // SAFETY: this fixture initialized the cursor field before use.
                unsafe { stream.avail_in.assume_init() } != 0
                );
            };
            assert_eq!(status, expected_status);
            if status == ReturnCode::StreamEnd {
                assert_eq!(decoded, expected);
            } else {
                assert_eq!(decoded, plain);
            }
            // Like C zlib, one-shot output itself is available as history;
            // the configured ring only limits already-returned output.
            let mut output = vec![0u8; expected.len()];
            let (decoded, status) =
                decompress_slice(&mut output, &input, InflateConfig { window_bits: bits });
            assert_eq!(status, ReturnCode::Ok);
            assert_eq!(decoded, expected);
        }
        Ok(())
    }

    #[test]
    fn inferred_zlib_window_sets_logical_extent_only_after_validation() -> Result<(), ReturnCode> {
        let mut stream = InflateStream::new(InflateConfig { window_bits: 0 })?;
        let mut output = [0u8; 1];
        // CMF=0x18 advertises 512 bytes; 0x19 makes CMF/FLG divisible by 31.
        let header = [0x18, 0x19];
        stream.next_in.write(header.as_ptr().cast_mut());
        stream.avail_in.write(2);
        stream.next_out.write(output.as_mut_ptr());
        stream.avail_out.write(1);
        // SAFETY: two live immutable header bytes and one exclusive output byte.
        let status = unsafe { inflate(&mut stream, InflateFlush::NoFlush) };
        assert_eq!(status, ReturnCode::Ok);
        assert_eq!(stream.state.wbits, 9);
        assert_eq!(stream.state.window.size(), 512);
        assert_eq!(
            reset_with_config(&mut stream, InflateConfig { window_bits: 0 }),
            ReturnCode::Ok
        );
        // A valid FCHECK with impossible CINFO=8 must not resize or panic.
        let invalid = [0x88, 0x1c];
        stream.next_in.write(invalid.as_ptr().cast_mut());
        stream.avail_in.write(2);
        // SAFETY: same live writable output and independent invalid header.
        let status = unsafe { inflate(&mut stream, InflateFlush::NoFlush) };
        assert_eq!(status, ReturnCode::DataError);
        assert_eq!(stream.state.window.size(), 32768);
        assert_eq!(stream.state.wbits, 0);
        Ok(())
    }

    #[test]
    fn dynamic_table_storage_survives_copy_during_each_code_length_phase() -> Result<(), ReturnCode>
    {
        // Independent zlib fixture: two dynamic blocks, 4096 bytes each.
        // The code-length alphabet is overwritten by the literal/length
        // table at the end of each CodeLens phase.
        let input = [
            0x78, 0x9c, 0xec, 0xca, 0xbb, 0x09, 0x00, 0x20, 0x0c, 0x40, 0xc1, 0xd9, 0x0c, 0x0a,
            0xa2, 0xb1, 0xb0, 0x49, 0xe1, 0x07, 0x41, 0x71, 0xff, 0x15, 0x9c, 0x43, 0x78, 0x57,
            0x9f, 0x93, 0x90, 0x6a, 0xbb, 0x65, 0xc4, 0x9e, 0xb7, 0xa9, 0x3f, 0x6b, 0xce, 0x75,
            0xbc, 0xda, 0xce, 0x3d, 0x8e, 0x72, 0x5b, 0x4d, 0x41, 0x1c, 0x89, 0x44, 0x22, 0x91,
            0x48, 0x24, 0x12, 0x89, 0x44, 0x22, 0x91, 0x48, 0xa4, 0x9f, 0xd3, 0x6b, 0x4f, 0xde,
            0x4d, 0x00, 0x00, 0x61, 0x00, 0x0a, 0xce, 0xaa, 0x12, 0xf1, 0x53, 0x04, 0x49, 0x6c,
            0x02, 0xd9, 0xdd, 0x3d, 0xe4, 0x5d, 0x7b, 0xa5, 0xca, 0x3a, 0xd1, 0xad, 0xf9, 0xc8,
            0xab, 0x7b, 0xce, 0xad, 0x37, 0x87, 0x37, 0xeb, 0x71, 0x96, 0xd0, 0x34, 0x4d, 0xd3,
            0x34, 0x4d, 0xd3, 0x34, 0x4d, 0xd3, 0x34, 0xfd, 0x43, 0x3f, 0x3c, 0x4b, 0x00, 0xac,
        ];
        let expected: Vec<u8> = (0..4096)
            .map(|i| u8::try_from(i * i % 37 + 65).unwrap_or_default())
            .chain((0..4096).map(|i| u8::try_from(i * i % 31 + 97).unwrap_or_default()))
            .collect();
        let mut cloned_phases = [false; 2];
        for split in 1..input.len() {
            let mut source = InflateStream::new(InflateConfig::default())?;
            let mut source_output = vec![0xa5; expected.len() + 16];
            let mut copied_output = source_output.clone();
            source.next_in.write(input.as_ptr().cast_mut());
            source
                .avail_in
                .write(u32::try_from(split).map_err(|_| ReturnCode::StreamError)?);
            source.next_out.write(source_output.as_mut_ptr());
            source
                .avail_out
                .write(u32::try_from(source_output.len()).map_err(|_| ReturnCode::StreamError)?);
            // SAFETY: both ABI spans point into live, independent arrays and
            // the avail counts are bounded by their lengths.
            let status = unsafe { inflate(&mut source, InflateFlush::NoFlush) };
            assert!(matches!(
                status,
                ReturnCode::Ok | ReturnCode::BufError | ReturnCode::StreamEnd
            ));
            if !matches!(source.state.mode, Mode::CodeLens) {
                continue;
            }
            let consumed = usize::try_from(source.total_in).map_err(|_| ReturnCode::StreamError)?;
            let produced =
                usize::try_from(source.total_out).map_err(|_| ReturnCode::StreamError)?;
            assert!(matches!(produced, 0 | 4096));
            cloned_phases[usize::from(produced == 4096)] = true;
            copied_output[..produced].copy_from_slice(&source_output[..produced]);
            let mut copied = MaybeUninit::uninit();
            assert_eq!(copy(&mut copied, &source), ReturnCode::Ok);
            // SAFETY: successful inflateCopy initialized the owning stream.
            let mut copied = unsafe { copied.assume_init() };
            for (stream, output) in [
                (&mut source, &mut source_output),
                (&mut copied, &mut copied_output),
            ] {
                stream.next_in.write(input[consumed..].as_ptr().cast_mut());
                stream.avail_in.write(
                    u32::try_from(input.len() - consumed).map_err(|_| ReturnCode::StreamError)?,
                );
                stream.next_out.write(output[produced..].as_mut_ptr());
                stream.avail_out.write(
                    u32::try_from(output.len() - produced).map_err(|_| ReturnCode::StreamError)?,
                );
                // SAFETY: each cloned stream is rebound to its own live output
                // span and the remaining immutable input.
                let status = unsafe { inflate(stream, InflateFlush::NoFlush) };
                assert_eq!(status, ReturnCode::StreamEnd);
                assert_eq!(&output[..expected.len()], &expected);
                assert_eq!(&output[expected.len()..], &[0xa5; 16]);
            }
        }
        assert_eq!(cloned_phases, [true; 2]);
        Ok(())
    }

    #[test]
    fn extended_gzip_header_resumes_across_every_small_chunk_and_rejects_bad_crc()
    -> Result<(), &'static str> {
        // Extended gzip prefix including FTEXT/FHCRC/FEXTRA/FNAME/FCOMMENT,
        // with an independently generated CRC16 at the end. The decoder
        // must finish metadata parsing before attempting the payload.
        let header = [
            0x1f, 0x8b, 0x08, 0x1f, 0x44, 0x0a, 0x45, 0x65, 0x00, 0x03, 0x0e, 0x00, 0x54, 0x47,
            0x0a, 0x00, 0x45, 0x58, 0x54, 0x52, 0x41, 0x20, 0x44, 0x41, 0x54, 0x41, 0x74, 0x65,
            0x73, 0x74, 0x2e, 0x74, 0x78, 0x74, 0x00, 0x41, 0x20, 0x63, 0x6f, 0x6d, 0x6d, 0x65,
            0x6e, 0x74, 0x00, 0x3b, 0x92,
        ];
        for chunk in [1usize, 2, 3, 5, 7, 13, header.len()] {
            for corrupt_crc in [false, true] {
                let mut input = header;
                if corrupt_crc {
                    let last = input.len() - 1;
                    input[last] ^= 1;
                }
                let mut extra = [0u8; 14];
                let mut name = [0u8; 9];
                let mut comment = [0u8; 10];
                let mut destination = gz_header {
                    extra: extra.as_mut_ptr(),
                    extra_max: 14,
                    name: name.as_mut_ptr(),
                    name_max: 9,
                    comment: comment.as_mut_ptr(),
                    comm_max: 10,
                    ..gz_header::default()
                };
                let mut raw = z_stream::default();
                assert_eq!(
                    // SAFETY: this fresh stream uses live allocator callbacks.
                    unsafe { init(&mut raw, InflateConfig { window_bits: 47 }) },
                    ReturnCode::Ok
                );
                // SAFETY: successful init created an exclusively borrowed
                // regular inflate state; destination buffers remain live.
                let stream = unsafe { InflateStream::from_stream_mut(&raw mut raw) }
                    .ok_or("initialized gzip state is unavailable")?;
                // SAFETY: the independent nested arrays are live, disjoint,
                // and writable for exactly the configured capacities.
                let header_status = unsafe { get_header(stream, &raw mut destination) };
                assert_eq!(header_status, ReturnCode::Ok);

                let mut consumed = 0;
                let mut scratch = [0u8; 1];
                let mut status = ReturnCode::Ok;
                while consumed < input.len() && destination.done == 0 {
                    let offered = chunk.min(input.len() - consumed);
                    stream.next_in.write(input[consumed..].as_ptr().cast_mut());
                    stream
                        .avail_in
                        .write(u32::try_from(offered).map_err(|_| "chunk too large")?);
                    stream.next_out.write(scratch.as_mut_ptr());
                    stream.avail_out.write(1);

                    // SAFETY: both ABI slices are live and bounded by the
                    // exact current per-call avail_in/avail_out counts.
                    status = unsafe { inflate(stream, InflateFlush::NoFlush) };
                    let taken = offered
                        - usize::try_from(
                            // SAFETY: this fixture initialized the cursor field before use.
                            unsafe { stream.avail_in.assume_init() },
                        )
                        .map_err(|_| "invalid input remainder")?;
                    assert!(taken > 0, "gzip header parser stalled at {consumed}");
                    consumed += taken;
                    if matches!(status, ReturnCode::DataError) {
                        break;
                    }
                }

                assert_eq!(consumed, input.len());
                if corrupt_crc {
                    assert_eq!(status, ReturnCode::DataError);
                    assert_eq!(destination.done, 0);
                } else {
                    assert_eq!(destination.done, 1);
                    assert_eq!(destination.text, 1);
                    assert_eq!(destination.time, 1_699_023_428);
                    assert_eq!(destination.os, 3);
                    assert_eq!(destination.extra_len, 14);
                    assert_eq!(destination.hcrc, 1);
                    assert_eq!(extra, *b"TG\n\0EXTRA DATA");
                    assert_eq!(name, *b"test.txt\0");
                    assert_eq!(comment, *b"A comment\0");
                }
                end_and_assert_detached(&mut raw);
            }
        }
        Ok(())
    }

    #[test]
    fn gzip_header_destination_is_shared_safely_across_inflate_copy() -> Result<(), ReturnCode> {
        // Extended gzip header with FTEXT/FHCRC/FEXTRA/FNAME/FCOMMENT set. The payload starts after
        // the header; this test only needs both copied streams to finish parsing the header.
        let input: &[u8] = &[
            0x1f, 0x8b, 0x08, 0x1f, 0x44, 0x0a, 0x45, 0x65, 0x00, 0x03, 0x0e, 0x00, 0x54, 0x47,
            0x0a, 0x00, 0x45, 0x58, 0x54, 0x52, 0x41, 0x20, 0x44, 0x41, 0x54, 0x41, 0x74, 0x65,
            0x73, 0x74, 0x2e, 0x74, 0x78, 0x74, 0x00, 0x41, 0x20, 0x63, 0x6f, 0x6d, 0x6d, 0x65,
            0x6e, 0x74, 0x00, 0x3b, 0x92,
        ];
        let mut extra = [0u8; 14];
        let mut name = [0u8; 9];
        let mut comment = [0u8; 10];
        let mut header = gz_header {
            text: 0,
            time: 0,
            xflags: 0,
            os: 0,
            extra: extra.as_mut_ptr(),
            extra_len: 0,
            extra_max: u32::try_from(extra.len()).map_err(|_| ReturnCode::StreamError)?,
            name: name.as_mut_ptr(),
            name_max: u32::try_from(name.len()).map_err(|_| ReturnCode::StreamError)?,
            comment: comment.as_mut_ptr(),
            comm_max: u32::try_from(comment.len()).map_err(|_| ReturnCode::StreamError)?,
            hcrc: 0,
            done: 0,
        };

        let mut source = InflateStream::new(InflateConfig { window_bits: 47 })?;
        // SAFETY: the live stream and caller-owned disjoint metadata buffers
        // remain valid and exclusively writable through both decoder calls.
        let header_code = unsafe { get_header(&mut source, &raw mut header) };
        assert_eq!(header_code, ReturnCode::Ok);

        // Configure I/O before copying, but do not call inflate yet: both states must retain the
        // same caller-owned header destination just as zlib's copied C pointer does.
        let mut source_out = [0u8; 1];
        source.next_in.write(input.as_ptr().cast_mut());
        source
            .avail_in
            .write(u32::try_from(input.len()).map_err(|_| ReturnCode::StreamError)?);
        source.next_out.write(source_out.as_mut_ptr());
        source
            .avail_out
            .write(u32::try_from(source_out.len()).map_err(|_| ReturnCode::StreamError)?);

        let mut copied = MaybeUninit::<InflateStream>::uninit();
        assert_eq!(copy(&mut copied, &source), ReturnCode::Ok);
        // SAFETY: the native clone fully initialized an independent state;
        // owned storage calls Drop even when later assertions or errors fail.
        let mut copied = unsafe { copied.assume_init() };
        let mut copied_out = [0u8; 1];
        copied.next_out.write(copied_out.as_mut_ptr());
        copied
            .avail_out
            .write(u32::try_from(copied_out.len()).map_err(|_| ReturnCode::StreamError)?);

        // SAFETY: live input, output and header storage are disjoint for this decoder call.
        let source_ret = unsafe { inflate(&mut source, InflateFlush::NoFlush) };
        assert!(matches!(source_ret, ReturnCode::Ok | ReturnCode::StreamEnd));
        assert_eq!(header.done, 1);
        assert_eq!(header.text, 1);
        assert_eq!(header.time, 1_699_023_428);
        assert_eq!(header.os, 3);
        assert_eq!(header.hcrc, 1);

        // SAFETY: copied state retains valid caller buffers for this independent call.
        let copied_ret = unsafe { inflate(&mut copied, InflateFlush::NoFlush) };
        assert_eq!(copied_ret, source_ret);
        assert_eq!(header.done, 1);
        assert_eq!(extra, *b"TG\n\0EXTRA DATA");
        assert_eq!(&name, b"test.txt\0");
        assert_eq!(&comment, b"A comment\0");

        drop(source);
        drop(copied);
        Ok(())
    }

    fn inflate_fragmented(
        compressed: &[u8],
        expected: &[u8],
        input_chunk: usize,
        output_chunk: usize,
    ) -> Result<(), ReturnCode> {
        // Typed ownership ensures a decoder error or invalid chunk length
        // frees the inflate allocation as the helper unwinds its Result.
        let mut stream = InflateStream::new(InflateConfig::default())?;

        let mut output = vec![0u8; expected.len() + output_chunk];
        let mut next_input = 0usize;
        let mut next_output = 0usize;

        loop {
            if
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { stream.avail_in.assume_init() } == 0 && next_input < compressed.len() {
                let len = input_chunk.min(compressed.len() - next_input);
                stream
                    .next_in
                    .write(compressed[next_input..].as_ptr().cast_mut());
                stream
                    .avail_in
                    .write(u32::try_from(len).map_err(|_| ReturnCode::StreamError)?);
                next_input += len;
            }

            if
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { stream.avail_out.assume_init() } == 0 {
                let len = output_chunk.min(output.len() - next_output);
                assert!(
                    len > 0,
                    "fragmented inflate exhausted its output allocation"
                );
                stream.next_out.write(output[next_output..].as_mut_ptr());
                stream
                    .avail_out
                    .write(u32::try_from(len).map_err(|_| ReturnCode::StreamError)?);
                next_output += len;
            }

            // SAFETY: input/output chunks are live and non-overlapping for this decoder call.
            match unsafe { inflate(&mut stream, InflateFlush::NoFlush) } {
                ReturnCode::Ok => {}
                ReturnCode::StreamEnd => break,
                code => return Err(code),
            }
        }

        let written = usize::try_from(stream.total_out).map_err(|_| ReturnCode::StreamError)?;
        assert_eq!(written, expected.len());
        assert_eq!(&output[..written], expected);
        Ok(())
    }

    #[test]
    fn inflate_resumes_across_fragmented_input_and_output() -> Result<(), ReturnCode> {
        const PATTERN: &[u8] =
            b"the quick brown fox jumps over the lazy dog | 0123456789 | DEFLATE!";
        let input: Vec<u8> = (0..16 * 1024)
            .map(|i| PATTERN[(i * 17 + i / 97) % PATTERN.len()])
            .collect();
        let mut compressed_storage = vec![0u8; crate::compress_bound(input.len())];
        let (compressed, code) = crate::compress_slice(
            &mut compressed_storage,
            &input,
            crate::DeflateConfig::default(),
        );
        assert_eq!(code, ReturnCode::Ok);
        let compressed = compressed.to_vec();

        for input_chunk in [1, 2, 3, 5, 7, 13, 14, 15, 24, 25, 26, 35, 127] {
            for output_chunk in [1, 3, 7, 31, 259, 260, 261, 519, 520, 521, 1024] {
                inflate_fragmented(&compressed, &input, input_chunk, output_chunk)?;
            }
        }
        Ok(())
    }

    #[test]
    fn uninitialized_output_exposes_exactly_the_decompressed_prefix() {
        let input: Vec<u8> = (0u16..257)
            .flat_map(|i| {
                // 0..250 is the intended wire-byte domain; taking its low
                // byte preserves the exact historical test corpus.
                let byte = (i % 251).to_le_bytes()[0];
                [b"typed-inflate-output/".as_slice(), &[byte]].concat()
            })
            .collect();
        let mut compressed_storage = vec![0u8; crate::compress_bound(input.len())];
        let (compressed, code) = crate::compress_slice(
            &mut compressed_storage,
            &input,
            crate::DeflateConfig::default(),
        );
        assert_eq!(code, ReturnCode::Ok);
        let compressed = compressed.to_vec();

        let capacity = input.len() + 97;
        let mut initialized = vec![0u8; capacity];
        let (expected, expected_code) =
            decompress_slice(&mut initialized, &compressed, InflateConfig::default());
        assert_eq!(expected_code, ReturnCode::Ok);
        assert_eq!(expected, input);
        let expected = expected.to_vec();

        let mut uninitialized = vec![MaybeUninit::<u8>::uninit(); capacity];
        let (actual, actual_code) =
            uncompress(&mut uninitialized, &compressed, InflateConfig::default());
        assert_eq!(actual_code, ReturnCode::Ok);
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), input.len());
        assert!(actual.len() < capacity);
    }

    #[test]
    fn uncompress_buffer_overflow() {
        let mut output = [0; 1 << 13];
        let input = [
            72, 137, 58, 0, 3, 39, 255, 255, 255, 255, 255, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
            14, 14, 184, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 184, 14, 14,
            14, 14, 14, 14, 14, 63, 14, 14, 14, 14, 14, 14, 14, 14, 184, 14, 14, 255, 14, 103, 14,
            14, 14, 14, 14, 14, 61, 14, 255, 255, 63, 14, 14, 14, 14, 14, 14, 14, 14, 184, 14, 14,
            255, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 6, 14, 14, 14, 14, 14, 14, 14, 14, 71,
            4, 137, 106,
        ];

        let config = InflateConfig { window_bits: 15 };

        let (_decompressed, err) = decompress_slice(&mut output, &input, config);
        assert_eq!(err, ReturnCode::DataError);
    }

    #[test]
    fn back_init_raw_rejects_null_window() {
        let mut stream = z_stream::default();
        // SAFETY: the null window is an intentional invalid argument. The
        // initializer must reject it before dereferencing the pointer.
        let status = unsafe {
            back_init_raw(
                &mut stream,
                InflateConfig {
                    window_bits: MIN_WBITS,
                },
                core::ptr::null_mut(),
            )
        };
        assert_eq!(status, ReturnCode::StreamError);
    }
}
