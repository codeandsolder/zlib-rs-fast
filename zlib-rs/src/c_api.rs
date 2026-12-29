#![expect(
    non_camel_case_types,
    reason = "C-facing zlib ABI type spellings must be preserved"
)]

#[cfg(any(test, feature = "__internal-api"))]
use core::ffi::c_uchar;
use core::ffi::{c_char, c_int, c_uint, c_ulong, c_void};

#[cfg(any(test, feature = "__internal-api"))]
use crate::allocate::Allocator;

pub type alloc_func = unsafe extern "C" fn(voidpf, uInt, uInt) -> voidpf;
pub type free_func = unsafe extern "C" fn(voidpf, voidpf);

pub type Bytef = u8;
#[cfg(any(test, feature = "__internal-api"))]
pub type in_func = unsafe extern "C" fn(*mut c_void, *mut *const c_uchar) -> c_uint;
#[cfg(any(test, feature = "__internal-api"))]
pub type out_func = unsafe extern "C" fn(*mut c_void, *mut c_uchar, c_uint) -> c_int;
pub type uInt = c_uint;
pub type uLong = c_ulong;
#[cfg(feature = "__internal-api")]
pub type uLongf = c_ulong;
#[cfg(feature = "__internal-api")]
pub type voidp = *mut c_void;
#[cfg(feature = "__internal-api")]
pub type voidpc = *const c_void;
pub type voidpf = *mut c_void;

/// The current stream state. Its default value is an unconfigured, empty ABI shell.
///
/// # Custom allocators
///
/// The low-level API supports passing in a custom allocator as part of the [`z_stream`]:
///
/// ```no_check
/// struct z_stream {
///     // ...
///     zalloc: Option<unsafe extern "C" fn(*mut c_void, c_uint, c_uint) -> *mut c_void>,
///     zfree: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
///     opaque: *mut c_void,
/// }
/// ```
///
/// When these fields are `None` (or `NULL` in C), the initialization functions use a default allocator,
/// based on feature flags:
///
/// - `"rust-allocator"` uses the rust global allocator
/// - `"c-allocator"` uses an allocator based on `malloc` and `free`
///
/// For the core Rust API, the Rust allocator is preferred when both are enabled.
/// A C API wrapper may select its own default independently. With no selected default,
/// initialization requires a complete custom callback pair.
///
/// When custom `zalloc` and `zfree` functions are given, they must adhere to the following contract
/// to be safe:
///
/// - a call `zalloc(opaque, n, m)` must return a pointer `p` to `n * m` bytes of memory, or
///   `NULL` if out of memory
/// - a call `zfree(opaque, p)` must free that memory
///
/// The `strm.opaque` value is passed as the first argument to all calls to `zalloc`
/// and `zfree`, but is otherwise ignored by the library. The callback pair
/// and its context must remain valid until all associated codec allocations
/// (including copies) have been released. See [`Allocator::from_callbacks`].
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct z_stream {
    pub next_in: *const Bytef,
    pub avail_in: uInt,
    pub total_in: z_size,
    pub next_out: *mut Bytef,
    pub avail_out: uInt,
    pub total_out: z_size,
    pub msg: *mut c_char,
    pub state: *mut internal_state,
    pub zalloc: Option<alloc_func>,
    pub zfree: Option<free_func>,
    pub opaque: voidpf,
    pub data_type: c_int,
    pub adler: z_checksum,
    pub reserved: uLong,
}
#[cfg(feature = "__internal-api")]
pub type z_streamp = *mut z_stream;

/// Every library-owned codec state starts with this immutable one-byte tag.
/// Its layout is asserted in the two concrete state types, independently of
/// the public C stream layout. Never read a concrete state before checking it.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CodecKind {
    Deflate = 1,
    Inflate = 2,
    #[cfg(any(test, feature = "__internal-api"))]
    Back = 3,
}

/// Check the initialized prefix of a live library-owned state allocation.
/// # Safety
/// A non-null stream must have initialized allocator callbacks and state
/// pointer. A non-null state must designate a live state allocated by this
/// library, of any codec kind. The storage and state must be readable and
/// remain alive throughout this call, with no concurrent mutation.
/// Other shell fields, including caller cursors, may be uninitialized.
#[must_use = "the codec kind must be checked before accessing typed state"]
#[cfg(any(test, feature = "__internal-api"))]
pub(crate) unsafe fn checked_state(stream: *const z_stream, expected: CodecKind) -> Option<()> {
    if stream.is_null() {
        return None;
    }
    // SAFETY: the caller guarantees these three fields are initialized; never
    // create a reference to the complete, potentially uninitialized C shell.
    let (zalloc, zfree, state) = unsafe { ((*stream).zalloc, (*stream).zfree, (*stream).state) };
    if zalloc.is_none() || zfree.is_none() || state.is_null() {
        return None;
    }
    // SAFETY: all live library-owned state allocations begin with the
    // initialized CodecKind byte. Reading it as u8 does not assume the
    // layout or validity of either concrete state type.
    (unsafe { state.cast::<u8>().read() } == expected as u8).then_some(())
}

/// Take ownership of a live codec from its C shell, detaching before any
/// destructor or allocator callback runs. The shell's caller fields remain
/// unchanged; only the raw state pointer becomes null.
/// # Safety
/// The pointer must satisfy `checked_state`'s contract and be exclusively
/// accessible C shell storage, not a Rust-owned typed stream. S must be the
/// matching typed stream representation for expected, with the proven ABI
/// layout and `MaybeUninit` caller cursors. All library-owned fields must be
/// initialized. No typed view may remain live across this ownership transfer.
#[cfg(any(test, feature = "__internal-api"))]
pub(crate) unsafe fn take_abi_stream<S>(raw: *mut z_stream, expected: CodecKind) -> Option<S> {
    // SAFETY: the caller guarantees the raw shell and live state contract.
    unsafe { checked_state(raw.cast_const(), expected)? };
    // SAFETY: the caller establishes the matching type/layout and exclusive
    // ownership of the C shell. Its cursor fields allow uninitialized bytes.
    // Moving the typed value out does not leave a typed object in the shell.
    unsafe {
        let owner = raw.cast::<S>().read();
        (&raw mut (*raw).state).write(core::ptr::null_mut());
        Some(owner)
    }
}

#[cfg(any(test, feature = "__internal-api"))]
impl z_stream {
    /// Install a validated allocator configuration before initializing a stream.
    pub fn configure_allocator(&mut self, alloc: Allocator<'_>) {
        self.zalloc = Some(alloc.zalloc());
        self.zfree = Some(alloc.zfree());
        self.opaque = alloc.opaque();
    }

    /// Select a built-in allocator if either callback is missing.
    ///
    /// # Safety
    /// A provided callback pair and context must uphold [`Allocator::from_callbacks`]
    /// for the entire lifetime of the resulting configuration and its allocations.
    pub(crate) unsafe fn resolve_allocator<'a>(&mut self) -> Option<Allocator<'a>> {
        if self.zalloc.is_none() || self.zfree.is_none() {
            self.configure_allocator(crate::allocate::DEFAULT_ALLOCATOR?);
        }
        // SAFETY: the caller guarantees custom callbacks; otherwise the pair
        // above came from a trusted built-in allocator.
        Some(unsafe { Allocator::from_callbacks(self.zalloc?, self.zfree?, self.opaque) })
    }
}

// // zlib stores Adler-32 and CRC-32 checksums in unsigned long; zlib-ng uses uint32_t.
pub type z_size = c_ulong;
pub type z_checksum = c_ulong;

// Opaque to C callers: only a pointer to this zero-sized, private
// representation crosses the ABI. Its actual allocation is the internal
// inflate or deflate state, never an instance of this marker.
#[repr(C)]
pub struct internal_state {
    _private: [u8; 0],
}

#[cfg(feature = "__internal-api")]
pub const Z_NO_FLUSH: c_int = 0;
#[cfg(feature = "__internal-api")]
pub const Z_PARTIAL_FLUSH: c_int = 1;
#[cfg(feature = "__internal-api")]
pub const Z_SYNC_FLUSH: c_int = 2;
#[cfg(feature = "__internal-api")]
pub const Z_FULL_FLUSH: c_int = 3;
#[cfg(feature = "__internal-api")]
pub const Z_FINISH: c_int = 4;
#[cfg(feature = "__internal-api")]
pub const Z_BLOCK: c_int = 5;
#[cfg(feature = "__internal-api")]
pub const Z_TREES: c_int = 6;

#[cfg(feature = "__internal-api")]
pub const Z_OK: c_int = 0;
#[cfg(feature = "__internal-api")]
pub const Z_STREAM_END: c_int = 1;
#[cfg(feature = "__internal-api")]
pub const Z_NEED_DICT: c_int = 2;
#[cfg(feature = "__internal-api")]
pub const Z_ERRNO: c_int = -1;
#[cfg(feature = "__internal-api")]
pub const Z_STREAM_ERROR: c_int = -2;
#[cfg(feature = "__internal-api")]
pub const Z_DATA_ERROR: c_int = -3;
#[cfg(feature = "__internal-api")]
pub const Z_MEM_ERROR: c_int = -4;
#[cfg(feature = "__internal-api")]
pub const Z_BUF_ERROR: c_int = -5;
#[cfg(feature = "__internal-api")]
pub const Z_VERSION_ERROR: c_int = -6;

#[cfg(feature = "__internal-api")]
pub const Z_NO_COMPRESSION: c_int = 0;
pub const Z_BEST_SPEED: c_int = 1;
pub const Z_BEST_COMPRESSION: c_int = 9;
pub const Z_DEFAULT_COMPRESSION: c_int = -1;

pub const Z_DEFLATED: c_int = 8;

#[cfg(any(test, feature = "__internal-api"))]
pub const Z_BINARY: c_int = 0;
#[cfg(any(test, feature = "__internal-api"))]
pub const Z_TEXT: c_int = 1;
#[cfg(feature = "__internal-api")]
pub const Z_ASCII: c_int = Z_TEXT; /* for compatibility with 1.2.2 and earlier */
pub const Z_UNKNOWN: c_int = 2;

#[cfg(feature = "__internal-api")]
pub const Z_FILTERED: c_int = 1;
#[cfg(feature = "__internal-api")]
pub const Z_HUFFMAN_ONLY: c_int = 2;
#[cfg(feature = "__internal-api")]
pub const Z_RLE: c_int = 3;
#[cfg(feature = "__internal-api")]
pub const Z_FIXED: c_int = 4;
#[cfg(feature = "__internal-api")]
pub const Z_DEFAULT_STRATEGY: c_int = 0;

#[cfg(feature = "__internal-api")]
pub type gz_headerp = *mut gz_header;

/// gzip header information passed to and from zlib routines.
/// See RFC 1952 for more details on the meanings of these fields.
#[derive(Debug)]
#[repr(C)]
pub struct gz_header {
    /// true if compressed data believed to be text
    pub text: i32,
    /// modification time
    pub time: c_ulong,
    /// extra flags (not used when writing a gzip file)
    pub xflags: i32,
    /// operating system
    pub os: i32,
    /// pointer to extra field or NULL if none
    pub extra: *mut u8,
    /// extra field length (valid if extra != NULL)
    pub extra_len: u32,
    /// space at extra (only when reading header)
    pub extra_max: u32,
    /// pointer to zero-terminated file name or NULL
    pub name: *mut u8,
    /// space at name (only when reading header)
    pub name_max: u32,
    /// pointer to zero-terminated comment or NULL
    pub comment: *mut u8,
    /// space at comment (only when reading header)
    pub comm_max: u32,
    /// true if there was or will be a header crc
    pub hcrc: i32,
    /// true when done reading gzip header (not used when writing a gzip file)
    pub done: i32,
}

impl Default for gz_header {
    fn default() -> Self {
        Self {
            text: 0,
            time: 0,
            xflags: 0,
            os: 0,
            extra: core::ptr::null_mut(),
            extra_len: 0,
            extra_max: 0,
            name: core::ptr::null_mut(),
            name_max: 0,
            comment: core::ptr::null_mut(),
            comm_max: 0,
            hcrc: 0,
            done: 0,
        }
    }
}

impl gz_header {
    // based on the spec https://www.ietf.org/rfc/rfc1952.txt
    //
    //   0 - FAT filesystem (MS-DOS, OS/2, NT/Win32)
    //   1 - Amiga
    //   2 - VMS (or OpenVMS)
    //   3 - Unix
    //   4 - VM/CMS
    //   5 - Atari TOS
    //   6 - HPFS filesystem (OS/2, NT)
    //   7 - Macintosh
    //   8 - Z-System
    //   9 - CP/M
    //  10 - TOPS-20
    //  11 - NTFS filesystem (NT)
    //  12 - QDOS
    //  13 - Acorn RISCOS
    // 255 - unknown
    pub const OS_CODE: u8 = {
        if cfg!(windows) {
            10
        } else if cfg!(target_os = "macos") {
            19
        } else {
            3 // assume Unix, matching zlib defaults
        }
    };
}
