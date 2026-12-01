use super::*;

#[derive(Clone, Copy)]
enum Codec {
    Deflate,
    Inflate,
    Back,
}

impl Codec {
    /// # Safety
    /// The stream must be fresh with valid allocator callbacks, and the window
    /// must remain live until teardown for callback inflate.
    unsafe fn init(self, stream: &mut z_stream, window: &mut [u8; 256]) -> c_int {
        let version = zlibVersion();
        let Ok(size) = c_int::try_from(core::mem::size_of::<z_stream>()) else {
            return Z_VERSION_ERROR;
        };
        // SAFETY: the fixture caller supplies the fresh stream and live callback window.
        unsafe {
            match self {
                Self::Deflate => deflateInit_(stream, 6, version, size),
                Self::Inflate => inflateInit_(stream, version, size),
                Self::Back => inflateBackInit_(stream, 8, window.as_mut_ptr(), version, size),
            }
        }
    }

    /// # Safety
    /// The stream must have been successfully initialized by this codec.
    unsafe fn end(self, stream: &mut z_stream) -> c_int {
        // SAFETY: the caller guarantees a live state of the matching kind.
        unsafe {
            match self {
                Self::Deflate => deflateEnd(stream),
                Self::Inflate => inflateEnd(stream),
                Self::Back => inflateBackEnd(stream),
            }
        }
    }
}

const CODECS: [Codec; 3] = [Codec::Deflate, Codec::Inflate, Codec::Back];

fn assert_callbacks(stream: &z_stream, expected: zlib_rs::allocate::Allocator<'_>) {
    assert!(stream
        .zalloc
        .is_some_and(|cb| core::ptr::fn_addr_eq(cb, expected.zalloc())));
    assert!(stream
        .zfree
        .is_some_and(|cb| core::ptr::fn_addr_eq(cb, expected.zfree())));
    assert_eq!(stream.opaque, expected.opaque());
}

#[test]
fn allocator_policy_uses_abi_features_not_core_features() {
    // An independent feature oracle: std enables the core Rust allocator even
    // when the ABI explicitly chooses C or deliberately selects no default.
    #[cfg(feature = "rust-allocator")]
    let expected = Some(zlib_rs::allocate::RUST);
    #[cfg(all(feature = "c-allocator", not(feature = "rust-allocator")))]
    let expected = Some(zlib_rs::allocate::C);
    #[cfg(not(any(feature = "c-allocator", feature = "rust-allocator")))]
    let expected: Option<zlib_rs::allocate::Allocator<'static>> = None;

    for codec in CODECS {
        let mut window = [0; 256];
        let mut stream = z_stream::default();
        assert!(stream.zalloc.is_none() && stream.zfree.is_none());
        // SAFETY: fresh stream; callback window remains live through end.
        let code = unsafe { codec.init(&mut stream, &mut window) };
        if let Some(allocator) = expected {
            assert_eq!(code, Z_OK);
            assert_callbacks(&stream, allocator);
            // SAFETY: this codec successfully initialized the fresh stream.
            assert_eq!(unsafe { codec.end(&mut stream) }, Z_OK);
        } else {
            assert_eq!(code, Z_STREAM_ERROR);
            assert!(stream.state.is_null());
        }
    }

    let input = b"explicit allocator policy";
    let mut output = [0u8; 128];
    let mut size = output.len();
    // SAFETY: input and output are disjoint live slices, size is writable.
    let code = unsafe {
        compress2_z(
            output.as_mut_ptr(),
            &raw mut size,
            input.as_ptr(),
            input.len(),
            6,
        )
    };
    if expected.is_some() {
        assert_eq!(code, Z_OK);
        let mut restored = [0; 64];
        let mut restored_size = restored.len();
        // SAFETY: the encoded prefix is initialized; destination is disjoint and writable.
        let code = unsafe {
            uncompress_z(
                restored.as_mut_ptr(),
                &raw mut restored_size,
                output.as_ptr(),
                size,
            )
        };
        assert_eq!(code, Z_OK);
        assert_eq!(&restored[..restored_size], input);
    } else {
        assert_eq!(code, Z_STREAM_ERROR);
        assert_eq!(size, 0);
    }
}

unsafe extern "C" fn counted_failure(opaque: *mut c_void, _: uInt, _: uInt) -> *mut c_void {
    // SAFETY: the fixture supplies a live exclusive counter.
    unsafe { *opaque.cast::<usize>() += 1 };
    core::ptr::null_mut()
}

unsafe extern "C" fn release_failure(_: *mut c_void, _: *mut c_void) {}

fn failing_allocator(calls: &mut usize) -> zlib_rs::allocate::Allocator<'_> {
    // SAFETY: the returned configuration cannot outlive the exclusive counter
    // borrow; allocation always fails, so there is no allocation to release.
    unsafe {
        zlib_rs::allocate::Allocator::from_callbacks(
            counted_failure,
            release_failure,
            core::ptr::from_mut(calls).cast(),
        )
    }
}

#[test]
fn allocator_policy_preserves_custom_callbacks() {
    for codec in CODECS {
        let mut calls = 0usize;
        let mut window = [0; 256];
        let mut stream = z_stream::default();
        let custom = failing_allocator(&mut calls);
        stream.configure_allocator(custom);
        // SAFETY: validated custom callbacks, fresh state, live window.
        assert_eq!(unsafe { codec.init(&mut stream, &mut window) }, Z_MEM_ERROR);
        assert_callbacks(&stream, custom);
        assert_eq!(calls, 1);
        assert!(stream.state.is_null());
    }
}

#[test]
fn allocator_policy_one_shot_compression_uses_explicit_callbacks() {
    let mut calls = 0usize;
    let mut output = [MaybeUninit::uninit(); 128];
    let (produced, status) = zlib_rs::deflate::compress_with_flush(
        &mut output,
        b"caller-selected allocator",
        DeflateConfig::default(),
        DeflateFlush::Finish,
        Some(failing_allocator(&mut calls)),
    );
    assert_eq!(status, ReturnCode::MemError);
    assert_eq!(produced, []);
    assert_eq!(calls, 1);
}

#[test]
fn allocator_policy_one_shot_inflate_is_allocation_free() {
    // RFC 1950 wrapper around an empty final fixed-Huffman DEFLATE block.
    let encoded = [0x78, 0x9c, 0x03, 0, 0, 0, 0, 1];
    let mut output = [0u8; 1];
    let mut size = output.len();
    assert_eq!(
        // SAFETY: the input, output and length are live and disjoint.
        unsafe {
            uncompress_z(
                output.as_mut_ptr(),
                &raw mut size,
                encoded.as_ptr(),
                encoded.len(),
            )
        },
        Z_OK
    );
    assert_eq!(size, 0);
}
