use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Codec {
    Deflate,
    Inflate,
    Back,
}

impl Codec {
    /// # Safety
    /// The stream must be fresh with valid allocator callbacks, and the window
    /// must remain live until teardown for callback inflate.
    unsafe fn init(self, stream: z_streamp, window: &mut [u8; 256]) -> c_int {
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
    /// A non-null stream must have initialized library-owned fields and a
    /// null or live library-owned state pointer of any codec kind.
    unsafe fn end(self, stream: z_streamp) -> c_int {
        // SAFETY: the caller guarantees initialized shell fields and a null or
        // live library-owned state; each end operation checks its codec kind.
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
    assert!(
        stream
            .zalloc
            .is_some_and(|cb| core::ptr::fn_addr_eq(cb, expected.zalloc()))
    );
    assert!(
        stream
            .zfree
            .is_some_and(|cb| core::ptr::fn_addr_eq(cb, expected.zfree()))
    );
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
        let code = unsafe { codec.init(&raw mut stream, &mut window) };
        if let Some(allocator) = expected {
            assert_eq!(code, Z_OK);
            assert_callbacks(&stream, allocator);
            // SAFETY: this codec successfully initialized the fresh stream.
            assert_eq!(unsafe { codec.end(&raw mut stream) }, Z_OK);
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
        assert_eq!(
            // SAFETY: validated custom callbacks, fresh state, live window.
            unsafe { codec.init(&raw mut stream, &mut window) },
            Z_MEM_ERROR
        );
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

#[cfg(any(feature = "c-allocator", feature = "rust-allocator"))]
mod partial_abi {
    use super::*;
    use core::ptr::{null, null_mut};

    fn fresh_storage() -> MaybeUninit<z_stream> {
        let mut storage = MaybeUninit::<z_stream>::uninit();
        let raw = storage.as_mut_ptr();
        // SAFETY: initialize only the allocator fields of writable storage.
        unsafe {
            (&raw mut (*raw).zalloc).write(None);
            (&raw mut (*raw).zfree).write(None);
            (&raw mut (*raw).opaque).write(null_mut());
        }
        storage
    }

    struct TeardownContext {
        raw: z_streamp,
        codec: Codec,
        base: zlib_rs::allocate::Allocator<'static>,
        allocation_size: usize,
        reject_allocation: bool,
        allocations: usize,
        frees: usize,
        detached: bool,
        repeated_end: c_int,
    }

    unsafe extern "C" fn teardown_alloc(
        opaque: *mut c_void,
        items: uInt,
        size: uInt,
    ) -> *mut c_void {
        // SAFETY: the fixture supplies this live exclusive context through all callbacks.
        let context = unsafe { &mut *opaque.cast::<TeardownContext>() };
        let Some(bytes) = (items as usize).checked_mul(size as usize) else {
            return null_mut();
        };
        context.allocations += 1;
        if context.reject_allocation {
            return null_mut();
        }
        context.allocation_size = bytes;
        // SAFETY: the built-in allocator accepts the same allocation request.
        unsafe { (context.base.zalloc())(context.base.opaque(), items, size) }
    }

    unsafe extern "C" fn teardown_free(opaque: *mut c_void, pointer: *mut c_void) {
        // SAFETY: the fixture context is live and no other access overlaps the callback.
        let context = unsafe { &mut *opaque.cast::<TeardownContext>() };
        context.frees += 1;
        // SAFETY: this is the original live C shell, whose state field is initialized.
        context.detached = unsafe { (&raw const (*context.raw).state).read().is_null() };
        if context.detached {
            // SAFETY: the original shell is detached and no typed borrow survives;
            // the repeated end must reject it without another callback.
            context.repeated_end = unsafe { context.codec.end(context.raw) };
        }
        // The raw Rust free callback needs the original allocation size;
        // the C free callback ignores its opaque argument.
        let size = &raw mut context.allocation_size;
        // SAFETY: the matching allocator returned this exact pointer and size.
        unsafe { (context.base.zfree())(size.cast(), pointer) };
    }

    #[test]
    fn partial_abi_detaches_before_custom_free_and_repeated_end() {
        #[cfg(feature = "rust-allocator")]
        let base = zlib_rs::allocate::RUST;
        #[cfg(all(feature = "c-allocator", not(feature = "rust-allocator")))]
        let base = zlib_rs::allocate::C;
        for codec in CODECS {
            let mut storage = fresh_storage();
            let raw = storage.as_mut_ptr();
            let mut context = TeardownContext {
                raw,
                codec,
                base,
                allocation_size: 0,
                reject_allocation: false,
                allocations: 0,
                frees: 0,
                detached: false,
                repeated_end: Z_OK,
            };
            let mut window = [0; 256];
            // SAFETY: the context, shell and callback history remain live and
            // exclusive. Only the required fields are initialized before init.
            unsafe {
                (&raw mut (*raw).zalloc).write(Some(teardown_alloc));
                (&raw mut (*raw).zfree).write(Some(teardown_free));
                (&raw mut (*raw).opaque).write((&raw mut context).cast());
                if codec == Codec::Inflate {
                    (&raw mut (*raw).next_in).write(null());
                    (&raw mut (*raw).avail_in).write(0);
                }
                assert_eq!(codec.init(raw, &mut window), Z_OK);
                assert_eq!(codec.end(raw), Z_OK);
                assert!((*raw).state.is_null());
                assert_eq!(codec.end(raw), Z_STREAM_ERROR);
            }
            assert_eq!(context.allocations, 1);
            assert_eq!(context.frees, 1);
            assert!(context.detached);
            assert_eq!(context.repeated_end, Z_STREAM_ERROR);
        }
    }

    #[test]
    fn partial_abi_failed_copy_does_not_publish_destination() {
        #[cfg(feature = "rust-allocator")]
        let base = zlib_rs::allocate::RUST;
        #[cfg(all(feature = "c-allocator", not(feature = "rust-allocator")))]
        let base = zlib_rs::allocate::C;
        for codec in [Codec::Deflate, Codec::Inflate] {
            let mut source = z_stream::default();
            let raw = &raw mut source;
            let mut context = TeardownContext {
                raw,
                codec,
                base,
                allocation_size: 0,
                reject_allocation: false,
                allocations: 0,
                frees: 0,
                detached: false,
                repeated_end: Z_OK,
            };
            let ctx = &raw mut context;
            let mut destination = MaybeUninit::<z_stream>::uninit();
            let target = destination.as_mut_ptr();
            let mut window = [0; 256];
            // SAFETY: the source is fresh with a matching live callback context;
            // destination is separate writable shell storage. Its bytes need
            // not represent a valid z_stream until a successful copy publishes it.
            unsafe {
                (*raw).zalloc = Some(teardown_alloc);
                (*raw).zfree = Some(teardown_free);
                (*raw).opaque = ctx.cast();
                assert_eq!(codec.init(raw, &mut window), Z_OK);
                let state = (*raw).state;
                (*ctx).reject_allocation = true;
                target.cast::<u8>().write_bytes(0xa5, size_of::<z_stream>());
                let status = match codec {
                    Codec::Deflate => deflateCopy(target, raw),
                    Codec::Inflate => inflateCopy(target, raw),
                    Codec::Back => Z_STREAM_ERROR,
                };
                assert_eq!(status, Z_MEM_ERROR);
                assert_eq!((*raw).state, state);
                // The failed operation must not touch any destination byte.
                let bytes = core::slice::from_raw_parts(target.cast::<u8>(), size_of::<z_stream>());
                assert!(bytes.iter().all(|&byte| byte == 0xa5));
                assert_eq!((*ctx).allocations, 2);
                assert_eq!((*ctx).frees, 0);
                let reset = match codec {
                    Codec::Deflate => deflateReset(raw),
                    Codec::Inflate => inflateReset(raw),
                    Codec::Back => Z_STREAM_ERROR,
                };
                assert_eq!(reset, Z_OK);
                assert_eq!(codec.end(raw), Z_OK);
            }
            assert_eq!(context.frees, 1);
            assert!(context.detached);
        }
    }

    #[test]
    fn partial_abi_state_only_operations() {
        for codec in CODECS {
            let mut storage = fresh_storage();
            let raw = storage.as_mut_ptr();
            let mut window = [0; 256];
            // SAFETY: the required allocator fields are initialized, and the
            // callback window and all stream storage remain live through end.
            unsafe {
                if matches!(codec, Codec::Inflate) {
                    (&raw mut (*raw).next_in).write(null());
                    (&raw mut (*raw).avail_in).write(0);
                }
                assert_eq!(codec.init(raw, &mut window), Z_OK);
                let mut copied = MaybeUninit::<z_stream>::uninit();
                match codec {
                    Codec::Deflate => {
                        assert_eq!(deflateParams(raw, 9, Z_DEFAULT_STRATEGY), Z_OK);
                        assert_eq!(deflateSetDictionary(raw, b"history".as_ptr(), 7), Z_OK);
                        assert_eq!(deflateReset(raw), Z_OK);
                        let mut pending = MaybeUninit::<c_uint>::uninit();
                        let mut bits = MaybeUninit::<c_int>::uninit();
                        assert_eq!(
                            deflatePending(raw, pending.as_mut_ptr(), bits.as_mut_ptr()),
                            Z_OK
                        );
                        assert_eq!(pending.assume_init(), 0);
                        assert_eq!(bits.assume_init(), 0);
                        assert_eq!(deflateCopy(copied.as_mut_ptr(), raw), Z_OK);
                        assert_eq!(deflateEnd(copied.as_mut_ptr()), Z_OK);
                    }
                    Codec::Inflate => {
                        assert_eq!(inflateMark(raw), -65536);
                        assert_eq!(inflateReset(raw), Z_OK);
                        assert_eq!(inflateCopy(copied.as_mut_ptr(), raw), Z_OK);
                        assert_eq!(inflateEnd(copied.as_mut_ptr()), Z_OK);
                    }
                    Codec::Back => {}
                }
                assert_eq!(codec.end(raw), Z_OK);
            }
        }
    }

    /// Exercise both const and mutable ABI conversions, including operations
    /// that would read uninitialized cursors or free an incompatible state
    /// if validation were performed after casting to the concrete codec type.
    /// # Safety
    /// A non-null stream must have initialized library-owned fields and a
    /// null state or a live state of a different codec kind than requested.
    unsafe fn assert_rejected(raw: z_streamp, requested: Codec) {
        let mut destination = z_stream::default();
        let mut length = 137;
        let mut bits = 29;
        let mut input: Option<&'static [u8]> = Some(&[3, 0]);
        // SAFETY: the source satisfies the cross-kind stream contract; the
        // destination and optional outputs are independent, writable storage.
        unsafe {
            match requested {
                Codec::Deflate => {
                    assert_eq!(deflate(raw, Z_FINISH), Z_STREAM_ERROR);
                    assert_eq!(deflateReset(raw), Z_STREAM_ERROR);
                    assert_eq!(deflateResetKeep(raw), Z_STREAM_ERROR);
                    assert_eq!(deflateParams(raw, 6, Z_DEFAULT_STRATEGY), Z_STREAM_ERROR);
                    assert_eq!(deflatePrime(raw, 0, 0), Z_STREAM_ERROR);
                    assert_eq!(
                        deflatePending(raw, &raw mut length, &raw mut bits),
                        Z_STREAM_ERROR
                    );
                    assert_eq!(deflateUsed(raw, &raw mut bits), Z_STREAM_ERROR);
                    assert_eq!(
                        deflateGetDictionary(raw, null_mut(), &raw mut length),
                        Z_STREAM_ERROR
                    );
                    assert_eq!(deflateSetHeader(raw, null_mut()), Z_STREAM_ERROR);
                    assert_eq!(deflateSetDictionary(raw, b"x".as_ptr(), 1), Z_STREAM_ERROR);
                    assert_eq!(deflateTune(raw, 4, 4, 8, 4), Z_STREAM_ERROR);
                    assert_eq!(deflateCopy(&raw mut destination, raw), Z_STREAM_ERROR);
                    // Bounds deliberately return the conservative null-state
                    // result, not a signed error code.
                    assert_eq!(deflateBound_z(raw, 1000), deflateBound_z(null_mut(), 1000));
                    assert_eq!(deflateBound(raw, 1000), deflateBound(null_mut(), 1000));
                }
                Codec::Inflate => {
                    assert_eq!(inflate(raw, Z_FINISH), Z_STREAM_ERROR);
                    assert_eq!(inflateReset(raw), Z_STREAM_ERROR);
                    assert_eq!(inflateResetKeep(raw), Z_STREAM_ERROR);
                    assert_eq!(inflateReset2(raw, 15), Z_STREAM_ERROR);
                    assert_eq!(inflateSync(raw), Z_STREAM_ERROR);
                    assert_eq!(inflateSyncPoint(raw), Z_STREAM_ERROR);
                    assert_eq!(inflatePrime(raw, 0, 0), Z_STREAM_ERROR);
                    assert_eq!(
                        inflateGetDictionary(raw, null_mut(), &raw mut length),
                        Z_STREAM_ERROR
                    );
                    assert_eq!(inflateSetDictionary(raw, b"x".as_ptr(), 1), Z_STREAM_ERROR);
                    assert_eq!(inflateGetHeader(raw, null_mut()), Z_STREAM_ERROR);
                    assert_eq!(inflateValidate(raw, 1), Z_STREAM_ERROR);
                    assert_eq!(inflateUndermine(raw, 0), Z_STREAM_ERROR);
                    assert_eq!(inflateMark(raw), -65536);
                    assert_eq!(inflateCodesUsed(raw), c_ulong::MAX);
                    assert_eq!(inflateCopy(&raw mut destination, raw), Z_STREAM_ERROR);
                }
                Codec::Back => {
                    assert_eq!(
                        inflateBack(
                            raw,
                            Some(supply_empty_block),
                            (&raw mut input).cast(),
                            Some(discard_output),
                            null_mut()
                        ),
                        Z_STREAM_ERROR
                    );
                }
            }
            assert_eq!(requested.end(raw), Z_STREAM_ERROR);
        }
        assert!(destination.state.is_null());
        assert_eq!((length, bits), (137, 29));
        assert_eq!(input, Some(&[3, 0][..]));
    }

    #[test]
    fn partial_abi_rejects_all_cross_codec_operations() {
        for actual in CODECS {
            let mut storage = fresh_storage();
            let raw = storage.as_mut_ptr();
            let mut window = [0; 256];
            // SAFETY: allocator fields and inflate's required input fields
            // are initialized, and all owned storage stays live. Wrong-kind
            // operations reject before reading any unused cursor fields.
            unsafe {
                if actual == Codec::Inflate {
                    (&raw mut (*raw).next_in).write(null());
                    (&raw mut (*raw).avail_in).write(0);
                }
                assert_eq!(actual.init(raw, &mut window), Z_OK);
                let state = (*raw).state;
                let original = (
                    (*raw).total_in,
                    (*raw).total_out,
                    (*raw).adler,
                    (*raw).data_type,
                    (*raw).msg,
                );
                for requested in CODECS {
                    if requested != actual {
                        assert_rejected(raw, requested);
                        assert_eq!((*raw).state, state);
                        assert_eq!(
                            (
                                (*raw).total_in,
                                (*raw).total_out,
                                (*raw).adler,
                                (*raw).data_type,
                                (*raw).msg
                            ),
                            original
                        );
                    }
                }
                // A failed cross-codec call must leave the legitimate state
                // usable. Reset and copy must preserve its discriminator.
                let mut copied = MaybeUninit::<z_stream>::uninit();
                let copy = copied.as_mut_ptr();
                match actual {
                    Codec::Deflate => {
                        assert_eq!(deflateReset(raw), Z_OK);
                        assert_eq!(deflateCopy(copy, raw), Z_OK);
                    }
                    Codec::Inflate => {
                        assert_eq!(inflateReset(raw), Z_OK);
                        assert_eq!(inflateCopy(copy, raw), Z_OK);
                    }
                    Codec::Back => {}
                }
                if actual != Codec::Back {
                    for requested in CODECS {
                        if requested != actual {
                            assert_rejected(copy, requested);
                        }
                    }
                    assert_eq!(actual.end(copy), Z_OK);
                }
                assert_eq!(actual.end(raw), Z_OK);
                assert!((*raw).state.is_null());
                for requested in CODECS {
                    assert_rejected(raw, requested);
                }
            }
        }
        for requested in CODECS {
            // SAFETY: null stream pointers are valid rejected inputs for every
            // operation exercised by this fixture.
            unsafe { assert_rejected(null_mut(), requested) };
        }
    }

    #[test]
    fn partial_abi_rejects_overlapping_streaming_buffers() {
        for codec in [Codec::Deflate, Codec::Inflate] {
            let mut raw = z_stream::default();
            let shell = &raw mut raw;
            let mut window = [0; 256];
            let mut bytes = [0x5a; 128];
            let buffer = bytes.as_mut_ptr();
            // SAFETY: the initialized shell and state stay live, and the
            // rejected byte spans are not accessed by either codec. All
            // legitimate spans are backed by the local byte array.
            unsafe {
                assert_eq!(codec.init(shell, &mut window), Z_OK);
                let state = (*shell).state.cast::<u8>();
                let pairs = [
                    (buffer, buffer),
                    (buffer, buffer.add(16)),
                    (buffer.add(16), buffer),
                    (shell.cast::<u8>(), buffer),
                    (buffer, shell.cast::<u8>()),
                    (state, buffer),
                    (buffer, state),
                    (core::ptr::without_provenance_mut::<u8>(usize::MAX), buffer),
                ];
                for (input, output) in pairs {
                    (*shell).next_in = input;
                    (*shell).avail_in = 32;
                    (*shell).next_out = output;
                    (*shell).avail_out = 32;
                    let code = match codec {
                        Codec::Deflate => deflate(shell, Z_NO_FLUSH),
                        Codec::Inflate => inflate(shell, Z_NO_FLUSH),
                        Codec::Back => Z_STREAM_ERROR,
                    };
                    assert_eq!(code, Z_STREAM_ERROR);
                    assert_eq!((*shell).total_in, 0);
                    assert_eq!((*shell).total_out, 0);
                    assert_eq!((*shell).avail_in, 32);
                    assert_eq!((*shell).avail_out, 32);
                    assert_eq!((*shell).state.cast::<u8>(), state);
                }
                if codec == Codec::Inflate {
                    for input in [
                        shell.cast::<u8>(),
                        state,
                        core::ptr::without_provenance_mut::<u8>(usize::MAX),
                    ] {
                        (*shell).next_in = input;
                        (*shell).avail_in = 32;
                        assert_eq!(inflateSync(shell), Z_STREAM_ERROR);
                        assert_eq!((*shell).total_in, 0);
                    }
                }
                assert_eq!(codec.end(shell), Z_OK);
            }
            assert_eq!(bytes, [0x5a; 128]);
        }
    }

    #[test]
    fn partial_abi_rejects_overlapping_copy_shells() {
        for codec in [Codec::Deflate, Codec::Inflate] {
            let mut shells = [z_stream::default(); 2];
            let mut window = [0; 256];
            let raw = shells.as_mut_ptr();
            // SAFETY: both candidate destinations are aligned writable extents
            // in the two-shell allocation. The API rejects overlapping shells
            // before borrowing either; the disjoint destination starts fresh.
            unsafe {
                assert_eq!(codec.init(raw, &mut window), Z_OK);
                let state = (*raw).state;
                let overlapping = raw
                    .cast::<u8>()
                    .add(core::mem::align_of::<z_stream>())
                    .cast();
                let copy = |dest| match codec {
                    Codec::Deflate => deflateCopy(dest, raw),
                    Codec::Inflate => inflateCopy(dest, raw),
                    Codec::Back => Z_STREAM_ERROR,
                };
                assert_eq!(copy(raw), Z_STREAM_ERROR);
                assert_eq!(copy(overlapping), Z_STREAM_ERROR);
                assert_eq!((*raw).state, state);
                assert_eq!(copy(raw.add(1)), Z_OK);
                assert_ne!((*raw.add(1)).state, state);
                assert_eq!(codec.end(raw.add(1)), Z_OK);
                assert_eq!(codec.end(raw), Z_OK);
            }
        }
    }

    macro_rules! one_shot_geometry {
        ($name:ident, $length:ty, $compress:ident, $uncompress:ident) => {
            #[test]
            fn $name() {
                let mut storage = [0u8; 128];
                let ptr = storage.as_mut_ptr();
                let mut capacity: $length = 64;
                let mut length: $length = 32;
                let mut shared: $length = 16;
                let mut embedded: [$length; 8] = [16; 8];
                let embedded_ptr = embedded.as_mut_ptr();
                // SAFETY: the invalid geometries are rejected before creating
                // references; all length objects are live and initialized.
                // Non-overlapping byte extents refer to live fixture storage.
                unsafe {
                    for offset in [0, 16, 63] {
                        assert_eq!(
                            $compress(ptr, &raw mut capacity, ptr.add(offset), length, 6),
                            Z_STREAM_ERROR
                        );
                        assert_eq!(
                            $uncompress(ptr, &raw mut capacity, ptr.add(offset), &raw mut length),
                            Z_STREAM_ERROR
                        );
                    }
                    assert_eq!(
                        $uncompress(ptr, &raw mut shared, ptr.add(64), &raw mut shared),
                        Z_STREAM_ERROR
                    );
                    assert_eq!(
                        $compress(embedded_ptr.cast(), embedded_ptr, ptr, length, 6),
                        Z_STREAM_ERROR
                    );
                    assert_eq!(
                        $uncompress(ptr, &raw mut capacity, embedded_ptr.cast(), embedded_ptr),
                        Z_STREAM_ERROR
                    );
                    let mut impossible = <$length>::MAX;
                    if size_of::<$length>() >= size_of::<usize>() {
                        assert_eq!(
                            $compress(ptr, &raw mut impossible, ptr.add(64), length, 6),
                            Z_STREAM_ERROR
                        );
                        assert_eq!(
                            $uncompress(ptr, &raw mut impossible, ptr.add(64), &raw mut length),
                            Z_STREAM_ERROR
                        );
                        assert_eq!(impossible, <$length>::MAX);
                    }
                    assert_eq!((capacity, length, shared), (64, 32, 16));
                    assert_eq!(embedded, [16; 8]);
                    assert_eq!(storage, [0; 128]);
                }
                storage[..64].fill(42);
                let ptr = storage.as_mut_ptr();
                // SAFETY: the adjacent source and destination extents are
                // disjoint and live, as are both initialized length objects.
                unsafe {
                    capacity = 64;
                    assert_eq!($compress(ptr.add(64), &raw mut capacity, ptr, 64, 6), Z_OK);
                    length = capacity;
                    capacity = 64;
                    assert_eq!(
                        $uncompress(ptr, &raw mut capacity, ptr.add(64), &raw mut length),
                        Z_OK
                    );
                    assert_eq!(capacity, 64);
                    // A zero-size input occupies no bytes even when its
                    // pointer equals the destination pointer.
                    capacity = 64;
                    assert_eq!(
                        $compress(ptr.add(64), &raw mut capacity, ptr.add(64), 0, 6),
                        Z_OK
                    );
                    length = capacity;
                    capacity = 0;
                    assert_eq!(
                        $uncompress(null_mut(), &raw mut capacity, ptr.add(64), &raw mut length),
                        Z_OK
                    );
                    assert_eq!(capacity, 0);
                }
                assert_eq!(&storage[..64], &[42; 64]);
            }
        };
    }

    one_shot_geometry!(
        partial_abi_native_one_shot_geometry,
        usize,
        compress2_z,
        uncompress2_z
    );
    one_shot_geometry!(
        partial_abi_c_width_one_shot_geometry,
        c_ulong,
        compress2,
        uncompress2
    );

    #[test]
    fn partial_abi_preserves_preconfigured_buffers() {
        let mut storage = fresh_storage();
        let raw = storage.as_mut_ptr();
        let input = [
            0x78u8, 0x9c, 0x4b, 0x4c, 0x4a, 0x06, 0x00, 0x02, 0x4d, 0x01, 0x27,
        ];
        let mut output = [0u8; 3];
        let output_ptr = output.as_mut_ptr();
        let mut window = [0; 256];
        // SAFETY: the cursor fields describe disjoint live buffers and the
        // allocator fields are initialized by fresh_storage.
        unsafe {
            (&raw mut (*raw).next_in).write(input.as_ptr());
            (&raw mut (*raw).avail_in).write(11);
            (&raw mut (*raw).next_out).write(output_ptr);
            (&raw mut (*raw).avail_out).write(3);
            assert_eq!(Codec::Inflate.init(raw, &mut window), Z_OK);
            assert_eq!((*raw).next_in, input.as_ptr());
            assert_eq!((*raw).avail_in, 11);
            assert_eq!((*raw).next_out, output_ptr);
            assert_eq!((*raw).avail_out, 3);
            assert_eq!(inflate(raw, Z_FINISH), Z_STREAM_END);
            assert_eq!((*raw).total_out, 3);
            assert_eq!(inflateEnd(raw), Z_OK);
        }
        assert_eq!(&output, b"abc");
    }

    unsafe extern "C" fn supply_empty_block(desc: *mut c_void, output: *mut *const u8) -> c_uint {
        // SAFETY: the descriptor refers to the test's exclusive live Option,
        // and the callback provides writable storage for its returned pointer.
        unsafe {
            let Some(bytes) = (*desc.cast::<Option<&'static [u8]>>()).take() else {
                return 0;
            };
            output.write(bytes.as_ptr());
            2
        }
    }

    const unsafe extern "C" fn discard_output(_: *mut c_void, _: *mut u8, _: c_uint) -> c_int {
        0
    }

    #[test]
    fn partial_abi_back_null_input() {
        let mut storage = fresh_storage();
        let raw = storage.as_mut_ptr();
        let mut window = [0; 256];
        let mut input: Option<&'static [u8]> = Some(&[0x03, 0x00]);
        // SAFETY: the callback window and descriptor remain live. A null
        // next_in allows leaving avail_in and the unused output pair unset.
        unsafe {
            assert_eq!(Codec::Back.init(raw, &mut window), Z_OK);
            (&raw mut (*raw).next_in).write(null());
            assert_eq!(
                inflateBack(
                    raw,
                    Some(supply_empty_block),
                    (&raw mut input).cast(),
                    Some(discard_output),
                    null_mut()
                ),
                Z_STREAM_END
            );
            assert_eq!(inflateBackEnd(raw), Z_OK);
        }
        assert_eq!(input, None);
    }
}
