/// Width-correct C ABI size argument for zlib stream initializer functions.
///
/// The stream type is platform-dependent, whereas its C initializer takes
/// a signed int rather than `size_t`. Reject an incompatible target at compile
/// time instead of silently narrowing the reported structure size.
///
/// # Panics
///
/// The compile-time check fails if the stream structure cannot fit in
/// the signed C integer field required by the initialization ABI.
#[must_use = "The size is needed to validate the ABI version."]
pub const fn abi_z_stream_size() -> core::ffi::c_int {
    // Evaluate the bound at compile time, even if callers invoke this
    // function from non-const test code.
    const ABI_SIZE: core::ffi::c_int = {
        const SIZE: usize = core::mem::size_of::<libz_rs_sys::z_stream>();
        assert!(SIZE <= core::ffi::c_int::MAX as usize);
        let bytes = SIZE.to_le_bytes();
        core::ffi::c_int::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    };
    ABI_SIZE
}

pub mod chunked_inflate;
#[cfg(test)]
mod deflate;
pub mod end_to_end;
#[cfg(test)]
#[cfg(feature = "gz")]
mod gz;
mod helpers;
#[cfg(test)]
mod infback;
#[cfg(test)]
mod inflate;
#[cfg(test)]
mod stable;
#[cfg(test)]
mod zlib_ng_cve;

#[cfg(test)]
pub mod ng_ffi {
    pub use libz_sys::*;

    // SAFETY: declarations match the linked C library's ABI and types.
    unsafe extern "C" {
        pub fn inflateCodesUsed(strm: *mut z_stream) -> core::ffi::c_ulong;

        pub fn inflateValidate(strm: *mut z_stream, check: i32) -> core::ffi::c_int;

        pub fn deflateResetKeep(strm: *mut z_stream) -> core::ffi::c_int;

        pub fn deflateGetDictionary(
            strm: *const z_stream,
            dictionary: *mut core::ffi::c_uchar,
            dictLength: *mut core::ffi::c_uint,
        ) -> core::ffi::c_int;

        pub fn inflateGetDictionary(
            strm: *const z_stream,
            dictionary: *mut core::ffi::c_uchar,
            dictLength: *mut core::ffi::c_uint,
        ) -> core::ffi::c_int;

        pub fn uncompress2(
            dest: *mut u8,
            destLen: *mut core::ffi::c_ulong,
            source: *const u8,
            sourceLen: *mut core::ffi::c_ulong,
        ) -> core::ffi::c_int;

        pub fn crc32_z(
            crc: core::ffi::c_ulong,
            buf: *const Bytef,
            len: libz_rs_sys::size_t,
        ) -> core::ffi::c_ulong;

        pub fn crc32_combine64(
            crc1: core::ffi::c_ulong,
            crc2: core::ffi::c_ulong,
            len2: libz_rs_sys::z_off64_t,
        ) -> core::ffi::c_ulong;

        pub fn crc32_combine_gen(len2: z_off_t) -> core::ffi::c_ulong;

        pub fn crc32_combine_op(
            crc1: core::ffi::c_ulong,
            crc2: core::ffi::c_ulong,
            op: core::ffi::c_ulong,
        ) -> core::ffi::c_ulong;

        pub fn adler32_z(
            crc: core::ffi::c_ulong,
            buf: *const Bytef,
            len: libz_rs_sys::size_t,
        ) -> core::ffi::c_ulong;

        pub fn adler32_combine64(
            adler1: core::ffi::c_ulong,
            adler2: core::ffi::c_ulong,
            len2: libz_rs_sys::z_off64_t,
        ) -> core::ffi::c_ulong;

        pub fn get_crc_table() -> *const [u32; 256];

        pub fn gzbuffer(file: gzFile, size: core::ffi::c_uint) -> core::ffi::c_int;

        pub fn gzprintf(
            file: gzFile,
            format: *const core::ffi::c_char,
            va: ...
        ) -> core::ffi::c_int;
    }
}

#[cfg(test)]
#[macro_export]
macro_rules! assert_eq_rs_ng {
    ($ng:expr, $rs:expr) => {{
        #[cfg(not(miri))]
        let _ng = {
            use $crate::ng_ffi::*;
            $ng
        };

        let _rs = {
            use libz_rs_sys::*;
            $rs
        };

        #[cfg(not(miri))]
        assert_eq!(_rs, _ng);

        _rs
    }};
    ($both:expr) => {
        $crate::assert_eq_rs_ng!($both, $both)
    };
}

/// Evaluate both compressors without requiring their valid DEFLATE encodings
/// to be byte-identical. Callers must verify both decompress correctly.
#[cfg(test)]
#[macro_export]
macro_rules! evaluate_rs_ng {
    ($ng:expr, $rs:expr) => {{
        #[cfg(not(miri))]
        let ng = {
            use $crate::ng_ffi::*;
            Some($ng)
        };
        #[cfg(miri)]
        let ng = None;
        let rs = {
            use libz_rs_sys::*;
            $rs
        };
        (rs, ng)
    }};
    ($both:expr) => {
        $crate::evaluate_rs_ng!($both, $both)
    };
}

/// a bit of a sanity check that nothing weird happened with symbol resolution
#[cfg(not(miri))]
#[cfg(test)]
#[test]
fn zlib_rs_is_not_zlib_ng() -> Result<(), std::str::Utf8Error> {
    use std::ffi::CStr;

    // SAFETY: zlibVersion returns a valid static NUL-terminated version string from each ABI.
    unsafe {
        let rs = CStr::from_ptr(libz_rs_sys::zlibVersion());
        assert!(rs.to_str()?.contains("zlib-rs"));

        let ng = CStr::from_ptr(libz_sys::zlibVersion());
        assert!(ng.to_str()?.contains("zlib-ng"));
    }
    Ok(())
}

/// a bit of a sanity check that nothing weird happened with symbol resolution
#[cfg(not(miri))]
#[cfg(test)]
#[test]
fn flags() {
    // SAFETY: both zero-argument C ABI functions return scalar compile flags only.
    unsafe {
        let rs = libz_rs_sys::zlibCompileFlags();
        let ng = libz_sys::zlibCompileFlags();

        // the first 8 bits store the size of various types
        assert_eq!(rs & 0b11, ng & 0b11);
        assert_eq!((rs >> 2) & 0b11, (ng >> 2) & 0b11);
        assert_eq!((rs >> 4) & 0b11, (ng >> 4) & 0b11);
        assert_eq!((rs >> 6) & 0b11, (ng >> 6) & 0b11);

        // ZLIB_DEBUG
        assert_eq!(rs & (1 << 8), ng & (1 << 8));

        // PKZIP_BUG_WORKAROUND
        assert_eq!(rs & (1 << 20), ng & (1 << 20));

        // The sprintf variant used by gzprintf
        assert_eq!(rs & (0b111 << 24), ng & (0b111 << 24));

        assert_eq!(rs, ng);
    }
}

#[cfg(test)]
mod null {
    use core::ffi::{c_char, c_int};
    use core::mem::MaybeUninit;

    use zlib_rs::{InflateFlush, ReturnCode, inflate::InflateConfig};

    #[test]
    fn adler() {
        // SAFETY: adler32 permits a null buffer and treats it as an initialization query.
        assert_eq_rs_ng!(unsafe { adler32(0, core::ptr::null(), 0) });
        // SAFETY: adler32 permits null even with a nonzero size, returning the initial checksum.
        assert_eq_rs_ng!(unsafe { adler32(1, core::ptr::null(), 0) });
        // SAFETY: this intentionally checks the null-input ABI; no buffer may be read.
        assert_eq_rs_ng!(unsafe { adler32(2, core::ptr::null(), 32) });
    }

    #[test]
    fn adler32_combine_negative() {
        // SAFETY: checksum combine consumes only scalar values, without dereferencing pointers.
        assert_eq_rs_ng!(unsafe { adler32_combine(0, 123, 16) }, {
            adler32_combine(0, 123, 16)
        });
        // SAFETY: these checksum inputs are plain integer parameters to the C ABI.
        assert_eq_rs_ng!(unsafe { adler32_combine(1, 123, 16) }, {
            adler32_combine(1, 123, 16)
        });
        // SAFETY: negative input is passed as a scalar; the implementation validates its semantics.
        assert_eq_rs_ng!(unsafe { adler32_combine(2, 123, -16) }, {
            adler32_combine(2, 123, -16)
        });
    }

    #[test]
    fn crc32() {
        // SAFETY: crc32 permits null input as a checksum initialization operation.
        assert_eq_rs_ng!(unsafe { crc32(0, core::ptr::null(), 0) });
        // SAFETY: crc32 checks a null buffer before inspecting the nonzero length.
        assert_eq_rs_ng!(unsafe { crc32(1, core::ptr::null(), 0) });
        // SAFETY: this intentionally exercises null-input handling, not a readable byte span.
        assert_eq_rs_ng!(unsafe { crc32(2, core::ptr::null(), 32) });
    }

    #[test]
    fn crc32_combine_negative() {
        // SAFETY: checksum combine operates on scalar arguments without memory access.
        assert_eq_rs_ng!(unsafe { crc32_combine(0, 123, 16) }, {
            crc32_combine(0, 123, 16)
        });
        // SAFETY: the C checksum combination API takes scalar values only.
        assert_eq_rs_ng!(unsafe { crc32_combine(1, 123, 16) }, {
            crc32_combine(1, 123, 16)
        });

        // interestingly, stock zlib just loops infinitely for this input
        // assert_eq_rs_ng!({ crc32_combine(2, 123, -16) });

        // so let's just lock in what we do
        assert_eq!(libz_rs_sys::crc32_combine(2, 123, -16), 2_171_032_315);
    }

    #[test]
    fn test_crc32_combine() {
        // crc32 uses uInt (usually 32-bit), while combine operations
        // use z_off_t (whose width may differ on LLP64 targets). A large
        // input must never be silently shortened before either C call.
        fn checked_crc_lengths(len: usize) -> Option<(core::ffi::c_uint, libz_rs_sys::z_off_t)> {
            Some((
                core::ffi::c_uint::try_from(len).ok()?,
                libz_rs_sys::z_off_t::try_from(len).ok()?,
            ))
        }

        fn test(data: &[u8]) -> bool {
            let Some(buf_len) = data.first().copied() else {
                return true;
            };
            let Some((total_uint_len, total_off_len)) = checked_crc_lengths(data.len()) else {
                return false;
            };

            let buf_size = usize::from(buf_len.max(1));

            // SAFETY: every CRC input pointer refers to a live borrowed slice
            // with its exact checked C-ABI byte count; combine consumes only scalars.
            assert_eq_rs_ng!(unsafe {
                let crc0 = 0;
                let mut crc1 = crc0;

                for chunk in data.chunks(buf_size) {
                    let Some((chunk_uint_len, chunk_off_len)) = checked_crc_lengths(chunk.len())
                    else {
                        return false;
                    };
                    let crc3 = crc32(crc0, chunk.as_ptr(), chunk_uint_len);
                    let op = crc32_combine_gen(chunk_off_len);
                    let crc4 = crc32_combine_op(crc1, crc3, op);
                    crc1 = crc32(crc1, chunk.as_ptr(), chunk_uint_len);
                    assert_eq!(crc1, crc4);
                }

                let crc2 = crc32(crc0, data.as_ptr(), total_uint_len);
                assert_eq!(crc1, crc2);

                let combine1 = crc32_combine(crc1, crc2, total_off_len);
                let combine2 = crc32_combine(crc1, crc1, total_off_len);
                assert_eq!(combine1, combine2);

                // Fast CRC32 combine must agree for both input orders.
                let op = crc32_combine_gen(total_off_len);
                let combine1 = crc32_combine_op(crc1, crc2, op);
                let combine2 = crc32_combine_op(crc2, crc1, op);
                assert_eq!(combine1, combine2);

                let combine1 = crc32_combine(crc1, crc2, total_off_len);
                let combine2 = crc32_combine_op(crc2, crc1, op);
                assert_eq!(combine1, combine2);
            });

            true
        }

        // Independent ABI limits: on a 64-bit host the offset may be able
        // to represent values that still overflow the uInt byte-count field.
        assert_eq!(checked_crc_lengths(0), Some((0, 0)));
        assert_eq!(
            checked_crc_lengths(usize::from(u16::MAX)),
            Some((u32::from(u16::MAX), libz_rs_sys::z_off_t::from(u16::MAX)))
        );
        #[cfg(target_pointer_width = "64")]
        assert_eq!(checked_crc_lengths(usize::MAX), None);

        ::quickcheck::quickcheck((|data: Vec<u8>| test(&data)) as fn(_) -> _);
    }

    #[test]
    fn uncompress() {
        let mut dest = [0; 64];
        let source = [1, 2, 3];

        // SAFETY: destination is a writable array and the malformed source remains live for this call.
        assert_eq_rs_ng!(unsafe {
            uncompress(
                dest.as_mut_ptr(),
                &mut (dest.len() as _),
                source.as_ptr(),
                source.len() as _,
            )
        });

        // this makes stock zlib segfault
        assert_eq!(
            // SAFETY: this intentionally tests rejection of a null length pointer before dereference.
            unsafe {
                libz_rs_sys::uncompress(
                    dest.as_mut_ptr(),
                    core::ptr::null_mut(),
                    source.as_ptr(),
                    source.len() as _,
                )
            },
            libz_rs_sys::Z_STREAM_ERROR
        );

        // SAFETY: the null destination is an intentional ABI error case; the source buffer is valid.
        assert_eq_rs_ng!(unsafe {
            uncompress(
                core::ptr::null_mut(),
                &mut (dest.len() as _),
                source.as_ptr(),
                source.len() as _,
            )
        });

        // SAFETY: the source pointer is intentionally null; the decoder must reject it before reading.
        assert_eq_rs_ng!(unsafe {
            uncompress(
                dest.as_mut_ptr(),
                &mut (dest.len() as _),
                core::ptr::null(),
                source.len() as _,
            )
        });

        // SAFETY: both null buffers are invalid ABI inputs that must be rejected before access.
        assert_eq_rs_ng!(unsafe {
            uncompress(
                core::ptr::null_mut(),
                &mut (dest.len() as _),
                core::ptr::null(),
                source.len() as _,
            )
        });
    }

    #[test]
    fn compress_dest_len() {
        let mut dest = [0; 64];
        let source = [1, 2, 3];

        // this makes stock zlib segfault
        assert_eq!(
            // SAFETY: this invokes the Rust C ABI with an invalid null length pointer to verify rejection.
            unsafe {
                libz_rs_sys::compress(
                    dest.as_mut_ptr(),
                    core::ptr::null_mut(),
                    source.as_ptr(),
                    source.len() as _,
                )
            },
            libz_rs_sys::Z_STREAM_ERROR
        );
    }

    #[test]
    fn compress_dest() {
        let dest = [0; 64];
        let source = [1, 2, 3];

        // SAFETY: the null output buffer is an intentional compression error case, not writable memory.
        assert_eq_rs_ng!(unsafe {
            compress(
                core::ptr::null_mut(),
                &mut (dest.len() as _),
                source.as_ptr(),
                source.len() as _,
            )
        });
    }

    #[test]
    fn compress_source() {
        let mut dest = [0; 64];
        let source = [1, 2, 3];

        // SAFETY: the source is intentionally null; the compression API must return an error before read.
        assert_eq_rs_ng!(unsafe {
            compress(
                dest.as_mut_ptr(),
                &mut (dest.len() as _),
                core::ptr::null(),
                source.len() as _,
            )
        });
    }

    #[test]
    fn compress_source_and_dest() {
        let dest = [0; 64];
        let source = [1, 2, 3];

        // SAFETY: null input and output pointers are exercised solely as a rejected ABI configuration.
        assert_eq_rs_ng!(unsafe {
            compress(
                core::ptr::null_mut(),
                &mut (dest.len() as _),
                core::ptr::null(),
                source.len() as _,
            )
        });
    }

    #[test]
    fn inflate_init() {
        // SAFETY: a null stream is an invalid initialization argument that must be rejected.
        assert_eq_rs_ng!(unsafe {
            inflateInit_(
                core::ptr::null_mut(),
                zlibVersion(),
                crate::abi_z_stream_size(),
            )
        });

        // SAFETY: the zeroed stream is writable, while the null version deliberately tests validation.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            inflateInit_(
                strm.as_mut_ptr(),
                core::ptr::null(),
                crate::abi_z_stream_size(),
            )
        });
    }

    #[test]
    fn inflate_init2() {
        // SAFETY: a null stream must produce a stream error without dereferencing it.
        assert_eq_rs_ng!(unsafe {
            inflateInit2_(
                core::ptr::null_mut(),
                15,
                zlibVersion(),
                crate::abi_z_stream_size(),
            )
        });

        // SAFETY: the stream storage is valid; the null version is rejected before use.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            inflateInit2_(
                strm.as_mut_ptr(),
                15,
                core::ptr::null(),
                crate::abi_z_stream_size(),
            )
        });
    }

    #[test]
    fn inflate() {
        // SAFETY: this tests that inflate rejects a null stream pointer before accessing it.
        assert_eq_rs_ng!(unsafe { inflate(core::ptr::null_mut(), Z_NO_FLUSH) });
    }

    #[test]
    fn inflate_end() {
        // SAFETY: this tests that inflateEnd rejects a null stream without dereferencing it.
        assert_eq_rs_ng!(unsafe { inflateEnd(core::ptr::null_mut()) });
        // SAFETY: zeroed stream storage is live; the end API checks that no state was initialized.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            inflateEnd(strm.as_mut_ptr())
        });
    }

    #[test]
    fn inflate_end_after_inflate() -> Result<(), ()> {
        use libz_rs_sys::*;
        const EXPECTED: &[u8] = b"Ferris";

        let mut output = [0xa5u8; 100];
        let input_len = core::ffi::c_uint::try_from(FERRIS_BYTES.len()).map_err(|_| ())?;
        let output_len = core::ffi::c_uint::try_from(output.len()).map_err(|_| ())?;

        // SAFETY: the initialized stream, compressed source, and writable
        // output remain alive until inflateEnd releases the stream state.
        unsafe {
            let mut storage = MaybeUninit::<z_stream>::zeroed();
            let init = inflateInit_(
                storage.as_mut_ptr(),
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(init, Z_OK);
            let stream = storage.assume_init_mut();

            stream.next_in = FERRIS_BYTES.as_ptr().cast_mut();
            stream.avail_in = input_len;
            stream.next_out = output.as_mut_ptr();
            stream.avail_out = output_len;

            assert_eq!(inflate(stream, Z_FINISH), Z_STREAM_END);
            assert_eq!(usize::try_from(stream.total_out).ok(), Some(EXPECTED.len()));
            assert_eq!(&output[..EXPECTED.len()], EXPECTED);
            assert_eq!(output[EXPECTED.len()], 0xa5);
            assert_eq!(stream.avail_in, 0);
            assert_eq!(inflateEnd(stream), Z_OK);
        }
        Ok(())
    }

    #[test]
    fn inflate_copy() {
        // SAFETY: the null copy destination is rejected; the zeroed source storage is addressable.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            inflateCopy(core::ptr::null_mut(), strm.as_mut_ptr())
        });
        // SAFETY: the null copy source is rejected before dereference; output storage is live.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            inflateCopy(strm.as_mut_ptr(), core::ptr::null_mut())
        });
    }

    #[test]
    fn inflate_get_header() {
        // SAFETY: the initialized stream/header allocations outlive these invalid-header API probes.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            let mut head = MaybeUninit::<gz_header>::zeroed();

            let init = inflateInit_(strm.as_mut_ptr(), zlibVersion(), crate::abi_z_stream_size());
            assert_eq!(init, Z_OK);

            let a = inflateGetHeader(strm.as_mut_ptr(), core::ptr::null_mut());
            let b = inflateGetHeader(core::ptr::null_mut(), head.as_mut_ptr());

            let c = inflateEnd(strm.as_mut_ptr());

            (a, b, c)
        });
    }

    const FERRIS_BYTES_GZ_NO_HEADER: [u8; 26] = [
        31, 139, 8, 0, 0, 0, 0, 0, 0, 3, 115, 75, 45, 42, 202, 44, 6, 0, 174, 148, 97, 210, 6, 0,
        0, 0,
    ];

    const FERRIS_BYTES_GZ_WITH_HEADER: &[u8] = &[
        31, 139, 8, 28, 0, 0, 0, 0, 0, 3, 6, 0, 98, 97, 110, 97, 110, 97, 97, 112, 112, 108, 101,
        0, 112, 101, 97, 114, 0, 115, 75, 45, 42, 202, 44, 6, 0, 174, 148, 97, 210, 6, 0, 0, 0,
    ];

    #[test]
    fn deflate_gzip_header_metadata_encoding() -> Result<(), ()> {
        let input = b"Ferris";
        let mut buf = [0; 64];

        let config = zlib_rs::deflate::DeflateConfig {
            window_bits: 16 + 15,
            ..Default::default()
        };

        // SAFETY: Input and gzip-header buffers remain live through the synchronous C encoder call.
        assert_eq_rs_ng!(unsafe {
            let mut extra = *b"banana\0";
            let mut name = *b"apple\0";
            let mut comment = *b"pear\0";

            let mut strm = MaybeUninit::<z_stream>::zeroed();

            let err = deflateInit2_(
                strm.as_mut_ptr(),
                config.level,
                config.method as _,
                config.window_bits,
                config.mem_level,
                config.strategy as _,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(err, Z_OK);

            let strm = strm.assume_init_mut();

            let mut header = gz_header {
                text: 0,
                time: 0,
                xflags: 0,
                os: 3,
                extra: extra.as_mut_ptr(),
                extra_len: core::ffi::c_uint::try_from(extra.len() - 1).map_err(|_| ())?,
                extra_max: 0,
                name: name.as_mut_ptr(),
                name_max: 0,
                comment: comment.as_mut_ptr(),
                comm_max: 0,
                hcrc: 0,
                done: 0,
            };

            let header_status = deflateSetHeader(strm, &raw mut header);
            assert_eq!(header_status, Z_OK);

            buf.fill(0);

            strm.next_in = input.as_ptr().cast_mut();
            strm.avail_in = core::ffi::c_uint::try_from(input.len()).map_err(|_| ())?;

            strm.next_out = buf.as_mut_ptr();
            strm.avail_out = core::ffi::c_uint::try_from(buf.len()).map_err(|_| ())?;

            let err = deflate(strm, Z_FINISH);
            assert_eq!(err, Z_STREAM_END);

            let err = deflateEnd(strm);
            assert_eq!(err, Z_OK);

            assert_eq!(
                &buf[..usize::try_from(strm.total_out).map_err(|_| ())?],
                FERRIS_BYTES_GZ_WITH_HEADER
            );
        });
        Ok(())
    }

    #[test]
    fn inflate_get_header_initialized_destinations() -> Result<(), ()> {
        let config = zlib_rs::deflate::DeflateConfig {
            window_bits: 16 + 15,
            ..Default::default()
        };

        // SAFETY: The gzip-header object and stream are live during the differential inflate test.
        assert_eq_rs_ng!(unsafe {
            fn initialize_header_null() -> gz_header {
                // Every header field is initialized *before* the C callback
                // receives it. In particular zlib-ng does not populate all
                // output fields when no gzip header is present.
                gz_header {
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

            fn initialize_header_buffers(
                extra: &mut [u8],
                name: &mut [u8],
                comment: &mut [u8],
            ) -> Result<gz_header, ()> {
                let mut head = initialize_header_null();
                head.extra = extra.as_mut_ptr();
                head.extra_max = core::ffi::c_uint::try_from(extra.len()).map_err(|_| ())?;
                head.name = name.as_mut_ptr();
                head.name_max = core::ffi::c_uint::try_from(name.len()).map_err(|_| ())?;
                head.comment = comment.as_mut_ptr();
                head.comm_max = core::ffi::c_uint::try_from(comment.len()).map_err(|_| ())?;
                Ok(head)
            }

            /// Decode one complete gzip stream into a live registered header.
            ///
            /// # Safety
            ///
            /// The stream must be initialized for gzip, the header's nested
            /// output buffers must remain writable through this call, and
            /// its input/output spans must be distinct and valid.
            unsafe fn decode_header(
                strm: &mut z_stream,
                head: &mut gz_header,
                input: &[u8],
            ) -> Result<(), ()> {
                // SAFETY: the caller owns a live stream and header for this
                // synchronous parse; nested metadata pointers are still valid.
                assert_eq!(unsafe { inflateGetHeader(strm, head) }, Z_OK);

                let mut output = [0u8; 100];
                strm.next_in = input.as_ptr().cast_mut();
                strm.avail_in = core::ffi::c_uint::try_from(input.len()).map_err(|_| ())?;
                strm.next_out = output.as_mut_ptr();
                strm.avail_out = core::ffi::c_uint::try_from(output.len()).map_err(|_| ())?;

                // SAFETY: the live input and writable output arrays are
                // disjoint and sized exactly by the checked ABI counts.
                assert_eq!(unsafe { inflate(strm, Z_FINISH) }, Z_STREAM_END);
                let written = usize::try_from(strm.total_out).map_err(|_| ())?;
                assert_eq!(&output[..written], b"Ferris");
                assert_eq!(head.done, 1, "gzip header must report completion");
                Ok(())
            }

            let mut strm = MaybeUninit::<z_stream>::zeroed();

            let err = inflateInit2_(
                strm.as_mut_ptr(),
                config.window_bits,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(err, Z_OK);

            let strm = strm.assume_init_mut();

            {
                let mut head = initialize_header_null();

                // SAFETY: stream and caller-owned metadata buffers stay live
                // and disjoint through this synchronous decoding operation.
                decode_header(strm, &mut head, &FERRIS_BYTES_GZ_NO_HEADER)?;
                // Reset while the registered C header pointer and its nested
                // writable buffers are still alive, not after they leave scope.
                assert_eq!(inflateReset(strm), Z_OK);
            }

            {
                let mut name_buf = [0u8; 3];
                let mut extra_buf = [0u8; 3];
                let mut comment_buf = [0u8; 3];
                let mut head =
                    initialize_header_buffers(&mut name_buf, &mut extra_buf, &mut comment_buf)?;

                // SAFETY: stream and caller-owned metadata buffers stay live
                // and disjoint through this synchronous decoding operation.
                decode_header(strm, &mut head, &FERRIS_BYTES_GZ_NO_HEADER)?;

                assert_eq!(extra_buf, [0u8; 3]);
                assert_eq!(name_buf, [0u8; 3]);
                assert_eq!(comment_buf, [0u8; 3]);
                // Reset while the registered C header pointer and its nested
                // writable buffers are still alive, not after they leave scope.
                assert_eq!(inflateReset(strm), Z_OK);
            }

            {
                let mut head = initialize_header_null();

                // SAFETY: stream and caller-owned metadata buffers stay live
                // and disjoint through this synchronous decoding operation.
                decode_header(strm, &mut head, FERRIS_BYTES_GZ_WITH_HEADER)?;
                // The C stream must release this header pointer before
                // its owner is dropped at the end of the block.
                assert_eq!(inflateReset(strm), Z_OK);
            }

            {
                // Deliberately use different capacities. The C API must not
                // reuse extra_max for the independent name/comment buffers.
                let mut name_buf = [0u8; 7];
                let mut extra_buf = [0u8; 2];
                let mut comment_buf = [0u8; 6];
                let mut head =
                    initialize_header_buffers(&mut extra_buf, &mut name_buf, &mut comment_buf)?;

                // SAFETY: stream and caller-owned metadata buffers stay live
                // and disjoint through this synchronous decoding operation.
                decode_header(strm, &mut head, FERRIS_BYTES_GZ_WITH_HEADER)?;

                assert_eq!(&extra_buf, b"ba");
                assert_eq!(&name_buf, b"apple\0\0");
                assert_eq!(&comment_buf, b"pear\0\0");

                // Finalize the C stream while the last registered header and
                // its borrowed nested buffers are still alive.
                assert_eq!(inflateEnd(strm), Z_OK);
            }
        });
        Ok(())
    }
    #[test]
    fn inflate_mark() {
        // SAFETY: inflateMark must check a null stream before examining state.
        assert_eq_rs_ng!(unsafe { inflateMark(core::ptr::null_mut()) });
    }

    #[test]
    fn uncompress2_reports_consumed_prefix_with_trailing_data() -> Result<(), ()> {
        let plain = b"zlib uncompress2 returns consumed source bytes, excluding any trailing data";
        let mut storage = vec![0u8; zlib_rs::compress_bound(plain.len())];
        let (compressed, code) =
            zlib_rs::compress_slice(&mut storage, plain, zlib_rs::DeflateConfig::default());
        assert_eq!(code, zlib_rs::ReturnCode::Ok);
        let compressed_len = compressed.len();

        let mut input = compressed.to_vec();
        input.extend_from_slice(b"NOT-PART-OF-THE-STREAM");

        // SAFETY: the input and output slices remain allocated throughout the call, are
        // disjoint and their exact valid sizes are supplied via sourceLen/destLen.
        assert_eq_rs_ng!(unsafe {
            let mut output = vec![0u8; plain.len() + 16];
            let mut output_len = core::ffi::c_ulong::try_from(output.len()).map_err(|_| ())?;
            let mut input_len = core::ffi::c_ulong::try_from(input.len()).map_err(|_| ())?;
            let status = uncompress2(
                output.as_mut_ptr(),
                &raw mut output_len,
                input.as_ptr(),
                &raw mut input_len,
            );
            assert_eq!(status, Z_OK);
            assert_eq!(usize::try_from(input_len).map_err(|_| ())?, compressed_len);
            assert_eq!(usize::try_from(output_len).map_err(|_| ())?, plain.len());
            output.truncate(plain.len());
            assert_eq!(output, plain);
            (status, input_len, output_len, output)
        });
        Ok(())
    }

    #[test]
    fn uncompress2_accepts_null_zero_capacity_destination() -> Result<(), ()> {
        // An empty destination may have a NULL pointer. The decoder uses a
        // private scratch byte to distinguish empty from nonempty streams.
        for plain in [&[][..], &b"nonempty output requires space"[..]] {
            let mut storage = vec![0u8; zlib_rs::compress_bound(plain.len())];
            let (compressed, code) =
                zlib_rs::compress_slice(&mut storage, plain, zlib_rs::DeflateConfig::default());
            assert_eq!(code, zlib_rs::ReturnCode::Ok);

            // SAFETY: NULL is valid when the caller-supplied destination
            // capacity is zero. Compressed input remains readable and live.
            let (result, produced, consumed) = assert_eq_rs_ng!(unsafe {
                let mut output_len: core::ffi::c_ulong = 0;
                let mut input_len =
                    core::ffi::c_ulong::try_from(compressed.len()).map_err(|_| ())?;
                let code = uncompress2(
                    core::ptr::null_mut(),
                    &raw mut output_len,
                    compressed.as_ptr(),
                    &raw mut input_len,
                );
                (code, output_len, input_len)
            });
            assert_eq!(produced, 0);
            assert_eq!(
                result,
                if plain.is_empty() {
                    libz_rs_sys::Z_OK
                } else {
                    libz_rs_sys::Z_DATA_ERROR
                },
                "zero-capacity destination of a {}-byte stream",
                plain.len()
            );
            assert!(consumed > 0);

            let mut output_len = 0usize;
            let mut input_len = compressed.len();
            // SAFETY: a null output pointer with zero requested capacity
            // requires no external storage; input remains valid for this call.
            let direct = unsafe {
                libz_rs_sys::uncompress2_z(
                    core::ptr::null_mut(),
                    &raw mut output_len,
                    compressed.as_ptr(),
                    &raw mut input_len,
                )
            };
            assert_eq!(direct, result);
            assert_eq!(output_len, 0);
            assert_eq!(usize::try_from(consumed).ok(), Some(input_len));

            let mut invalid_capacity = 1usize;
            let mut invalid_source_len = compressed.len();
            assert_eq!(
                // SAFETY: The null output with nonzero capacity is rejected before the ABI can write; the input is live.
                unsafe {
                    libz_rs_sys::uncompress2_z(
                        core::ptr::null_mut(),
                        &raw mut invalid_capacity,
                        compressed.as_ptr(),
                        &raw mut invalid_source_len,
                    )
                },
                libz_rs_sys::Z_STREAM_ERROR
            );
        }
        Ok(())
    }

    #[test]
    fn uncompress2_accepts_null_zero_length_source() -> Result<(), ()> {
        for capacity in [0usize, 16] {
            // With no input there is no valid zlib header, but an empty span
            // may be represented with a NULL pointer without being invalid.
            // SAFETY: zero length never dereferences source; destination is
            // either valid storage or NULL with zero output capacity.
            let observed = assert_eq_rs_ng!(unsafe {
                let mut output = [0u8; 16];
                let output_ptr = if capacity == 0 {
                    core::ptr::null_mut()
                } else {
                    output.as_mut_ptr()
                };
                let mut output_len = core::ffi::c_ulong::try_from(capacity).map_err(|_| ())?;
                let mut input_len: core::ffi::c_ulong = 0;
                let code = uncompress2(
                    output_ptr,
                    &raw mut output_len,
                    core::ptr::null(),
                    &raw mut input_len,
                );
                (code, output_len, input_len)
            });
            assert_eq!(observed.0, libz_rs_sys::Z_DATA_ERROR);
            assert_eq!(observed.1, 0);
            assert_eq!(observed.2, 0);

            let mut output = [0u8; 16];
            let mut output_len = output.len();
            let mut invalid_input_len = 1usize;
            assert_eq!(
                // SAFETY: The null source with nonzero input length is an invalid case rejected before any source read.
                unsafe {
                    libz_rs_sys::uncompress2_z(
                        output.as_mut_ptr(),
                        &raw mut output_len,
                        core::ptr::null(),
                        &raw mut invalid_input_len,
                    )
                },
                libz_rs_sys::Z_STREAM_ERROR
            );
        }
        Ok(())
    }

    #[test]
    fn compress2_accepts_null_zero_length_source() -> Result<(), ()> {
        // An empty input needs no backing buffer, including at the C ABI.
        // SAFETY: the source length is zero, so the NULL source is never read;
        // the destination is a valid, independently owned writable array.
        let status = assert_eq_rs_ng!(unsafe {
            let mut output = [0u8; 64];
            let mut output_len = core::ffi::c_ulong::try_from(output.len()).map_err(|_| ())?;
            let status = compress2(
                output.as_mut_ptr(),
                &raw mut output_len,
                core::ptr::null(),
                0,
                6,
            );
            if status == Z_OK {
                let mut decoded = [0u8; 1];
                let (plain, code) = zlib_rs::decompress_slice(
                    &mut decoded,
                    &output[..usize::try_from(output_len).map_err(|_| ())?],
                    zlib_rs::InflateConfig::default(),
                );
                assert_eq!(code, zlib_rs::ReturnCode::Ok);
                assert_eq!(plain, b"");
            }
            status
        });
        assert_eq!(status, libz_rs_sys::Z_OK);

        let mut output = [0u8; 64];
        let mut output_len = output.len();
        // SAFETY: NULL denotes zero readable source bytes, and output is live.
        let direct = unsafe {
            libz_rs_sys::compress2_z(
                output.as_mut_ptr(),
                &raw mut output_len,
                core::ptr::null(),
                0,
                6,
            )
        };
        assert_eq!(direct, libz_rs_sys::Z_OK);

        let mut invalid_output = [0u8; 64];
        let mut invalid_capacity = invalid_output.len();
        assert_eq!(
            // SAFETY: The null source with nonzero length is rejected before encoding; the output array is writable.
            unsafe {
                libz_rs_sys::compress2_z(
                    invalid_output.as_mut_ptr(),
                    &raw mut invalid_capacity,
                    core::ptr::null(),
                    1,
                    6,
                )
            },
            libz_rs_sys::Z_STREAM_ERROR
        );
        Ok(())
    }

    #[test]
    fn inflate_prime_raw_stream_preserves_input_cursor() -> Result<(), ()> {
        let source = (0..16 * 1024)
            .map(|i| u8::try_from((i * 31 + i / 97) % 251).map_err(|_| ()))
            .collect::<Result<Vec<_>, ()>>()?;
        let mut compressed_storage = vec![0; zlib_rs::compress_bound(source.len())];
        let (compressed, ret) = zlib_rs::compress_slice(
            &mut compressed_storage,
            &source,
            zlib_rs::DeflateConfig {
                window_bits: -15,
                ..Default::default()
            },
        );
        assert_eq!(ret, zlib_rs::ReturnCode::Ok);
        assert!(compressed.len() >= 32);

        // Prime one or two 16-bit chunks of an actual raw DEFLATE stream, then decode
        // the rest from the caller-provided input. Compare both implementations.
        for prime_bytes in [2, 4] {
            let input_len =
                core::ffi::c_uint::try_from(compressed.len() - prime_bytes).map_err(|_| ())?;
            let capacity = source.len().checked_add(16).ok_or(())?;
            let output_len = core::ffi::c_uint::try_from(capacity).map_err(|_| ())?;
            // SAFETY: the stream is initialized before use; compressed input and initialized
            // output buffers stay live for the call, with disjoint storage and valid lengths.
            assert_eq_rs_ng!(unsafe {
                let mut raw = MaybeUninit::<z_stream>::zeroed();
                assert_eq!(
                    inflateInit2_(
                        raw.as_mut_ptr(),
                        -15,
                        zlibVersion(),
                        crate::abi_z_stream_size(),
                    ),
                    Z_OK
                );
                let stream = raw.assume_init_mut();
                for chunk in compressed[..prime_bytes].as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(*chunk);
                    assert_eq!(inflatePrime(stream, 16, i32::from(bits)), Z_OK);
                }
                let mut output = vec![0xa5u8; capacity];
                stream.next_in = compressed[prime_bytes..].as_ptr().cast_mut();
                stream.avail_in = input_len;
                stream.next_out = output.as_mut_ptr();
                stream.avail_out = output_len;
                let code = inflate(stream, Z_FINISH);
                let total = stream.total_out;
                let remaining = stream.avail_in;
                let consumed = stream.total_in;
                let end = inflateEnd(stream);
                assert_eq!(code, Z_STREAM_END);
                assert_eq!(end, Z_OK);
                assert_eq!(usize::try_from(total).ok(), Some(source.len()));
                assert_eq!(&output[..source.len()], source.as_slice());
                assert!(
                    output[source.len()..].iter().all(|&byte| byte == 0xa5),
                    "raw inflater must not touch bytes past its reported output"
                );
                assert_eq!(remaining, 0);
                assert_eq!(
                    usize::try_from(consumed).ok(),
                    Some(compressed.len() - prime_bytes)
                );
                output.truncate(source.len());
                (code, consumed, remaining, output, end)
            });
        }
        Ok(())
    }

    #[test]
    fn inflate_prime() {
        // SAFETY: The null stream is an intentional invalid inflatePrime call; no stream state is accessible.
        assert_eq_rs_ng!(unsafe { inflatePrime(core::ptr::null_mut(), 1, 2) });
    }

    #[test]
    fn inflate_reset() {
        // SAFETY: inflateReset checks its null stream pointer before reading any state.
        assert_eq_rs_ng!(unsafe { inflateReset(core::ptr::null_mut()) });
        // SAFETY: inflateReset2 likewise receives only a null stream, exercising early pointer validation.
        assert_eq_rs_ng!(unsafe { inflateReset2(core::ptr::null_mut(), 10) });
    }

    #[test]
    fn inflate_set_dictionary() {
        // SAFETY: The initialized stream lives through dictionary operations; the dictionary literal is readable.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            let init = inflateInit_(strm.as_mut_ptr(), zlibVersion(), crate::abi_z_stream_size());
            assert_eq!(init, Z_OK);
            let strm = { strm.assume_init_mut() };

            let dictionary = b"foobarbaz";

            let a = inflateSetDictionary(
                strm,
                core::ptr::null(),
                crate::inflate::test_c_uint_len(dictionary.len()),
            );
            let b = inflateSetDictionary(
                core::ptr::null_mut(),
                dictionary.as_ptr(),
                crate::inflate::test_c_uint_len(dictionary.len()),
            );
            let c = inflateSetDictionary(
                strm,
                dictionary.as_ptr(),
                crate::inflate::test_c_uint_len(dictionary.len()),
            );

            let d = inflateEnd(strm);

            (a, b, c, d)
        });
    }

    #[test]
    fn inflate_empty_input_preserves_null_next_in() {
        // SAFETY: The zeroed stream is initialized before use; output is live and a null zero-length input unread.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            let init = inflateInit_(strm.as_mut_ptr(), zlibVersion(), crate::abi_z_stream_size());
            assert_eq!(init, Z_OK);
            let strm = { strm.assume_init_mut() };
            let mut output = [0xa5u8; 1];
            strm.next_in = core::ptr::null_mut();
            strm.avail_in = 0;
            strm.next_out = output.as_mut_ptr();
            strm.avail_out = crate::inflate::test_c_uint_len(output.len());
            let inflate = inflate(strm, Z_NO_FLUSH);
            let input_stayed_null = strm.next_in.is_null();
            let remaining = strm.avail_in;
            let end = inflateEnd(strm);
            assert_eq!(output, [0xa5]);
            (init, inflate, input_stayed_null, remaining, end)
        });
    }

    #[test]
    fn inflate_sync() {
        // SAFETY: inflateSync receives a null stream to verify rejection without dereferencing.
        assert_eq_rs_ng!(unsafe { inflateSync(core::ptr::null_mut()) });
    }

    #[test]
    fn inflate_sync_discards_partial_reservoir_bits() {
        // SAFETY: The initialized stream and two-byte input remain live throughout prime/sync/end calls.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            let init = inflateInit_(strm.as_mut_ptr(), zlibVersion(), crate::abi_z_stream_size());
            assert_eq!(init, Z_OK);
            let strm = { strm.assume_init_mut() };
            let prime_partial = inflatePrime(strm, 3, 0b101);
            let prime_zeros = inflatePrime(strm, 16, 0);
            let mut input = [0xffu8, 0xff];
            strm.next_in = input.as_mut_ptr();
            strm.avail_in = crate::inflate::test_c_uint_len(input.len());
            let sync = inflateSync(strm);
            let end = inflateEnd(strm);
            (init, prime_partial, prime_zeros, sync, end)
        });
    }

    #[test]
    fn inflate_sync_allows_null_for_empty_input_with_buffered_bits() {
        // SAFETY: The initialized stream has buffered prime bits but zero new input; the null span remains unread.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            let init = inflateInit_(strm.as_mut_ptr(), zlibVersion(), crate::abi_z_stream_size());
            assert_eq!(init, Z_OK);
            let strm = { strm.assume_init_mut() };
            let prime = inflatePrime(strm, 16, 0);
            strm.next_in = core::ptr::null_mut();
            strm.avail_in = 0;
            let sync = inflateSync(strm);
            let end = inflateEnd(strm);
            (init, prime, sync, end)
        });
    }

    #[test]
    fn inflate_undocumented() {
        // public but undocumented
        assert_eq!(
            // SAFETY: inflateResetKeep receives a null stream and returns an error before access.
            unsafe { libz_rs_sys::inflateResetKeep(core::ptr::null_mut()) },
            libz_rs_sys::Z_STREAM_ERROR,
        );
        assert_eq!(
            // SAFETY: inflateSyncPoint receives a null stream and rejects it without dereference.
            unsafe { libz_rs_sys::inflateSyncPoint(core::ptr::null_mut()) },
            libz_rs_sys::Z_STREAM_ERROR,
        );
        assert_eq!(
            // SAFETY: inflateUndermine receives an invalid null stream and rejects it before state access.
            unsafe { libz_rs_sys::inflateUndermine(core::ptr::null_mut(), 16) },
            libz_rs_sys::Z_STREAM_ERROR,
        );
    }

    #[test]
    fn deflate_init() {
        // SAFETY: deflateInit_ gets a null stream and validates that pointer before writing.
        assert_eq_rs_ng!(unsafe {
            deflateInit_(
                core::ptr::null_mut(),
                6,
                zlibVersion(),
                crate::abi_z_stream_size(),
            )
        });

        // SAFETY: The output stream storage is live; the null version string is an intentionally rejected argument.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            deflateInit_(
                strm.as_mut_ptr(),
                6,
                core::ptr::null(),
                crate::abi_z_stream_size(),
            )
        });
    }

    #[test]
    fn deflate() {
        // SAFETY: The C deflater rejects a null stream before inspecting its flush setting.
        assert_eq_rs_ng!(unsafe { deflate(core::ptr::null_mut(), Z_NO_FLUSH) });
    }

    #[test]
    fn deflate_end() {
        // SAFETY: deflateEnd is invoked with a null stream to verify early error return.
        assert_eq_rs_ng!(unsafe { deflateEnd(core::ptr::null_mut()) });
        // SAFETY: The zeroed stream object has live storage but no initialized encoder state.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            deflateEnd(strm.as_mut_ptr())
        });
    }

    #[test]
    fn deflate_copy() {
        // SAFETY: The null destination and live zeroed source test deflateCopy validation before copying.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            deflateCopy(core::ptr::null_mut(), strm.as_mut_ptr())
        });
        // SAFETY: The live zeroed destination and null source test rejection without reading source state.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            deflateCopy(strm.as_mut_ptr(), core::ptr::null_mut())
        });
    }

    #[test]
    #[cfg_attr(
        target_endian = "big",
        ignore = "we don't support DFLTCC, which changes the bounds in zlib-ng"
    )]
    fn deflate_bound() {
        // SAFETY: A null stream is passed to the bound estimator, whose null-stream semantics are specified.
        assert_eq_rs_ng!(unsafe { deflateBound(core::ptr::null_mut(), 1024) });

        // SAFETY: Both bound estimators accept null stream pointers and return scalar upper bounds.
        unsafe {
            assert_eq!(
                usize::try_from(libz_rs_sys::deflateBound(core::ptr::null_mut(), 1024)).ok(),
                Some(libz_rs_sys::deflateBound_z(core::ptr::null_mut(), 1024)),
            );
        }
    }

    #[test]
    fn deflate_params() {
        // SAFETY: A null stream is supplied for the invalid deflateParams call, with no accessible state.
        assert_eq_rs_ng!(unsafe { deflateParams(core::ptr::null_mut(), 6, 0) });

        // SAFETY: The initialized stream stays live for invalid level/strategy probes and deflateEnd.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            let init = deflateInit_(
                strm.as_mut_ptr(),
                6,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(init, Z_OK);

            // invalid level and strategy
            let a = deflateParams(strm.as_mut_ptr(), 123, 0);
            let b = deflateParams(strm.as_mut_ptr(), 6, 123);

            let c = deflateEnd(strm.as_mut_ptr());

            (a, b, c)
        });
    }

    #[test]
    fn deflate_tune() {
        // SAFETY: deflateTune rejects the intentionally null stream before accessing tunables.
        assert_eq_rs_ng!(unsafe { deflateTune(core::ptr::null_mut(), 1, 2, 3, 4) });
    }

    #[test]
    fn deflate_set_header_rejects_non_gzip_stream() {
        // SAFETY: the stream/header are initialized C-compatible objects.
        // The ordinary zlib encoder is not configured for gzip headers,
        // and the header must be rejected before any state is consumed.
        assert_eq_rs_ng!(unsafe {
            let mut stream = MaybeUninit::<z_stream>::zeroed();
            let init = deflateInit_(
                stream.as_mut_ptr(),
                Z_DEFAULT_COMPRESSION,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(init, Z_OK);

            let mut header = MaybeUninit::<gz_header>::zeroed();
            let header_status = deflateSetHeader(stream.as_mut_ptr(), header.as_mut_ptr());
            let end_status = deflateEnd(stream.as_mut_ptr());
            assert_eq!(end_status, Z_OK);
            header_status
        });
    }

    #[test]
    fn deflate_set_header() {
        // SAFETY: deflateSetHeader checks the null stream; header storage is live but ignored on failure.
        assert_eq_rs_ng!(unsafe {
            let mut head = MaybeUninit::<gz_header>::zeroed();

            deflateSetHeader(core::ptr::null_mut(), head.as_mut_ptr())
        });

        // SAFETY: The initialized stream and header metadata stay live through the rejected header probe and end.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();

            let init = deflateInit_(
                strm.as_mut_ptr(),
                6,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(init, Z_OK);

            let a = deflateSetHeader(strm.as_mut_ptr(), core::ptr::null_mut());

            let b = deflateEnd(strm.as_mut_ptr());

            (a, b)
        });
    }

    #[test]
    fn deflate_set_dictionary() {
        let dictionary = b"foobarbaz";

        // SAFETY: The dictionary literal is readable, but the null stream is rejected before accessing it.
        assert_eq_rs_ng!(unsafe {
            deflateSetDictionary(
                core::ptr::null_mut(),
                dictionary.as_ptr(),
                crate::inflate::test_c_uint_len(dictionary.len()),
            )
        });

        // SAFETY: The initialized stream and borrowed dictionary remain valid through both setter probes.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();
            let init = deflateInit_(
                strm.as_mut_ptr(),
                0,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(init, Z_OK);
            let strm = { strm.assume_init_mut() };

            let a = deflateSetDictionary(
                strm,
                core::ptr::null(),
                crate::inflate::test_c_uint_len(dictionary.len()),
            );
            let b = deflateSetDictionary(
                strm,
                dictionary.as_ptr(),
                crate::inflate::test_c_uint_len(dictionary.len()),
            );

            let c = deflateEnd(strm);

            (a, b, c)
        });
    }

    #[test]
    fn deflate_reset() {
        // SAFETY: deflateReset receives an intentionally null stream; no deflate state may be dereferenced.
        assert_eq_rs_ng!(unsafe { deflateReset(core::ptr::null_mut()) });
    }

    #[test]
    fn deflate_prime() {
        // SAFETY: deflatePrime receives an intentionally null stream and checks the handle before use.
        assert_eq_rs_ng!(unsafe { deflatePrime(core::ptr::null_mut(), 1, 2) });
    }

    #[test]
    fn deflate_pending() {
        // libz_sys does not yet have this function
        // SAFETY: deflatePending checks the null stream before touching the two supplied output scalars.
        unsafe {
            assert_eq!(
                libz_rs_sys::deflatePending(core::ptr::null_mut(), &mut 0, &mut 0),
                libz_rs_sys::Z_STREAM_ERROR,
            );
        }

        assert_eq!(
            // SAFETY: The initialized deflater stream and scratch scalar outputs remain live until deflateEnd.
            unsafe {
                use libz_rs_sys::*;

                let mut strm = MaybeUninit::<z_stream>::zeroed();
                let init = deflateInit_(
                    strm.as_mut_ptr(),
                    0,
                    zlibVersion(),
                    crate::abi_z_stream_size(),
                );
                assert_eq!(init, Z_OK);
                let strm = strm.assume_init_mut();

                let a = deflatePending(strm, core::ptr::null_mut(), &mut 0);
                let b = deflatePending(strm, &mut 0, core::ptr::null_mut());

                let c = deflateEnd(strm);

                (a, b, c)
            },
            (0, 0, 0)
        );
    }

    pub const FERRIS_BYTES: [u8; 14] = [120u8, 156, 115, 75, 45, 42, 202, 44, 6, 0, 8, 6, 2, 108];

    #[test]
    fn ferris_bytes() {
        let input = b"Ferris";
        let mut buf = [0xa5u8; 64];

        // SAFETY: The initialized deflate stream and fixed source/output buffers remain live until end.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();

            let err = deflateInit_(
                strm.as_mut_ptr(),
                6,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(err, Z_OK);

            let strm = strm.assume_init_mut();

            buf.fill(0xa5);

            strm.next_in = input.as_ptr().cast_mut();
            strm.avail_in = crate::inflate::test_c_uint_len(input.len());

            strm.next_out = buf.as_mut_ptr();
            strm.avail_out = crate::inflate::test_c_uint_len(buf.len());

            let err = deflate(strm, Z_FINISH);
            assert_eq!(err, Z_STREAM_END);

            let err = deflateEnd(strm);
            assert_eq!(err, Z_OK);

            assert_eq!(usize::try_from(strm.total_out), Ok(FERRIS_BYTES.len()));
            assert_eq!(&buf[..FERRIS_BYTES.len()], FERRIS_BYTES);
            assert!(
                buf[FERRIS_BYTES.len()..].iter().all(|&byte| byte == 0xa5),
                "deflater wrote beyond the exact compressed output span"
            );
        });
    }

    #[test]
    fn inflate_reset_after_inflate() -> Result<(), ()> {
        const EXPECTED: &[u8] = b"Ferris";

        // SAFETY: both output buffers and the compressed source remain live
        // until the final inflateEnd; reset never retains a dangling pointer.
        assert_eq_rs_ng!(unsafe {
            let mut outputs = [[0xa5u8; 100]; 2];
            let input_len = core::ffi::c_uint::try_from(FERRIS_BYTES.len()).map_err(|_| ())?;
            let output_len = core::ffi::c_uint::try_from(outputs[0].len()).map_err(|_| ())?;
            let mut storage = MaybeUninit::<z_stream>::zeroed();
            assert_eq!(
                inflateInit_(
                    storage.as_mut_ptr(),
                    zlibVersion(),
                    crate::abi_z_stream_size()
                ),
                Z_OK
            );
            let stream = storage.assume_init_mut();

            for (cycle, output) in outputs.iter_mut().enumerate() {
                if cycle != 0 {
                    assert_eq!(inflateReset(stream), Z_OK);
                }
                stream.next_in = FERRIS_BYTES.as_ptr().cast_mut();
                stream.avail_in = input_len;
                stream.next_out = output.as_mut_ptr();
                stream.avail_out = output_len;

                assert_eq!(inflate(stream, Z_FINISH), Z_STREAM_END);
                assert_eq!(usize::try_from(stream.total_out).ok(), Some(EXPECTED.len()));
                assert_eq!(&output[..EXPECTED.len()], EXPECTED);
                assert_eq!(output[EXPECTED.len()], 0xa5);
            }
            assert_eq!(inflateEnd(stream), Z_OK);
            Ok::<(), ()>(())
        })?;
        Ok(())
    }

    #[test]
    fn inflate_reset_keep_after_inflate() -> Result<(), ()> {
        use libz_rs_sys::*;
        const EXPECTED: &[u8] = b"Ferris";

        // SAFETY: both output buffers, compressed input, and stream storage
        // remain live through reset-keep and final stream teardown.
        unsafe {
            let mut outputs = [[0xa5u8; 100]; 2];
            let input_len = core::ffi::c_uint::try_from(FERRIS_BYTES.len()).map_err(|_| ())?;
            let output_len = core::ffi::c_uint::try_from(outputs[0].len()).map_err(|_| ())?;
            let mut storage = MaybeUninit::<z_stream>::zeroed();
            assert_eq!(
                inflateInit_(
                    storage.as_mut_ptr(),
                    zlibVersion(),
                    crate::abi_z_stream_size()
                ),
                Z_OK
            );
            let stream = storage.assume_init_mut();

            for (cycle, output) in outputs.iter_mut().enumerate() {
                if cycle != 0 {
                    assert_eq!(inflateResetKeep(stream), Z_OK);
                }
                stream.next_in = FERRIS_BYTES.as_ptr().cast_mut();
                stream.avail_in = input_len;
                stream.next_out = output.as_mut_ptr();
                stream.avail_out = output_len;

                assert_eq!(inflate(stream, Z_FINISH), Z_STREAM_END);
                assert_eq!(usize::try_from(stream.total_out).ok(), Some(EXPECTED.len()));
                assert_eq!(&output[..EXPECTED.len()], EXPECTED);
                assert_eq!(output[EXPECTED.len()], 0xa5);
            }
            assert_eq!(inflateEnd(stream), Z_OK);
        }
        Ok(())
    }

    #[test]
    fn inflate_init_uninitialized() {
        use libz_rs_sys::*;

        // SAFETY: Raw writes initialize exactly the z_stream fields required by the C inflate initializer.
        unsafe {
            let mut strm = MaybeUninit::<z_stream>::uninit();

            core::ptr::write(core::ptr::addr_of_mut!((*strm.as_mut_ptr()).avail_in), 0);
            core::ptr::write(
                core::ptr::addr_of_mut!((*strm.as_mut_ptr()).next_in),
                core::ptr::null(),
            );

            core::ptr::write(
                core::ptr::addr_of_mut!((*strm.as_mut_ptr()).zalloc).cast(),
                zlib_rs::allocate::C.zalloc(),
            );

            core::ptr::write(
                core::ptr::addr_of_mut!((*strm.as_mut_ptr()).zfree).cast(),
                zlib_rs::allocate::C.zfree(),
            );

            core::ptr::write(
                core::ptr::addr_of_mut!((*strm.as_mut_ptr()).opaque),
                core::ptr::null_mut(),
            );

            let err = inflateInit_(strm.as_mut_ptr(), zlibVersion(), crate::abi_z_stream_size());
            assert_eq!(err, Z_OK);

            // The C ABI test intentionally initializes previously uninitialized
            // storage. There is no need to materialize a full Rust reference:
            // inflateEnd only requires the initialized FFI pointer.
            let err = inflateEnd(strm.as_mut_ptr());
            assert_eq!(err, Z_OK);
        }
    }

    #[test]
    fn deflate_init_uninitialized() {
        use libz_rs_sys::*;

        // SAFETY: The raw z_stream fields used for custom allocation are initialized before the C init.
        unsafe {
            let mut strm = MaybeUninit::<z_stream>::uninit();

            core::ptr::write(
                core::ptr::addr_of_mut!((*strm.as_mut_ptr()).zalloc).cast(),
                zlib_rs::allocate::C.zalloc(),
            );

            core::ptr::write(
                core::ptr::addr_of_mut!((*strm.as_mut_ptr()).zfree).cast(),
                zlib_rs::allocate::C.zfree(),
            );

            core::ptr::write(
                core::ptr::addr_of_mut!((*strm.as_mut_ptr()).opaque),
                core::ptr::null_mut(),
            );

            let err = deflateInit_(
                strm.as_mut_ptr(),
                6,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(err, Z_OK);

            let err = deflateEnd(strm.as_mut_ptr());
            assert_eq!(err, Z_OK);
        }
    }

    #[test]
    fn inflate_with_uninitialized_output_buffer() -> Result<(), ()> {
        let input = include_bytes!("test-data/issue-109.gz");

        let config = InflateConfig::default();

        assert_eq_rs_ng!({
            const VERSION: *const c_char = libz_rs_sys::zlibVersion();
            const STREAM_SIZE: c_int = crate::abi_z_stream_size();

            let mut stream = MaybeUninit::<z_stream>::zeroed();

            // SAFETY: The zeroed z_stream storage is writable and the initializer receives the correct ABI size.
            let err = unsafe {
                inflateInit2_(
                    stream.as_mut_ptr(),
                    16 + config.window_bits,
                    VERSION,
                    STREAM_SIZE,
                )
            };
            assert_eq!(err, 0);

            // SAFETY: The initializer returned success; the stream fields can now be borrowed as a Rust value.
            let stream = unsafe { stream.assume_init_mut() };

            let mut output = [MaybeUninit::<u8>::uninit(); 256];
            stream.next_out = output.as_mut_ptr().cast();
            stream.avail_out = core::ffi::c_uint::try_from(output.len()).map_err(|_| ())?;

            let chunk = &input[..128];
            stream.next_in = chunk.as_ptr().cast_mut();
            stream.avail_in = core::ffi::c_uint::try_from(chunk.len()).map_err(|_| ())?;

            // SAFETY: The live compressed chunk and writable MaybeUninit output array remain valid during inflate.
            let err = unsafe { inflate(stream, InflateFlush::NoFlush as _) };
            assert_eq!(err, ReturnCode::Ok as i32);

            // SAFETY: The stream was initialized and is still live for the final inflateEnd call.
            let err = unsafe { inflateEnd(stream) };
            assert_eq!(err, ReturnCode::Ok as i32);
            Ok::<(), ()>(())
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod coverage {
    use core::mem::MaybeUninit;

    #[test]
    fn adler32() {
        let input = [1, 2, 3, 4];
        // SAFETY: The four-byte local input array remains initialized and readable throughout the checksum call.
        assert_eq_rs_ng!(unsafe {
            adler32(
                0,
                input.as_ptr(),
                crate::inflate::test_c_uint_len(input.len()),
            )
        });
    }

    #[test]
    fn deflate_init2_() {
        // SAFETY: The zeroed C stream storage is live for each invalid configuration probe.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::zeroed();

            let a = deflateInit2_(
                strm.as_mut_ptr(),
                6,
                8,  // method,
                15, // windowBits,
                8,  // memLevel,
                0,  // strategy,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );

            let b = deflateEnd(strm.as_mut_ptr());

            (a, b)
        });

        // invalid method
        // SAFETY: The C stream storage is addressable while testing invalid method/configuration.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::zeroed();

            deflateInit2_(
                strm.as_mut_ptr(),
                6,
                1024, // method,
                15,   // windowBits,
                8,    // memLevel,
                0,    // strategy,
                zlibVersion(),
                crate::abi_z_stream_size(),
            )
        });

        // invalid strategy
        // SAFETY: The C initializer receives a live stream and an intentionally invalid parameter.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::zeroed();

            deflateInit2_(
                strm.as_mut_ptr(),
                6,
                8,    // method,
                15,   // windowBits,
                8,    // memLevel,
                1024, // strategy,
                zlibVersion(),
                crate::abi_z_stream_size(),
            )
        });

        // configure an explicit allocator
        // SAFETY: The callback allocator fields are written as raw bytes before the C initializer runs.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();

            core::ptr::write(
                core::ptr::addr_of_mut!((*strm.as_mut_ptr()).zalloc).cast(),
                zlib_rs::allocate::C.zalloc(),
            );

            core::ptr::write(
                core::ptr::addr_of_mut!((*strm.as_mut_ptr()).zfree).cast(),
                zlib_rs::allocate::C.zfree(),
            );

            let err = deflateInit2_(
                strm.as_mut_ptr(),
                6,
                8,  // method,
                15, // windowBits,
                8,  // memLevel,
                0,  // strategy,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(err, Z_OK);

            let err = deflateEnd(strm.as_mut_ptr());
            assert_eq!(err, Z_OK);
        });
    }

    #[test]
    fn error_message() {
        use core::ffi::{CStr, c_char};
        use libz_rs_sys::*;

        fn cstr<'a>(ptr: *const c_char) -> &'a [u8] {
            // SAFETY: we trust the input
            unsafe { CStr::from_ptr(ptr) }.to_bytes()
        }

        // defined error values give a short message
        assert_eq!(cstr(zError(Z_NEED_DICT)), b"need dictionary");
        assert_eq!(cstr(zError(Z_NEED_DICT)), b"need dictionary");
        assert_eq!(cstr(zError(Z_STREAM_END)), b"stream end");
        assert_eq!(cstr(zError(Z_OK)), b"");
        assert_eq!(cstr(zError(Z_ERRNO)), b"file error");
        assert_eq!(cstr(zError(Z_STREAM_ERROR)), b"stream error");
        assert_eq!(cstr(zError(Z_DATA_ERROR)), b"data error");
        assert_eq!(cstr(zError(Z_MEM_ERROR)), b"insufficient memory");
        assert_eq!(cstr(zError(Z_BUF_ERROR)), b"buffer error");
        assert_eq!(cstr(zError(Z_VERSION_ERROR)), b"incompatible version");

        // other inputs return an empty string
        assert_eq!(cstr(zError(1234)), b"");
    }

    #[test]
    fn compress2() {
        let input = b"Ferris";
        let mut buf = [0; 64];

        // SAFETY: Both source and destination buffers are live and the output-length scalar is writable.
        assert_eq_rs_ng!(unsafe {
            let mut dest_len = buf.len() as _;
            buf.fill(0);
            let err = compress2(
                buf.as_mut_ptr(),
                &raw mut dest_len,
                input.as_ptr().cast_mut(),
                input.len() as _,
                6,
            );

            (err, dest_len)
        });
    }

    #[test]
    fn deflate_invalid_flush() {
        let input = b"Ferris";
        let mut buf = [0; 64];

        // SAFETY: The initialized deflate stream and input/output spans remain valid for the invalid flush probe.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();

            let err = deflateInit_(
                strm.as_mut_ptr(),
                6,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(err, Z_OK);

            let strm = strm.assume_init_mut();

            strm.next_in = input.as_ptr().cast_mut();
            strm.avail_in = crate::inflate::test_c_uint_len(input.len());

            strm.next_out = buf.as_mut_ptr();
            strm.avail_out = crate::inflate::test_c_uint_len(buf.len());

            let value = deflate(strm, 1234);

            let err = deflateEnd(strm);
            assert_eq!(err, Z_OK);

            value
        });
    }

    #[test]
    fn deflate_insufficient_output_space() {
        let input = b"Ferris";
        let mut buf = [0xa5; 6];

        // SAFETY: The initialized deflate state and explicitly limited output buffer are valid for this call.
        assert_eq_rs_ng!(unsafe {
            let mut strm = MaybeUninit::<z_stream>::zeroed();

            let err = deflateInit_(
                strm.as_mut_ptr(),
                6,
                zlibVersion(),
                crate::abi_z_stream_size(),
            );
            assert_eq!(err, Z_OK);

            let strm = strm.assume_init_mut();

            strm.next_in = input.as_ptr().cast_mut();
            strm.avail_in = crate::inflate::test_c_uint_len(input.len());

            strm.next_out = buf.as_mut_ptr();
            strm.avail_out = crate::inflate::test_c_uint_len(buf.len() - 1);

            // Z_NO_FLUSH keeps the state in `Status::Busy`
            let err = deflate(strm, Z_NO_FLUSH);
            assert_eq!(err, Z_OK);

            let err = deflateEnd(strm);
            assert_eq!(err, Z_DATA_ERROR);
            assert_eq!(
                buf[5], 0xa5,
                "deflater wrote past the five-byte C output span"
            );

            err
        });
    }

    #[test]
    fn deflate_reset_after_deflate() -> Result<(), ()> {
        const EXPECTED: &[u8] = &super::null::FERRIS_BYTES;
        let input = b"Ferris";

        // SAFETY: source, both output buffers, and initialized stream state
        // remain allocated through deflateReset and deflateEnd.
        assert_eq_rs_ng!(unsafe {
            let mut outputs = [[0xa5u8; 64]; 2];
            let input_len = core::ffi::c_uint::try_from(input.len()).map_err(|_| ())?;
            let output_len = core::ffi::c_uint::try_from(outputs[0].len()).map_err(|_| ())?;
            let mut storage = MaybeUninit::<z_stream>::zeroed();
            assert_eq!(
                deflateInit_(
                    storage.as_mut_ptr(),
                    6,
                    zlibVersion(),
                    crate::abi_z_stream_size()
                ),
                Z_OK
            );
            let stream = storage.assume_init_mut();

            for (cycle, output) in outputs.iter_mut().enumerate() {
                if cycle != 0 {
                    assert_eq!(deflateReset(stream), Z_OK);
                }
                stream.next_in = input.as_ptr().cast_mut();
                stream.avail_in = input_len;
                stream.next_out = output.as_mut_ptr();
                stream.avail_out = output_len;

                assert_eq!(deflate(stream, Z_FINISH), Z_STREAM_END);
                assert_eq!(usize::try_from(stream.total_out).ok(), Some(EXPECTED.len()));
                assert_eq!(&output[..EXPECTED.len()], EXPECTED);
                assert_eq!(output[EXPECTED.len()], 0xa5);
            }
            assert_eq!(deflateEnd(stream), Z_OK);
            Ok::<(), ()>(())
        })?;
        Ok(())
    }
}

#[cfg(test)]
fn assert_zero_chunk_rejected(encode: impl FnOnce(&mut &[u8], &mut Vec<u8>) -> i32) {
    // A zero-sized buffer must fail immediately rather than looping forever.
    let mut input: &[u8] = b"any input";
    let mut output = Vec::new();
    assert_eq!(encode(&mut input, &mut output), libz_rs_sys::Z_STREAM_ERROR);
    assert_eq!(output, Vec::<u8>::new());
}

#[cfg(test)]
fn read_chunked_input<R: std::io::Read, const CHUNK: usize>(
    source: &mut R,
    input: &mut [u8; CHUNK],
) -> Result<u32, i32> {
    let n = source.read(input).map_err(|_| libz_rs_sys::Z_ERRNO)?;
    u32::try_from(n).map_err(|_| libz_rs_sys::Z_STREAM_ERROR)
}

#[cfg(test)]
fn write_chunked_output<W: std::io::Write, const CHUNK: usize>(
    dest: &mut W,
    output: &mut [u8; CHUNK],
    mut encode: impl FnMut(&mut [u8; CHUNK]) -> (i32, u32),
) -> Result<i32, i32> {
    loop {
        let (code, available) = encode(output);
        assert_ne!(code, libz_rs_sys::Z_STREAM_ERROR);
        // Never interpret an invalid native cursor as a slice index.
        let have = usize::try_from(available)
            .ok()
            .and_then(|remaining| CHUNK.checked_sub(remaining))
            .ok_or(libz_rs_sys::Z_STREAM_ERROR)?;
        dest.write_all(&output[..have])
            .map_err(|_| libz_rs_sys::Z_ERRNO)?;
        if available != 0 {
            return Ok(code);
        }
    }
}

#[cfg(test)]
fn chunked_deflate_output<const CHUNK: usize>(
    level: i32,
    encode: fn(&mut std::io::Cursor<Vec<u8>>, &mut Vec<u8>, i32) -> i32,
) -> Vec<u8> {
    // The generated byte pattern deliberately wraps at 256.
    let input: Vec<_> = (0u32..4096).map(|x| x.to_le_bytes()[0]).collect();
    let mut output = Vec::new();

    assert_eq!(
        encode(&mut std::io::Cursor::new(input), &mut output, level),
        libz_rs_sys::Z_OK
    );

    output
}

/// Cross-decode every chunked stream and retain bit-exact checks for
/// levels whose matching configuration is unchanged.
#[cfg(test)]
fn assert_chunked_streams_decode(
    ours: &[(i32, usize, Vec<u8>)],
    reference: Option<&[(i32, usize, Vec<u8>)]>,
) {
    let original: Vec<u8> = (0u32..4096).map(|x| x.to_le_bytes()[0]).collect();
    let validate = |compressed: &[u8]| {
        let mut decoded = vec![0u8; original.len()];
        let (plain, status) = zlib_rs::inflate::decompress_slice(
            &mut decoded,
            compressed,
            zlib_rs::inflate::InflateConfig::default(),
        );
        assert_eq!(status, zlib_rs::ReturnCode::Ok);
        assert_eq!(plain, original);
    };
    for (_, _, compressed) in ours {
        validate(compressed);
    }
    if let Some(reference) = reference {
        assert_eq!(ours.len(), reference.len());
        for ((level, chunk, encoded), (ref_level, ref_chunk, ref_encoded)) in
            ours.iter().zip(reference)
        {
            assert_eq!((level, chunk), (ref_level, ref_chunk));
            validate(ref_encoded);
            // Level -1 uses the default (6). Only levels 0-5 retain the
            // exact reference encoder's match decisions.
            if (0..=5).contains(level) {
                assert_eq!(encoded, ref_encoded, "level {level}, chunk {chunk}");
            }
        }
    }
}

#[test]
fn deflate_chunked_input_all_levels() {
    use std::io::{Cursor, Read, Write};
    use std::mem::MaybeUninit;

    let (ours, reference) = evaluate_rs_ng!({
        // translated from zpipe.c
        fn def<R: Read, W: Write, const CHUNK: usize>(
            source: &mut R,
            dest: &mut W,
            level: i32,
        ) -> i32 {
            // The zlib streaming ABI accepts at most c_uint bytes per call.
            // Zero-sized chunks cannot make progress (including at EOF).
            let Ok(chunk_len) = u32::try_from(CHUNK) else {
                return Z_STREAM_ERROR;
            };
            if chunk_len == 0 {
                return Z_STREAM_ERROR;
            }

            let mut strm = MaybeUninit::zeroed();
            let mut in_buf = [0u8; CHUNK];
            let mut out_buf = [0u8; CHUNK];

            let mut ret;

            // SAFETY: The zeroed output stream storage is live for deflateInit_ and ABI version checks.
            ret = unsafe {
                deflateInit_(
                    strm.as_mut_ptr(),
                    level,
                    zlibVersion(),
                    crate::abi_z_stream_size(),
                )
            };
            if ret != Z_OK {
                return ret;
            }

            // SAFETY: The successful initializer has filled the z_stream fields used by the Rust reference.
            let strm = unsafe { strm.assume_init_mut() };

            loop {
                strm.avail_in = match read_chunked_input(source, &mut in_buf) {
                    Ok(n) => n,
                    Err(code) => {
                        // SAFETY: The native stream was initialized before reading input.
                        unsafe { deflateEnd(strm) };
                        return code;
                    }
                };
                strm.next_in = in_buf.as_mut_ptr();

                let flush = if strm.avail_in == 0 {
                    Z_FINISH
                } else {
                    Z_NO_FLUSH
                };

                ret = match write_chunked_output(dest, &mut out_buf, |output| {
                    strm.avail_out = chunk_len;
                    strm.next_out = output.as_mut_ptr();
                    // SAFETY: Input and output arrays are initialized, disjoint,
                    // and live through this synchronous native deflate call.
                    let code = unsafe { deflate(strm, flush) };
                    (code, strm.avail_out)
                }) {
                    Ok(code) => code,
                    Err(code) => {
                        // SAFETY: The initialized stream is ended exactly once on failure.
                        unsafe { deflateEnd(strm) };
                        return code;
                    }
                };

                if flush == Z_FINISH {
                    break;
                }
            }

            assert_eq!(ret, Z_STREAM_END);

            // SAFETY: The initialized stream is finalized exactly once after the encoder reaches stream end.
            unsafe { deflateEnd(strm) };

            Z_OK
        }

        assert_zero_chunk_rejected(|input, output| def::<_, _, 0>(input, output, 6));

        let mut outputs = Vec::new();
        for level in -1..=9 {
            outputs.push((
                level,
                4,
                chunked_deflate_output::<4>(level, def::<Cursor<Vec<u8>>, Vec<u8>, 4>),
            ));
            outputs.push((
                level,
                1 << 10,
                chunked_deflate_output::<{ 1 << 10 }>(
                    level,
                    def::<Cursor<Vec<u8>>, Vec<u8>, { 1 << 10 }>,
                ),
            ));
            outputs.push((
                level,
                1 << 12,
                chunked_deflate_output::<{ 1 << 12 }>(
                    level,
                    def::<Cursor<Vec<u8>>, Vec<u8>, { 1 << 12 }>,
                ),
            ));
            outputs.push((
                level,
                1 << 14,
                chunked_deflate_output::<{ 1 << 14 }>(
                    level,
                    def::<Cursor<Vec<u8>>, Vec<u8>, { 1 << 14 }>,
                ),
            ));
        }

        outputs
    });

    assert_chunked_streams_decode(&ours, reference.as_deref());
}
#[test]
fn inflate_strict_is_off() {
    // this input will hit the `invalid distance too far back` error message when INFLATE_STRICT is
    // enabled. This flag is off by default.
    let source = [
        56, 203, 203, 203, 203, 203, 203, 131, 131, 131, 131, 131, 131, 131, 131, 131, 131, 131,
        131, 131, 131, 131, 131, 131, 131, 131, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 134,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 3, 131, 131,
        131, 131, 135, 135, 135, 135, 131, 131, 131, 131, 131, 131, 131, 131, 131, 131, 131, 131,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 134, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 131, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 3, 131, 131, 131, 131, 135, 56, 17, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 134,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 61, 135, 135, 135, 135, 135, 135, 135, 134, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 131, 203, 203, 203, 131, 131, 131, 203,
        135, 135, 135, 135, 135, 135, 135, 135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 131, 203, 203, 203, 131, 131, 131, 203, 135, 135, 135, 135, 135, 135, 135, 135,
        134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 3, 131, 131, 131, 131, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 3,
        131, 131, 131, 131, 135, 135, 135, 135, 131, 131, 131, 131, 131, 131, 131, 131, 131, 131,
        131, 131, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 134, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 131, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 3, 131, 131, 131, 131, 135, 56, 17, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 61, 135, 135, 135, 135, 135, 135, 135,
        134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 131, 203, 203, 203, 131, 131,
        131, 203, 135, 135, 135, 135, 135, 135, 135, 135, 134, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 131, 203, 203, 203, 131, 131, 131, 203, 135, 135, 135, 135, 135, 135,
        135, 135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 3, 131, 131, 131, 131, 135, 135, 135, 135, 131, 131, 131, 131,
        131, 131, 131, 131, 131, 131, 131, 131, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 134,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 131, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 3, 131, 131, 131, 131, 135, 56, 17,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 61, 135,
        135, 135, 135, 135, 135, 135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        131, 203, 203, 203, 131, 131, 131, 203, 135, 135, 135, 135, 135, 135, 135, 135, 134, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 131, 203, 203, 203, 131, 131, 135, 135,
        135, 135, 135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 3, 131, 131, 131, 131, 135, 56, 17, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 61, 135, 135, 135, 135, 135, 135,
        135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 131, 203, 203, 203, 131,
        131, 131, 203, 135, 135, 135, 135, 135, 135, 135, 135, 134, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 131, 203, 203, 203, 131, 131, 131, 203, 135, 135, 135, 135, 135,
        135, 135, 135, 134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 3, 131, 131, 131, 131, 135, 135, 135, 135, 131, 131, 131,
        131, 131, 131, 131, 131, 131, 131, 131, 131, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135,
        134, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 121,
    ];

    let (status, _) = assert_eq_rs_ng!({
        let mut dest = vec![0u8; 1 << 16];
        let mut dest_len = dest.len() as _;

        // SAFETY: The source is a live byte array and the decoder receives a writable destination of sufficient declared capacity.
        let err = unsafe {
            uncompress(
                dest.as_mut_ptr(),
                &raw mut dest_len,
                source.as_ptr(),
                source.len() as _,
            )
        };

        (zlib_rs::ReturnCode::try_from(err), dest_len)
    });
    assert!(
        status.is_ok(),
        "unexpected unrecognized C status: {status:?}"
    );
}

// Original regression corpus for the stored-window cross-ABI case.
#[cfg(test)]
const STORED_WINDOW_REGRESSION: &[u8] = &[
    161, 161, 161, 161, 179, 179, 179, 179, 179, 179, 133, 133, 133, 133, 13, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 13, 13, 13, 13, 95, 95, 95, 255, 179, 179, 179, 179, 179, 179, 179, 179, 179,
    43, 179, 8, 179, 133, 133, 133, 133, 13, 13, 122, 13, 13, 13, 13, 13, 13, 13, 13, 13, 3, 13,
    13, 95, 95, 95, 13, 13, 255, 255, 255, 189, 189, 189, 189, 189, 189, 189, 0, 189, 189, 189,
    189, 189, 189, 189, 189, 189, 173, 189, 189, 189, 189, 189, 189, 189, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    95, 95, 95, 255, 255, 255, 255, 255, 255, 255, 255, 255, 95, 95, 95, 95, 255, 255, 189, 189,
    189, 189, 189, 173, 189, 189, 189, 189, 189, 189, 189, 255, 255, 245, 255, 255, 255, 255, 255,
    189, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 189, 189, 189,
    189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 255, 255, 255, 255, 189, 13,
    13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
    125, 125, 125, 125, 125, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39,
    39, 39, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125,
    125, 125, 125, 255, 18, 125, 125, 125, 69, 125, 125, 125, 125, 255, 255, 255, 255, 125, 125,
    125, 125, 125, 63, 125, 125, 125, 125, 125, 125, 125, 125, 125, 223, 223, 223, 223, 223, 223,
    223, 223, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65,
    255, 255, 255, 255, 255, 255, 13, 13, 13, 13, 13, 13, 13, 95, 95, 95, 255, 179, 179, 179, 179,
    179, 179, 179, 179, 179, 43, 179, 8, 179, 133, 133, 133, 133, 13, 13, 122, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 3, 13, 13, 95, 95, 95, 13, 13, 255, 255, 255, 189, 189, 189, 189, 189, 189,
    189, 0, 189, 189, 189, 189, 189, 189, 189, 189, 189, 173, 189, 189, 189, 189, 189, 189, 189,
    189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 255, 255, 255,
    255, 189, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 125, 125, 125, 125, 125, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39,
    39, 39, 39, 39, 39, 39, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125,
    125, 125, 125, 125, 125, 125, 255, 18, 125, 125, 125, 69, 125, 125, 125, 125, 255, 255, 255,
    255, 125, 125, 125, 125, 125, 63, 125, 125, 125, 125, 125, 125, 125, 125, 125, 223, 223, 223,
    223, 223, 223, 223, 223, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 65, 65, 65, 65, 65, 65, 65,
    65, 65, 65, 65, 255, 255, 255, 255, 255, 255, 189, 189, 189, 189, 189, 189, 183, 183, 183, 183,
    183, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189,
    189, 189, 189, 189, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 189, 189, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 189, 189, 189, 189,
    189, 66, 189, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 158, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    95, 95, 95, 255, 255, 255, 255, 255, 255, 255, 255, 255, 95, 95, 95, 95, 255, 255, 189, 189,
    189, 189, 189, 173, 189, 189, 189, 189, 189, 189, 189, 255, 255, 245, 255, 255, 255, 255, 255,
    189, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 189,
    189, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 39, 39, 39, 39,
    39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39,
    39, 255, 255, 255, 189, 189, 189, 189, 189, 255, 255, 255, 255, 255, 248, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 141, 141, 141, 141, 141, 141,
    141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141,
    141, 141, 141, 141, 141, 255, 255, 255, 81, 126, 81, 81, 81, 81, 81, 81, 81, 85, 5, 5, 5, 5, 5,
    5, 5, 5, 49, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 189, 189, 189, 189, 189, 189, 189, 255, 255,
    189, 189, 189, 189, 189, 189, 19, 189, 189, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 95, 95, 95, 255, 255, 255, 255, 255, 255, 255, 255, 255, 95, 95, 95, 95, 255,
    255, 189, 189, 189, 189, 189, 173, 189, 189, 189, 189, 189, 189, 189, 255, 255, 245, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 189, 189, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 189, 171, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 199, 199, 199, 199, 199, 199,
    199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199,
    199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199,
    199, 199, 199, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 191, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    7, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 189, 189, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 81, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 36, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 40, 255, 255,
    255, 255, 255, 255, 81, 81, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 255, 255,
];

/// Grow a C stream's caller-owned output without resetting its write cursor.
/// The caller must rebind `next_out` to the returned pointer after resizing:
/// allocating new Vec storage can invalidate the old raw pointer.
#[cfg(test)]
fn grow_c_output(
    output: &mut Vec<u8>,
    written: core::ffi::c_ulong,
    additional: usize,
    grew_nonempty_prefix: &mut bool,
) -> Result<(*mut u8, core::ffi::c_uint), ()> {
    let written = usize::try_from(written).map_err(|_| ())?;
    assert!(written <= output.len());
    *grew_nonempty_prefix |= written > 0;
    let new_len = output.len().checked_add(additional).ok_or(())?;
    output.resize(new_len, 0);
    let available = core::ffi::c_uint::try_from(new_len - written).map_err(|_| ())?;
    Ok((output[written..].as_mut_ptr(), available))
}

/// Verify that a complete native C zlib stream actually round-trips to its
/// original plaintext, rather than only checking its return status.
#[cfg(test)]
fn assert_zlib_roundtrip(encoded: &[u8], original: &[u8]) {
    let mut decoded = vec![0u8; original.len()];
    let (actual, status) =
        zlib_rs::decompress_slice(&mut decoded, encoded, zlib_rs::InflateConfig::default());
    assert_eq!(status, zlib_rs::ReturnCode::Ok);
    assert_eq!(actual, original);
}

#[test]
fn deflate_stored_window_out_of_bounds() -> Result<(), ()> {
    use zlib_rs::ReturnCode;

    // Keep the original two-phase, tiny-window transition, but force the
    // output buffer to grow so pointer rebasing and pending output are tested.
    const CHUNK: usize = 305;
    let mut source = STORED_WINDOW_REGRESSION.to_vec();

    // SAFETY: input storage stays live and unchanged throughout compression.
    // The buffer-growth helper rebinds next_out to the actual written prefix
    // after every Vec reallocation; all native lengths are checked.
    assert_eq_rs_ng!(unsafe {
        let mut grew_nonempty_prefix = false;
        let input_len = core::ffi::c_ulong::try_from(source.len()).map_err(|_| ())?;
        let first_chunk = core::ffi::c_uint::try_from(CHUNK.min(source.len())).map_err(|_| ())?;
        let mut storage = std::mem::MaybeUninit::<z_stream>::zeroed();
        assert_eq!(
            ReturnCode::try_from(deflateInit2_(
                storage.as_mut_ptr(),
                0,
                Z_DEFLATED,
                8,
                3,
                Z_HUFFMAN_ONLY,
                zlibVersion(),
                crate::abi_z_stream_size(),
            )),
            Ok(ReturnCode::Ok)
        );
        let stream = storage.assume_init_mut();

        let bound = usize::try_from(deflateBound(stream, input_len)).map_err(|_| ())?;
        let mut compressed = vec![0; bound.min(CHUNK)];
        stream.next_in = source.as_mut_ptr();
        stream.avail_in = first_chunk;
        stream.next_out = compressed.as_mut_ptr();
        stream.avail_out = core::ffi::c_uint::try_from(compressed.len()).map_err(|_| ())?;

        assert_eq!(deflate(stream, Z_NO_FLUSH), Z_OK);

        // A level/strategy transition can need additional output to flush
        // the old block. Preserve emitted bytes when output Vec moves.
        loop {
            let status = ReturnCode::try_from(deflateParams(stream, 0, Z_DEFAULT_STRATEGY));
            if status == Ok(ReturnCode::Ok) {
                break;
            }
            assert_eq!(status, Ok(ReturnCode::BufError));
            (stream.next_out, stream.avail_out) = grow_c_output(
                &mut compressed,
                stream.total_out,
                CHUNK,
                &mut grew_nonempty_prefix,
            )?;
        }

        // Feed according to actual total_in rather than assuming that a
        // successful call consumed every byte in the offered chunk.
        while usize::try_from(stream.total_in).map_err(|_| ())? < source.len() {
            let consumed = usize::try_from(stream.total_in).map_err(|_| ())?;
            if stream.avail_in == 0 {
                let offered = CHUNK.min(source.len() - consumed);
                stream.next_in = source[consumed..].as_mut_ptr();
                stream.avail_in = core::ffi::c_uint::try_from(offered).map_err(|_| ())?;
            }
            let before_in = stream.total_in;
            let before_out = stream.total_out;
            let code = ReturnCode::try_from(deflate(stream, Z_NO_FLUSH));
            assert!(
                matches!(code, Ok(ReturnCode::Ok | ReturnCode::BufError)),
                "{code:?}"
            );
            if stream.avail_out == 0 {
                (stream.next_out, stream.avail_out) = grow_c_output(
                    &mut compressed,
                    stream.total_out,
                    CHUNK,
                    &mut grew_nonempty_prefix,
                )?;
            } else {
                assert!(
                    stream.total_in > before_in || stream.total_out > before_out,
                    "deflate made no progress despite available output"
                );
            }
        }
        assert_eq!(usize::try_from(stream.total_in).ok(), Some(source.len()));

        // Finish the stream and independently decode the produced bytes.
        loop {
            let code = ReturnCode::try_from(deflate(stream, Z_FINISH));
            if code == Ok(ReturnCode::StreamEnd) {
                break;
            }
            assert!(
                matches!(code, Ok(ReturnCode::Ok | ReturnCode::BufError)),
                "{code:?}"
            );
            assert_eq!(stream.avail_out, 0);
            (stream.next_out, stream.avail_out) = grow_c_output(
                &mut compressed,
                stream.total_out,
                CHUNK,
                &mut grew_nonempty_prefix,
            )?;
        }
        let produced = usize::try_from(stream.total_out).map_err(|_| ())?;
        assert!(produced <= compressed.len());
        assert!(
            grew_nonempty_prefix,
            "no nonempty output prefix was rebased"
        );
        compressed.truncate(produced);
        assert_eq!(ReturnCode::try_from(deflateEnd(stream)), Ok(ReturnCode::Ok));

        assert_zlib_roundtrip(&compressed, &source);
        Ok::<(), ()>(())
    })?;
    Ok(())
}

#[test]
fn test_crc32_z() {
    // SAFETY: crc32_z accepts a null pointer for a checksum initialization request.
    assert_eq_rs_ng!(unsafe { crc32_z(0, core::ptr::null(), 0) });
    // SAFETY: crc32_z checks the null input before attempting to read it.
    assert_eq_rs_ng!(unsafe { crc32_z(1, core::ptr::null(), 0) });
    // SAFETY: crc32_z cannot read the null input even with a nonzero caller count.
    assert_eq_rs_ng!(unsafe { crc32_z(2, core::ptr::null(), 32) });
}

#[test]
fn test_crc32_combine64() {
    use libz_rs_sys::z_off64_t;

    let a = 0x98AB_CDEF;
    let b = 0x1234_5678;

    // SAFETY: CRC combination takes scalar values; zero input length requires no buffer.
    assert_eq_rs_ng!(unsafe { crc32_combine64(a, b, 0 as z_off64_t) }, {
        crc32_combine64(a, b, 0 as z_off64_t)
    });
    // SAFETY: The two CRCs and positive length are scalar C arguments, not borrowed memory.
    assert_eq_rs_ng!(unsafe { crc32_combine64(a, b, 32 as z_off64_t) }, {
        crc32_combine64(a, b, 32 as z_off64_t)
    });
    // SAFETY: The maximal 32-bit length is a scalar argument to the CRC combiner.
    assert_eq_rs_ng!(unsafe { crc32_combine64(a, b, i32::MAX as z_off64_t) }, {
        crc32_combine64(a, b, i32::MAX as z_off64_t)
    });

    if core::mem::size_of::<z_off64_t>() == 8 {
        // SAFETY: This ABI exposes a 64-bit scalar length and does not dereference any input.
        assert_eq_rs_ng!(unsafe { crc32_combine64(a, b, i64::MAX as z_off64_t) }, {
            crc32_combine64(a, b, i64::MAX as z_off64_t)
        });
    }
}

#[test]
fn test_adler32_z() {
    // SAFETY: adler32_z uses a null input as the checksum initialization request.
    assert_eq_rs_ng!(unsafe { adler32_z(0, core::ptr::null(), 0) });
    // SAFETY: adler32_z checks the null buffer before any data access.
    assert_eq_rs_ng!(unsafe { adler32_z(1, core::ptr::null(), 0) });
    // SAFETY: The null input with nonzero length probes early validation without a byte span.
    assert_eq_rs_ng!(unsafe { adler32_z(2, core::ptr::null(), 32) });
}

#[test]
fn test_adler32_combine64() {
    use libz_rs_sys::z_off64_t;

    let a = 0x98AB_CDEF;
    let b = 0x1234_5678;

    // SAFETY: The negative combine length is a scalar, and no external memory is read.
    assert_eq_rs_ng!(unsafe { adler32_combine64(a, b, -1 as z_off64_t) }, {
        adler32_combine64(a, b, -1 as z_off64_t)
    });
    // SAFETY: The zero-length combination operates only on scalar checksum inputs.
    assert_eq_rs_ng!(unsafe { adler32_combine64(a, b, 0 as z_off64_t) }, {
        adler32_combine64(a, b, 0 as z_off64_t)
    });
    // SAFETY: The Adler combination uses scalar checksum values and a positive length.
    assert_eq_rs_ng!(unsafe { adler32_combine64(a, b, 32 as z_off64_t) }, {
        adler32_combine64(a, b, 32 as z_off64_t)
    });
    // SAFETY: The large signed length is scalar-only, with no backing byte slice.
    assert_eq_rs_ng!(unsafe { adler32_combine64(a, b, i64::MAX as z_off64_t) }, {
        adler32_combine64(a, b, i64::MAX as z_off64_t)
    });
}

#[test]
fn test_get_crc_table() {
    // SAFETY: The exported table pointer refers to a live static array of 256 CRC entries.
    assert_eq_rs_ng!(unsafe { get_crc_table().read() });
}
