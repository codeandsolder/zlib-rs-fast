//! Direction-specific initialization of the C gzip header contract.
use super::*;
use core::{num::TryFromIntError, ptr::null_mut};

const HEADER_PREFIX: &[u8] = b"\x1f\x8b\x08";
const EXTRA: &[u8] = b"\x00\x01\x02\x03\x04";
const NAME: &[u8] = b"name\0";
const COMMENT: &[u8] = b"comment\0";

#[test]
fn gzip_header_abi_deflate_reads_only_compression_fields() -> Result<(), TryFromIntError> {
    for with_metadata in [false, true] {
        let mut storage = MaybeUninit::<gz_header>::uninit();
        let head = storage.as_mut_ptr();
        let mut stream = z_stream::default();
        let mut output = [0u8; 128];
        stream.next_out = output.as_mut_ptr();
        stream.avail_out = 128;
        let raw = &raw mut stream;
        // SAFETY: the header initializes only the fields required for compression;
        // non-null metadata is static and the output is disjoint and live.
        unsafe {
            (&raw mut (*head).text).write(1);
            (&raw mut (*head).time).write(0x0102_0304);
            (&raw mut (*head).os).write(-1);
            (&raw mut (*head).hcrc).write(1);
            if with_metadata {
                (&raw mut (*head).extra).write(EXTRA.as_ptr().cast_mut());
                (&raw mut (*head).extra_len).write(u32::try_from(EXTRA.len())?);
                (&raw mut (*head).name).write(NAME.as_ptr().cast_mut());
                (&raw mut (*head).comment).write(COMMENT.as_ptr().cast_mut());
            } else {
                (&raw mut (*head).extra).write(null_mut());
                (&raw mut (*head).name).write(null_mut());
                (&raw mut (*head).comment).write(null_mut());
            }
            assert_eq!(
                deflateInit2_(
                    raw,
                    6,
                    Z_DEFLATED,
                    31,
                    8,
                    Z_DEFAULT_STRATEGY,
                    zlibVersion(),
                    c_int::try_from(core::mem::size_of::<z_stream>())?
                ),
                Z_OK
            );
            assert_eq!(deflateSetHeader(raw, head), Z_OK);
            let bound = deflateBound_z(raw, 0);
            assert_eq!(deflate(raw, Z_FINISH), Z_STREAM_END);
            assert!(usize::try_from((*raw).total_out)? <= bound);
            assert_eq!(deflateEnd(raw), Z_OK);
        }
        assert_eq!(&output[..3], HEADER_PREFIX);
        assert_eq!(output[3], if with_metadata { 31 } else { 3 });
        assert_eq!(&output[4..10], b"\x04\x03\x02\x01\x00\xff");
        let crc_offset = if with_metadata {
            assert_eq!(&output[10..12], b"\x05\x00");
            assert_eq!(&output[12..17], EXTRA);
            assert_eq!(&output[17..22], NAME);
            assert_eq!(&output[22..30], COMMENT);
            30
        } else {
            10
        };
        // SAFETY: the complete emitted header prefix is initialized and readable.
        let crc = unsafe { crc32_z(0, output.as_ptr(), crc_offset) }.to_le_bytes();
        assert_eq!(output[crc_offset..crc_offset + 2], crc[..2]);
    }
    Ok(())
}

// A gzip header with all metadata fields followed by an empty final DEFLATE
// block and zero CRC32/ISIZE. It is independent of the encoder above.
const GZIP_WITH_METADATA: &[u8] = b"\x1f\x8b\x08\x1d\x04\x03\x02\x01\x00\xff\x05\x00\x00\x01\x02\x03\x04name\0comment\0\x03\x00\0\0\0\0\0\0\0\0";
const GZIP_WITHOUT_METADATA: &[u8] =
    b"\x1f\x8b\x08\x01\x04\x03\x02\x01\x00\xff\x03\x00\0\0\0\0\0\0\0\0";

struct MetadataBuffers {
    extra: [u8; 4],
    name: [u8; 4],
    comment: [u8; 9],
}

impl MetadataBuffers {
    const fn new() -> Self {
        Self {
            extra: [0xa5; 4],
            name: [0xa5; 4],
            comment: [0xa5; 9],
        }
    }

    /// # Safety
    /// The caller provides writable header storage and keeps these nested
    /// buffers live and exclusive until all registrations have ended.
    unsafe fn bind(&mut self, head: *mut gz_header, capture: bool) {
        // SAFETY: caller provides aligned writable storage; none of these writes reads old values.
        unsafe {
            if capture {
                (&raw mut (*head).extra).write(self.extra.as_mut_ptr());
                (&raw mut (*head).extra_max).write(3);
                (&raw mut (*head).name).write(self.name.as_mut_ptr());
                (&raw mut (*head).name_max).write(3);
                (&raw mut (*head).comment).write(self.comment.as_mut_ptr());
                (&raw mut (*head).comm_max).write(8);
            } else {
                (&raw mut (*head).extra).write(null_mut());
                (&raw mut (*head).name).write(null_mut());
                (&raw mut (*head).comment).write(null_mut());
            }
        }
    }
}

#[test]
fn gzip_header_abi_inflate_writes_outputs_and_skips_unused_capacities(
) -> Result<(), TryFromIntError> {
    for (input, capture, has_metadata) in [
        (GZIP_WITH_METADATA, false, true),
        (GZIP_WITH_METADATA, true, true),
        (GZIP_WITHOUT_METADATA, true, false),
    ] {
        let mut storage = MaybeUninit::<gz_header>::uninit();
        let head = storage.as_mut_ptr();
        let mut buffers = MetadataBuffers::new();
        let mut stream = z_stream::default();
        let mut output = [0u8; 1];
        stream.next_out = output.as_mut_ptr();
        stream.avail_out = 1;
        let raw = &raw mut stream;
        // SAFETY: the header's required inputs are initialized by bind; its output fields
        // and unused capacities remain uninitialized. All buffers are live and disjoint.
        unsafe {
            buffers.bind(head, capture);
            assert_eq!(
                inflateInit2_(
                    raw,
                    31,
                    zlibVersion(),
                    c_int::try_from(core::mem::size_of::<z_stream>())?
                ),
                Z_OK
            );
            assert_eq!(inflateGetHeader(raw, head), Z_OK);
            assert_eq!((*head).done, 0);
            // Every header field can cross input calls, including the two-byte XLEN.
            for (index, byte) in input.iter().enumerate() {
                (*raw).next_in = core::ptr::from_ref(byte);
                (*raw).avail_in = 1;
                let expected = if index + 1 == input.len() {
                    Z_STREAM_END
                } else {
                    Z_OK
                };
                assert_eq!(inflate(raw, Z_NO_FLUSH), expected, "byte {index}");
                assert_eq!((*raw).avail_in, 0);
            }
            assert_eq!((*head).done, 1);
            assert_eq!((*head).text, 1);
            assert_eq!((*head).time, 0x0102_0304);
            assert_eq!((*head).os, 255);
            assert_eq!((*head).xflags, 0);
            assert_eq!((*head).hcrc, 0);
            if has_metadata {
                assert_eq!((*head).extra_len, 5);
            }
            if !has_metadata || !capture {
                assert!((*head).extra.is_null());
                assert!((*head).name.is_null());
                assert!((*head).comment.is_null());
            }
            assert_eq!(inflateEnd(raw), Z_OK);
        }
        if capture && has_metadata {
            assert_eq!(buffers.extra, *b"\x00\x01\x02\xa5");
            assert_eq!(buffers.name, *b"nam\xa5");
            assert_eq!(buffers.comment, *b"comment\0\xa5");
        } else {
            assert_eq!(buffers.extra, [0xa5; 4]);
            assert_eq!(buffers.name, [0xa5; 4]);
            assert_eq!(buffers.comment, [0xa5; 9]);
        }
    }
    Ok(())
}
