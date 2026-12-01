use core::{ffi::c_uint, fmt, mem::MaybeUninit};

use crate::deflate::DeflateConfig;
use crate::inflate::InflateConfig;
use crate::output_buffer::WritableBytes;
use crate::ReturnCode;
pub use crate::{DeflateFlush, InflateFlush};

/// Limit a caller-owned slice to the maximum span representable in the zlib
/// stream fields. Any bytes beyond this chunk remain the caller's responsibility
/// and can be submitted in a later streaming call.
fn abi_avail(len: usize) -> c_uint {
    c_uint::try_from(len).unwrap_or(c_uint::MAX)
}

/// Count actual bytes transferred using the stream's remaining counters, not
/// a subtraction of raw pointer addresses. Detect impossible counter growth.
fn transferred(initial: c_uint, remaining: c_uint) -> Option<u64> {
    initial.checked_sub(remaining).map(u64::from)
}

/// Possible status results of compressing some data or successfully
/// decompressing a block of data.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Status {
    /// Indicates success.
    ///
    /// Means that more input may be needed but isn't available
    /// and/or there's more output to be written but the output buffer is full.
    Ok,

    /// Indicates that forward progress is not possible due to input or output
    /// buffers being empty.
    ///
    /// For compression it means the input buffer needs some more data or the
    /// output buffer needs to be freed up before trying again.
    ///
    /// For decompression this means that more input is needed to continue or
    /// the output buffer isn't large enough to contain the result. The function
    /// can be called again after fixing both.
    BufError,

    /// Indicates that all input has been consumed and all output bytes have
    /// been written. Decompression/compression should not be called again.
    ///
    /// For decompression with zlib streams the adler-32 of the decompressed
    /// data has also been verified.
    StreamEnd,
}

/// Errors that can occur when decompressing.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(i32)]
pub enum InflateError {
    /// Decompressing this input requires a dictionary.
    NeedDict { dict_id: u32 } = 2,
    /// The [`Inflate`] is in an inconsistent state, most likely
    /// due to an invalid configuration parameter.
    StreamError = -2,
    /// The input is not a valid deflate stream.
    DataError = -3,
    /// A memory allocation failed.
    MemError = -4,
}

impl From<InflateError> for ReturnCode {
    fn from(value: InflateError) -> Self {
        match value {
            InflateError::NeedDict { .. } => Self::NeedDict,
            InflateError::StreamError => Self::StreamError,
            InflateError::DataError => Self::DataError,
            InflateError::MemError => Self::MemError,
        }
    }
}

impl InflateError {
    #[must_use = "The error description is the result of this conversion."]
    pub fn as_str(self) -> &'static str {
        ReturnCode::from(self).error_message_str()
    }
}

impl fmt::Display for InflateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NeedDict { dict_id } => write!(f, "need dictionary (Adler-32 {dict_id:08x})"),
            _ => f.write_str(self.as_str()),
        }
    }
}

impl core::error::Error for InflateError {}

// Both owned streams expose the same progress and error contract.
macro_rules! stream_accessors {
    () => {
        /// The number of input bytes consumed so far.
        #[must_use = "The count describes the input consumed by the stream."]
        pub const fn total_in(&self) -> u64 {
            self.total_in
        }

        /// The number of output bytes produced so far.
        #[must_use = "The count describes the output produced by the stream."]
        pub const fn total_out(&self) -> u64 {
            self.total_out
        }

        /// The error message if the previous operation failed.
        #[must_use = "The returned description communicates the error."]
        pub fn error_message(&self) -> Option<&'static str> {
            match &self.inner {
                Err(error) => Some(error.as_str()),
                Ok(inner) if inner.msg.is_null() => None,
                Ok(inner) => {
                    // SAFETY: the owned live stream only points msg at a static,
                    // NUL-terminated zlib error literal.
                    unsafe { core::ffi::CStr::from_ptr(inner.msg).to_str() }.ok()
                }
            }
        }
    };
}

// A caller-owned buffer must never remain attached to the persistent ABI
// stream, including when a codec operation unwinds.
struct BufferAttachment<'a, S> {
    stream: &'a mut S,
    detach: fn(&mut S),
}

impl<S> Drop for BufferAttachment<'_, S> {
    fn drop(&mut self) {
        (self.detach)(self.stream);
    }
}

// Both high-level streams use the exact zlib ABI input/output cursor fields.
// Centralizing the attachment/detachment is a correctness invariant: no caller
// buffer pointer may survive the end of any compress/decompress operation.
macro_rules! with_stream_buffers {
    ($stream:ident, $input:expr, $output:expr, $operation:expr) => {{
        let attachment = BufferAttachment {
            stream: &mut *$stream,
            detach: |stream| {
                stream.next_in.write(core::ptr::null_mut());
                stream.next_out.write(core::ptr::null_mut());
                stream.avail_in.write(0);
                stream.avail_out.write(0);
            },
        };
        let stream = &mut *attachment.stream;
        // ABI avail is a u32, even when a caller passes a larger slice.
        let initial_in = abi_avail($input.len());
        let initial_out = abi_avail($output.len());
        stream.avail_in.write(initial_in);
        stream.avail_out.write(initial_out);
        // The ABI declares next_in mutable even though neither engine writes to input.
        stream.next_in.write($input.as_ptr().cast_mut());
        stream.next_out.write($output.byte_ptr());

        let result = ($operation)(&mut *stream);

        // SAFETY: the attachment initialized both counts and the operation only advances them.
        let (remaining_in, remaining_out) = unsafe {
            (
                stream.avail_in.assume_init(),
                stream.avail_out.assume_init(),
            )
        };
        let consumed = transferred(initial_in, remaining_in);
        let produced = transferred(initial_out, remaining_out);
        drop(attachment);

        (result, consumed, produced)
    }};
}

/// The state that is used to decompress an input.
pub struct Inflate {
    inner: Result<crate::inflate::InflateStream<'static>, InflateError>,
    total_in: u64,
    total_out: u64,
}

#[expect(
    clippy::non_send_fields_in_send_ty,
    reason = "the owned Inflate stream detaches all caller buffers after each call and mutates only through exclusive access"
)]
// SAFETY: The owned decoder exclusively owns its heap state. Callers can only
// change that state through &mut self. Every decode call clears the ephemeral
// input/output pointers before returning, and error_message reads only static
// literals. Sharing immutable access or transferring ownership is therefore safe.
unsafe impl Send for Inflate {}
// SAFETY: Same ownership and exclusive mutation argument as Send above.
unsafe impl Sync for Inflate {}

impl Inflate {
    stream_accessors!();

    /// Create a new instance. This function allocates, and so it is recommended to re-use this
    /// state when possible, using [`Inflate::reset`] as needed.
    ///
    /// This function will:
    ///
    /// - decode a raw deflate stream when `expect_header = false` and `window_bits` is in the
    ///   range `8..=15`
    /// - decode a zlib header followed by a deflate stream when `expect_header = true` and
    ///   `window_bits` is in the range `8..=15`
    /// - decode a gzip header followed by a deflate stream when `expect_header = true` and
    ///   `window_bits` is in the range `16 + 8..=16 + 15`
    /// - decode either a zlib or a gzip header, followed by a deflate stream when
    ///   `expect_header = true` and `window_bits` is in the range `32 + 8..=32 + 15`
    ///
    /// `window_bits` can also be 0 to request that inflate use the window size in the
    /// zlib header of the compressed stream when using zlib.
    ///
    /// Note that when deflating a value of `window_bits = 8` is silently converted to
    /// `window_bits = 9` in most zlib implementations, and hence should be inflated using
    /// `window_bits = 9`.
    ///
    /// Invalid window bits or allocation failures produce a stream that reports
    /// its initialization error when first used, without panicking.
    #[must_use = "The returned stream owns either an initialized state or its deferred error."]
    pub fn new(expect_header: bool, window_bits: u8) -> Self {
        if !expect_header && window_bits == 0 {
            return Self {
                inner: Err(InflateError::StreamError),
                total_in: 0,
                total_out: 0,
            };
        }
        let config = InflateConfig {
            window_bits: if expect_header {
                i32::from(window_bits)
            } else {
                -i32::from(window_bits)
            },
        };
        Self::new_with_config(config)
    }

    /// Construct a decoder directly from a full inflate configuration.
    ///
    /// Invalid configuration or allocation failures are retained and returned
    /// by subsequent stream operations without panicking.
    #[must_use = "The returned stream owns either an initialized state or its deferred error."]
    pub fn new_with_config(config: InflateConfig) -> Self {
        let inner = crate::inflate::InflateStream::new(config).map_err(|code| match code {
            ReturnCode::MemError => InflateError::MemError,
            ReturnCode::DataError => InflateError::DataError,
            _ => InflateError::StreamError,
        });
        Self {
            inner,
            total_in: 0,
            total_out: 0,
        }
    }

    /// Reset the state to allow handling a new stream.
    pub fn reset(&mut self, zlib_header: bool) {
        let mut config = InflateConfig::default();

        if !zlib_header {
            config.window_bits = -config.window_bits;
        }

        self.total_in = 0;
        self.total_out = 0;

        match self.inner.as_mut() {
            Ok(inner) => {
                let _ = crate::inflate::reset_with_config(inner, config);
            }
            Err(_) => self.inner = Self::new_with_config(config).inner,
        }
    }

    /// Decompress `input` and write all decompressed bytes into `output`,
    /// with `flush` defining some details about this.
    ///
    /// # Errors
    ///
    /// Returns [`InflateError`] for malformed compressed data, a missing
    /// dictionary, allocation failure, or invalid stream state.
    pub fn decompress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: InflateFlush,
    ) -> Result<Status, InflateError> {
        self.decompress_into(input, output, flush)
    }

    /// Decompress `input` and write all decompressed bytes into a potentially uninitialized `output`,
    /// with `flush` defining some details about this.
    ///
    /// # Errors
    ///
    /// Returns [`InflateError`] for malformed compressed data, a missing
    /// dictionary, allocation failure, or invalid stream state.
    pub fn decompress_uninit(
        &mut self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
        flush: InflateFlush,
    ) -> Result<Status, InflateError> {
        self.decompress_into(input, output, flush)
    }

    fn decompress_into<O: WritableBytes + ?Sized>(
        &mut self,
        input: &[u8],
        output: &mut O,
        flush: InflateFlush,
    ) -> Result<Status, InflateError> {
        let inner = self.inner.as_mut().map_err(|error| *error)?;
        let (ret, consumed, produced) = with_stream_buffers!(inner, input, output, |stream| {
            // SAFETY: the initialized inflate state and output capability
            // provide valid spans; the wrapper detaches pointers afterward.
            unsafe { crate::inflate::inflate(stream, flush) }
        });

        let (Some(consumed), Some(produced)) = (consumed, produced) else {
            return Err(InflateError::StreamError);
        };
        self.total_in = self.total_in.saturating_add(consumed);
        self.total_out = self.total_out.saturating_add(produced);

        match ret {
            ReturnCode::Ok => Ok(Status::Ok),
            ReturnCode::StreamEnd => Ok(Status::StreamEnd),
            ReturnCode::NeedDict => Err(InflateError::NeedDict {
                dict_id: u32::try_from(inner.adler).map_err(|_| InflateError::StreamError)?,
            }),
            ReturnCode::ErrNo => unreachable!("the rust API does not use files"),
            ReturnCode::StreamError => Err(InflateError::StreamError),
            ReturnCode::DataError => Err(InflateError::DataError),
            ReturnCode::MemError => Err(InflateError::MemError),
            ReturnCode::BufError => Ok(Status::BufError),
            ReturnCode::VersionError => unreachable!("the rust API does not use the version"),
        }
    }

    /// Supply a preset dictionary requested by the compressed stream.
    ///
    /// # Errors
    ///
    /// Returns [`InflateError::DataError`] when the dictionary checksum
    /// does not match, or [`InflateError::StreamError`] for invalid state.
    pub fn set_dictionary(&mut self, dictionary: &[u8]) -> Result<u32, InflateError> {
        let inner = self.inner.as_mut().map_err(|error| *error)?;
        match crate::inflate::set_dictionary(inner, dictionary) {
            ReturnCode::Ok => u32::try_from(inner.adler).map_err(|_| InflateError::StreamError),
            ReturnCode::StreamError => Err(InflateError::StreamError),
            ReturnCode::DataError => Err(InflateError::DataError),
            other => unreachable!("set_dictionary does not return {other:?}"),
        }
    }
}

/// Errors that can occur when compressing.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum DeflateError {
    /// The [`Deflate`] is in an inconsistent state, most likely
    /// due to an invalid configuration parameter.
    InvalidStream = -2,
    /// The input is not a valid deflate stream.
    InvalidData = -3,
    /// A memory allocation failed.
    OutOfMemory = -4,
}

impl From<DeflateError> for ReturnCode {
    fn from(value: DeflateError) -> Self {
        match value {
            DeflateError::InvalidStream => Self::StreamError,
            DeflateError::InvalidData => Self::DataError,
            DeflateError::OutOfMemory => Self::MemError,
        }
    }
}

impl DeflateError {
    #[must_use = "The error description is the result of this conversion."]
    pub fn as_str(self) -> &'static str {
        ReturnCode::from(self).error_message_str()
    }
}

impl fmt::Display for DeflateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl core::error::Error for DeflateError {}

// Translate the native compression operation, not arbitrary public ABI conversions.
const fn deflate_status(value: ReturnCode) -> Result<Status, DeflateError> {
    match value {
        ReturnCode::Ok => Ok(Status::Ok),
        ReturnCode::StreamEnd => Ok(Status::StreamEnd),
        ReturnCode::BufError => Ok(Status::BufError),
        ReturnCode::DataError => Err(DeflateError::InvalidData),
        ReturnCode::MemError => Err(DeflateError::OutOfMemory),
        ReturnCode::StreamError
        | ReturnCode::NeedDict
        | ReturnCode::ErrNo
        | ReturnCode::VersionError => Err(DeflateError::InvalidStream),
    }
}

/// The state that is used to compress an input.
pub struct Deflate {
    inner: Result<crate::deflate::DeflateStream<'static>, DeflateError>,
    total_in: u64,
    total_out: u64,
}

#[expect(
    clippy::non_send_fields_in_send_ty,
    reason = "the owned Deflate stream detaches all caller buffers after each call and mutates only through exclusive access"
)]
// SAFETY: The owned encoder holds its independent state allocation, updates it
// only through &mut self, and removes caller buffer pointers before each public
// call returns. Shared &self methods only inspect counters or static messages.
unsafe impl Send for Deflate {}
// SAFETY: The immutable operations do not mutate or expose the inner allocation.
unsafe impl Sync for Deflate {}

impl Deflate {
    stream_accessors!();

    /// Create a new instance - this allocates so should be done with care.
    ///
    /// The `window_bits` must be in the range `8..=15`, with `15` being most common.
    /// Invalid compression configuration or allocation failures are retained
    /// and reported by subsequent stream operations without panicking.
    #[must_use = "The returned stream owns either an initialized state or its deferred error."]
    pub fn new(level: i32, zlib_header: bool, window_bits: u8) -> Self {
        let config = DeflateConfig {
            window_bits: if zlib_header {
                i32::from(window_bits)
            } else {
                -i32::from(window_bits)
            },
            level,
            ..DeflateConfig::default()
        };

        Self::new_with_config(config)
    }

    /// Create a new instance with the provided [`DeflateConfig`].
    ///
    /// In most cases it is recommended to use the standard [`Deflate::new`] constructor unless
    /// tweaking `mem_level` or `strategy` is desired.
    ///
    /// This allocates, so should be done with care.
    /// Invalid configuration or allocation failures are retained and returned
    /// by subsequent stream operations without panicking.
    #[must_use = "The returned stream owns either an initialized state or its deferred error."]
    pub fn new_with_config(config: DeflateConfig) -> Self {
        let inner = crate::deflate::DeflateStream::new(config).map_err(|code| match code {
            ReturnCode::MemError => DeflateError::OutOfMemory,
            ReturnCode::DataError => DeflateError::InvalidData,
            _ => DeflateError::InvalidStream,
        });
        Self {
            inner,
            total_in: 0,
            total_out: 0,
        }
    }

    /// Prepare the instance for a new stream.
    pub fn reset(&mut self) {
        self.total_in = 0;
        self.total_out = 0;

        if let Ok(inner) = self.inner.as_mut() {
            crate::deflate::reset(inner);
        } else {
            // An invalid or failed initialization has no live stream to reset.
            // Retry the default configuration so callers can recover from it.
            self.inner = Self::new_with_config(DeflateConfig::default()).inner;
        }
    }

    /// Compress `input` and write compressed bytes to `output`,
    /// with `flush` controlling additional characteristics.
    ///
    /// # Errors
    ///
    /// Returns [`DeflateError`] if compression cannot proceed due to
    /// invalid state, input or allocation failure.
    pub fn compress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: DeflateFlush,
    ) -> Result<Status, DeflateError> {
        self.compress_into(input, output, flush)
    }

    /// Compress `input` and write compressed bytes to a potentially uninitialized `output`,
    /// with `flush` controlling additional characteristics.
    ///
    /// # Errors
    ///
    /// Returns [`DeflateError`] if compression cannot proceed due to
    /// invalid state, input or allocation failure.
    pub fn compress_uninit(
        &mut self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
        flush: DeflateFlush,
    ) -> Result<Status, DeflateError> {
        self.compress_into(input, output, flush)
    }

    fn compress_into<O: WritableBytes + ?Sized>(
        &mut self,
        input: &[u8],
        output: &mut O,
        flush: DeflateFlush,
    ) -> Result<Status, DeflateError> {
        let inner = self.inner.as_mut().map_err(|error| *error)?;
        let (ret, consumed, produced) = with_stream_buffers!(inner, input, output, |stream| {
            // SAFETY: with_stream_buffers attaches live, disjoint slices and detaches them on exit.
            deflate_status(unsafe { crate::deflate::deflate(stream, flush) })
        });

        let (Some(consumed), Some(produced)) = (consumed, produced) else {
            return Err(DeflateError::InvalidStream);
        };
        self.total_in = self.total_in.saturating_add(consumed);
        self.total_out = self.total_out.saturating_add(produced);

        ret
    }

    /// Specifies the compression dictionary to use.
    ///
    /// Returns the Adler-32 checksum of the dictionary.
    ///
    /// # Errors
    ///
    /// Returns [`DeflateError::InvalidStream`] for an invalid stream state
    /// or an unusable dictionary.
    pub fn set_dictionary(&mut self, dictionary: &[u8]) -> Result<u32, DeflateError> {
        let inner = self.inner.as_mut().map_err(|error| *error)?;
        match crate::deflate::set_dictionary(inner, dictionary) {
            ReturnCode::Ok => u32::try_from(inner.adler).map_err(|_| DeflateError::InvalidStream),
            ReturnCode::StreamError => Err(DeflateError::InvalidStream),
            other => unreachable!("set_dictionary does not return {other:?}"),
        }
    }

    /// Dynamically updates the compression level.
    ///
    /// This can be used to switch between compression levels for different
    /// kinds of data, or it can be used in conjunction with a call to [`Deflate::reset`]
    /// to reuse the compressor.
    ///
    /// This may return an error if there wasn't enough output space to complete
    /// the compression of the available input data before changing the
    /// compression level. Flushing the stream before calling this method
    /// ensures that the function will succeed on the first call.
    ///
    /// # Errors
    ///
    /// Returns [`DeflateError::InvalidStream`] for invalid compression
    /// parameters or an invalid stream state.
    pub fn set_level(&mut self, level: i32) -> Result<Status, DeflateError> {
        let inner = self.inner.as_mut().map_err(|error| *error)?;
        // Clear these pointers so there can be no use after free.
        inner.next_in.write(core::ptr::null_mut());
        inner.next_out.write(core::ptr::null_mut());

        inner.avail_in.write(0);
        inner.avail_out.write(0);

        // SAFETY: this owned stream has no attached caller buffers; a flush cannot access them.
        match unsafe { crate::deflate::params(inner, level, crate::deflate::Strategy::default()) } {
            ReturnCode::Ok => Ok(Status::Ok),
            ReturnCode::StreamError => Err(DeflateError::InvalidStream),
            ReturnCode::BufError => Ok(Status::BufError),
            other => unreachable!("set_level does not return {other:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "std")]
    #[test]
    fn caller_buffers_detach_during_unwind() -> Result<(), DeflateError> {
        let mut deflate = Deflate::new(6, true, 15);
        let inner = deflate.inner.as_mut().map_err(|error| *error)?;
        let mut output = [0; 64];
        let input = b"data";
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: ((), _, _) = with_stream_buffers!(
                inner,
                input,
                output.as_mut_slice(),
                |stream: &mut crate::deflate::DeflateStream<'_>| {
                    assert!(
                        // SAFETY: this fixture initialized the cursor field before use.
                        unsafe { stream.next_in.assume_init() }.is_null(),
                        "injected operation failure"
                    );
                }
            );
        }));
        assert!(result.is_err());
        assert!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { inner.next_in.assume_init() }.is_null()
        );
        assert!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { inner.next_out.assume_init() }.is_null()
        );
        assert_eq!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { inner.avail_in.assume_init() },
            0
        );
        assert_eq!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { inner.avail_out.assume_init() },
            0
        );
        assert_eq!(
            deflate.compress(input, &mut output, DeflateFlush::Finish),
            Ok(Status::StreamEnd)
        );
        Ok(())
    }

    #[test]
    fn deflate_status_covers_every_abi_return_code() {
        for (code, expected) in [
            (ReturnCode::Ok, Ok(Status::Ok)),
            (ReturnCode::StreamEnd, Ok(Status::StreamEnd)),
            (ReturnCode::BufError, Ok(Status::BufError)),
            (ReturnCode::DataError, Err(DeflateError::InvalidData)),
            (ReturnCode::MemError, Err(DeflateError::OutOfMemory)),
            (ReturnCode::StreamError, Err(DeflateError::InvalidStream)),
            (ReturnCode::NeedDict, Err(DeflateError::InvalidStream)),
            (ReturnCode::ErrNo, Err(DeflateError::InvalidStream)),
            (ReturnCode::VersionError, Err(DeflateError::InvalidStream)),
        ] {
            assert_eq!(deflate_status(code), expected);
        }
    }

    #[test]
    fn invalid_streams_report_initialization_errors_without_panicking() {
        let mut inflate = Inflate::new(false, 0);
        let mut output = [0; 64];
        assert_eq!(
            inflate.decompress(b"", &mut output, InflateFlush::NoFlush),
            Err(InflateError::StreamError)
        );
        assert_eq!(
            inflate.error_message(),
            Some(InflateError::StreamError.as_str())
        );
        inflate.reset(true);
        assert!(inflate.inner.is_ok());

        let mut deflate = Deflate::new(6, true, 0);
        assert_eq!(
            deflate.compress(b"data", &mut output, DeflateFlush::Finish),
            Err(DeflateError::InvalidStream)
        );
        assert_eq!(
            deflate.error_message(),
            Some(DeflateError::InvalidStream.as_str())
        );
        deflate.reset();
        assert!(deflate.inner.is_ok());
        assert_eq!(
            deflate.compress(b"data", &mut output, DeflateFlush::Finish),
            Ok(Status::StreamEnd)
        );
    }

    #[test]
    fn stable_streams_satisfy_external_backend_contract() {
        fn assert_backend<T: Send + Sync>() {}
        assert_backend::<Inflate>();
        assert_backend::<Deflate>();
        let _: Inflate = Inflate::new(true, 15);
        let _: Deflate = Deflate::new(6, true, 15);
    }

    use super::*;

    #[test]
    fn c_availability_clamp_and_transfer_accounting() {
        assert_eq!(abi_avail(0), 0);
        assert_eq!(abi_avail(1), 1);
        let max = c_uint::MAX as usize;
        assert_eq!(abi_avail(max), c_uint::MAX);
        if let Some(too_wide) = max.checked_add(1) {
            assert_eq!(abi_avail(too_wide), c_uint::MAX);
        }
        assert_eq!(transferred(0, 0), Some(0));
        assert_eq!(transferred(19, 4), Some(15));
        assert_eq!(transferred(c_uint::MAX, 0), Some(u64::from(c_uint::MAX)));
        assert_eq!(transferred(4, 19), None);
    }

    #[test]
    fn streaming_deflate_accounts_for_partial_output_and_detaches_caller_buffers(
    ) -> Result<(), &'static str> {
        let source = b"chunked stream input; ".repeat(137);
        let mut encoder = Deflate::new(6, true, 15);
        let mut compressed = Vec::new();
        let mut finished = false;

        for _ in 0..source.len() {
            let consumed = usize::try_from(encoder.total_in())
                .map_err(|_| "stream input offset exceeds usize")?;
            let before_out = encoder.total_out();
            let mut output = [0u8; 7];
            let result = encoder.compress(&source[consumed..], &mut output, DeflateFlush::Finish);
            assert!(matches!(
                result,
                Ok(Status::Ok | Status::BufError | Status::StreamEnd)
            ));

            // No raw caller input or output pointer survives the public call.
            let inner = encoder
                .inner
                .as_ref()
                .map_err(|_| "encoder initialization failed")?;
            assert!(
                // SAFETY: this fixture initialized the cursor field before use.
                unsafe { inner.next_in.assume_init() }.is_null()
            );
            assert!(
                // SAFETY: this fixture initialized the cursor field before use.
                unsafe { inner.next_out.assume_init() }.is_null()
            );
            assert_eq!(
                // SAFETY: this fixture initialized the cursor field before use.
                unsafe { inner.avail_in.assume_init() },
                0
            );
            assert_eq!(
                // SAFETY: this fixture initialized the cursor field before use.
                unsafe { inner.avail_out.assume_init() },
                0
            );

            let written = usize::try_from(encoder.total_out() - before_out)
                .map_err(|_| "compressed chunk exceeds usize")?;
            assert!(written <= output.len());
            compressed.extend_from_slice(&output[..written]);

            if result == Ok(Status::StreamEnd) {
                finished = true;
                break;
            }
            assert!(usize::try_from(encoder.total_in()).ok() != Some(consumed) || written != 0);
        }

        assert!(finished, "streaming compression did not finish");
        assert_eq!(
            encoder.total_in(),
            u64::try_from(source.len()).map_err(|_| "source len exceeds u64")?
        );
        assert_eq!(
            encoder.total_out(),
            u64::try_from(compressed.len()).map_err(|_| "compressed len exceeds u64")?
        );
        // The one-shot uncompress/decompress_slice API translates zlib
        // StreamEnd into Ok once it has consumed the checksum trailer.
        let mut decoded = vec![0; source.len() + 1];
        let (written, code) =
            crate::decompress_slice(&mut decoded, &compressed, InflateConfig::default());
        assert_eq!(code, ReturnCode::Ok);
        assert_eq!(written, source);
        Ok(())
    }

    fn assert_no_caller_buffers_attached(inflate: &Inflate) -> Result<(), &'static str> {
        let inner = inflate
            .inner
            .as_ref()
            .map_err(|_| "decoder initialization failed")?;
        assert!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { inner.next_in.assume_init() }.is_null()
        );
        assert!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { inner.next_out.assume_init() }.is_null()
        );
        assert_eq!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { inner.avail_in.assume_init() },
            0
        );
        assert_eq!(
            // SAFETY: this fixture initialized the cursor field before use.
            unsafe { inner.avail_out.assume_init() },
            0
        );
        Ok(())
    }

    #[test]
    fn safe_inflate_detaches_buffers_with_bounded_output() -> Result<(), &'static str> {
        let source = b"quick brown fox jumps over the lazy dog; ".repeat(36);
        let mut encoder = Deflate::new(6, true, 15);
        let mut compressed = vec![0u8; source.len() + 128];
        assert_eq!(
            encoder.compress(&source, &mut compressed, DeflateFlush::Finish),
            Ok(Status::StreamEnd)
        );
        let compressed_bytes =
            usize::try_from(encoder.total_out()).map_err(|_| "compressed size exceeds usize")?;
        compressed.truncate(compressed_bytes);

        let mut decoder = Inflate::new(true, 15);
        let mut recovered = vec![0u8; source.len()];
        let mut reached_end = false;
        for _ in 0..source.len() {
            let prev_in = decoder.total_in();
            let prev_out = decoder.total_out();
            let old_in = usize::try_from(prev_in).map_err(|_| "input offset exceeds usize")?;
            let old_out = usize::try_from(prev_out).map_err(|_| "output offset exceeds usize")?;
            let end_out = (old_out + 7).min(recovered.len());
            let result = decoder.decompress(
                &compressed[old_in..],
                &mut recovered[old_out..end_out],
                InflateFlush::NoFlush,
            );
            assert_no_caller_buffers_attached(&decoder)?;
            assert!(matches!(
                result,
                Ok(Status::Ok | Status::BufError | Status::StreamEnd)
            ));
            if result == Ok(Status::StreamEnd) {
                reached_end = true;
                break;
            }
            assert!(
                decoder.total_in() != prev_in || decoder.total_out() != prev_out,
                "decompression made no progress with available input and output"
            );
        }
        assert!(
            reached_end,
            "decompression never reported the end of stream"
        );
        assert_eq!(
            decoder.total_in(),
            u64::try_from(compressed.len()).map_err(|_| "compressed length exceeds u64")?
        );
        assert_eq!(
            decoder.total_out(),
            u64::try_from(source.len()).map_err(|_| "plain length exceeds u64")?
        );
        assert_eq!(recovered, source);
        Ok(())
    }

    #[test]
    fn safe_inflate_dictionary_resume_after_detaching_buffers() -> Result<(), &'static str> {
        let dictionary = b"recurring input history - useful to decoder";
        let source = b"recurring input history - useful to decoder, again";
        let mut encoder = Deflate::new(6, true, 15);
        assert!(encoder.set_dictionary(dictionary).is_ok());
        let mut compressed_stream = [0u8; 256];
        assert_eq!(
            encoder.compress(source, &mut compressed_stream, DeflateFlush::Finish),
            Ok(Status::StreamEnd)
        );
        let compressed_len = usize::try_from(encoder.total_out())
            .map_err(|_| "compressed_stream size exceeds usize")?;

        let mut decoder = Inflate::new(true, 15);
        let mut recovered = [0u8; 128];
        let first = decoder.decompress(
            &compressed_stream[..compressed_len],
            &mut recovered,
            InflateFlush::NoFlush,
        );
        assert!(matches!(first, Err(InflateError::NeedDict { .. })));
        assert_no_caller_buffers_attached(&decoder)?;

        // The decompressor retains its format/history state, not a reference
        // to the old caller input or output slices.
        assert!(decoder.set_dictionary(dictionary).is_ok());
        let consumed = usize::try_from(decoder.total_in())
            .map_err(|_| "dictionary-header consumption exceeds usize")?;
        assert_eq!(
            decoder.decompress(
                &compressed_stream[consumed..compressed_len],
                &mut recovered,
                InflateFlush::Finish,
            ),
            Ok(Status::StreamEnd)
        );
        assert_no_caller_buffers_attached(&decoder)?;
        assert_eq!(&recovered[..source.len()], source);
        Ok(())
    }

    #[test]
    fn safe_inflate_drops_caller_buffer_pointers_between_calls() -> Result<(), &'static str> {
        // RFC1950 empty stream. A partial feed must not leave pointers to the
        // temporary caller slices alive while waiting for the next chunk.
        let compressed = [0x78u8, 0x9c, 0x03, 0, 0, 0, 0, 1];
        let mut inflate = Inflate::new(true, 15);
        let mut output = [0u8; 8];

        let partial = inflate.decompress(&compressed[..2], &mut output, InflateFlush::NoFlush);
        assert!(matches!(partial, Ok(Status::Ok | Status::BufError)));
        assert_no_caller_buffers_attached(&inflate)?;
        assert_eq!(inflate.total_in(), 2);

        assert_eq!(
            inflate.decompress(&compressed[2..], &mut output, InflateFlush::Finish),
            Ok(Status::StreamEnd),
        );
        assert_no_caller_buffers_attached(&inflate)?;
        assert_eq!(inflate.total_in(), 8);
        assert_eq!(inflate.total_out(), 0);

        inflate.reset(true);
        let mut bad_output = [MaybeUninit::<u8>::uninit(); 8];
        assert_eq!(
            inflate.decompress_uninit(&[0xff, 0xff], &mut bad_output, InflateFlush::NoFlush),
            Err(InflateError::DataError),
        );
        assert_no_caller_buffers_attached(&inflate)?;
        Ok(())
    }
}
