//! Concrete adapter between the high-level I/O API and native codec state.
use core::fmt;

use crate::{DeflateError, DeflateFlush, InflateError, InflateFlush};

pub(super) const MZ_NO_FLUSH: isize = DeflateFlush::NoFlush as isize;
pub(super) const MZ_PARTIAL_FLUSH: isize = DeflateFlush::PartialFlush as isize;
pub(super) const MZ_SYNC_FLUSH: isize = DeflateFlush::SyncFlush as isize;
pub(super) const MZ_FULL_FLUSH: isize = DeflateFlush::FullFlush as isize;
pub(super) const MZ_FINISH: isize = DeflateFlush::Finish as isize;

pub(super) const MZ_DEFAULT_WINDOW_BITS: u8 = 15;

use super::mem::{CompressError, DecompressError};
use super::{Compression, FlushCompress, FlushDecompress, Status};
use core::mem::MaybeUninit;

pub(super) struct Inflate {
    inner: crate::Inflate,
    window_bits: u8,
}

impl fmt::Debug for Inflate {
    fn fmt(&self, f: &mut fmt::Formatter) -> Result<(), fmt::Error> {
        write!(
            f,
            "zlib_rs inflate internal state. total_in: {}, total_out: {}",
            self.total_in(),
            self.total_out(),
        )
    }
}

impl From<FlushDecompress> for InflateFlush {
    fn from(value: FlushDecompress) -> Self {
        match value {
            FlushDecompress::None => Self::NoFlush,
            FlushDecompress::Sync => Self::SyncFlush,
            FlushDecompress::Finish => Self::Finish,
        }
    }
}

impl Inflate {
    pub(super) fn make(zlib_header: bool, window_bits: u8) -> Self {
        Self {
            inner: crate::Inflate::new(zlib_header, window_bits),
            window_bits,
        }
    }

    pub(super) fn decompress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: FlushDecompress,
    ) -> Result<Status, DecompressError> {
        let flush = flush.into();

        let result = self.inner.decompress(input, output, flush);

        result.map_err(|source| self.decompress_error(source))
    }

    pub(super) fn decompress_uninit(
        &mut self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
        flush: FlushDecompress,
    ) -> Result<Status, DecompressError> {
        let flush = flush.into();

        let result = self.inner.decompress_uninit(input, output, flush);

        result.map_err(|source| self.decompress_error(source))
    }

    pub(super) fn reset(&mut self, zlib_header: bool) {
        if self.window_bits == MZ_DEFAULT_WINDOW_BITS {
            self.inner.reset(zlib_header);
        } else {
            // zlib_rs::Inflate::reset always restores the default
            // configuration, which would discard the window size and gzip
            // mode selected at construction, so re-create the state instead.
            // Keep only the base-2 logarithm of the window size when
            // resetting a gzip decoder (window_bits + 16) to a raw stream.
            let window_bits = if zlib_header {
                self.window_bits
            } else {
                self.window_bits & 15
            };
            self.inner = crate::Inflate::new(zlib_header, window_bits);
        }
    }
}

impl Inflate {
    #[inline]
    pub(super) const fn total_in(&self) -> u64 {
        self.inner.total_in()
    }

    #[inline]
    pub(super) const fn total_out(&self) -> u64 {
        self.inner.total_out()
    }
}

impl Inflate {
    fn decompress_error(&self, source: InflateError) -> DecompressError {
        let msg = if matches!(source, InflateError::NeedDict { .. }) {
            None
        } else {
            self.inner.error_message()
        };
        DecompressError { source, msg }
    }

    pub(super) fn set_dictionary(&mut self, dictionary: &[u8]) -> Result<u32, DecompressError> {
        self.inner
            .set_dictionary(dictionary)
            .map_err(|source| self.decompress_error(source))
    }
}

pub(super) struct Deflate {
    inner: crate::Deflate,
}

impl fmt::Debug for Deflate {
    fn fmt(&self, f: &mut fmt::Formatter) -> Result<(), fmt::Error> {
        write!(
            f,
            "zlib_rs deflate internal state. total_in: {}, total_out: {}",
            self.total_in(),
            self.total_out(),
        )
    }
}

impl From<FlushCompress> for DeflateFlush {
    fn from(value: FlushCompress) -> Self {
        match value {
            FlushCompress::None => Self::NoFlush,
            FlushCompress::Partial => Self::PartialFlush,
            FlushCompress::Sync => Self::SyncFlush,
            FlushCompress::Full => Self::FullFlush,
            FlushCompress::Finish => Self::Finish,
        }
    }
}

impl Deflate {
    pub(super) fn make(level: Compression, zlib_header: bool, window_bits: u8) -> Self {
        Self {
            inner: crate::Deflate::new(
                i32::try_from(level.level()).unwrap_or(i32::MAX),
                zlib_header,
                window_bits,
            ),
        }
    }

    pub(super) fn compress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: FlushCompress,
    ) -> Result<Status, CompressError> {
        let flush = flush.into();

        let result = self.inner.compress(input, output, flush);

        result.map_err(|source| self.compress_error(source))
    }

    pub(super) fn compress_uninit(
        &mut self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
        flush: FlushCompress,
    ) -> Result<Status, CompressError> {
        let flush = flush.into();

        let result = self.inner.compress_uninit(input, output, flush);

        result.map_err(|source| self.compress_error(source))
    }

    pub(super) fn reset(&mut self) {
        self.inner.reset();
    }
}

impl Deflate {
    #[inline]
    pub(super) const fn total_in(&self) -> u64 {
        self.inner.total_in()
    }

    #[inline]
    pub(super) const fn total_out(&self) -> u64 {
        self.inner.total_out()
    }
}

impl Deflate {
    fn compress_error(&self, source: DeflateError) -> CompressError {
        CompressError::Codec {
            source,
            message: self.inner.error_message(),
        }
    }

    pub(super) fn set_dictionary(&mut self, dictionary: &[u8]) -> Result<u32, CompressError> {
        self.inner
            .set_dictionary(dictionary)
            .map_err(|source| self.compress_error(source))
    }

    pub(super) fn set_level(&mut self, level: Compression) -> Result<(), CompressError> {
        use crate::Status;

        let result = self
            .inner
            .set_level(i32::try_from(level.level()).unwrap_or(i32::MAX));
        match result {
            Ok(Status::Ok) => Ok(()),
            Ok(Status::BufError) => Err(CompressError::InsufficientSpace),
            Ok(Status::StreamEnd) => Err(CompressError::UnexpectedStreamEnd),
            Err(source) => Err(self.compress_error(source)),
        }
    }
}
