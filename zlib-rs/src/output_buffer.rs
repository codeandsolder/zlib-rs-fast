use core::mem::MaybeUninit;

/// Writable byte storage used by Rust-facing compression/decompression helpers.
///
/// Both initialized and potentially-uninitialized byte slices are valid destinations. Keeping
/// their types distinct until the caller-visible boundary avoids manufacturing a
/// `MaybeUninit` view over memory that Rust already knows is initialized.
///
/// # Safety
/// Implementors must provide a valid exclusively writable span of at least
/// `len()` bytes through `byte_ptr()`, for the lifetime of the mutable borrow.
/// The span must remain valid while the codec uses it; `discards_tail()` may
/// be true only if bytes beyond the initialized prefix will never be exposed.
pub unsafe trait WritableBytes {
    fn byte_ptr(&mut self) -> *mut u8;
    fn len(&self) -> usize;

    /// True only when the operation owns all writable storage and commits
    /// just its reported prefix, discarding the contents of the remaining
    /// capacity. Caller-provided slices must retain their untouched tail.
    fn discards_tail(&self) -> bool {
        false
    }
}

// SAFETY: the exclusive slice supplies exactly its initialized byte extent.
unsafe impl WritableBytes for [u8] {
    #[inline]
    fn byte_ptr(&mut self) -> *mut u8 {
        self.as_mut_ptr()
    }

    #[inline]
    fn len(&self) -> usize {
        <[u8]>::len(self)
    }
}

// SAFETY: MaybeUninit<u8> has the same size and alignment as u8; the slice
// exclusively owns the full writable byte span.
unsafe impl WritableBytes for [MaybeUninit<u8>] {
    #[inline]
    fn byte_ptr(&mut self) -> *mut u8 {
        self.as_mut_ptr().cast()
    }

    #[inline]
    fn len(&self) -> usize {
        <[MaybeUninit<u8>]>::len(self)
    }
}

/// Expose exactly the prefix that a writer has proven initialized.
///
/// # Safety
///
/// Every element of `output[..initialized]` must have been initialized as a valid `u8`.
#[inline]
#[cfg(any(test, feature = "__internal-api"))]
pub unsafe fn assume_init_prefix(output: &mut [MaybeUninit<u8>], initialized: usize) -> &mut [u8] {
    assert!(
        initialized <= output.len(),
        "initialized prefix exceeds output storage"
    );
    // SAFETY: guaranteed by the caller; the untouched tail remains MaybeUninit and is not exposed.
    unsafe { output[..initialized].assume_init_mut() }
}
