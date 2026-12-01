use core::mem::MaybeUninit;

use crate::{adler32::adler32, crc32::Crc32Fold, weak_slice::WeakSliceMut};

// translation guide:
//
// wsize -> buf.capacity()
// wnext -> buf.ptr
// whave -> have
#[derive(Debug)]
pub struct Window<'a> {
    buf: WeakSliceMut<'a, MaybeUninit<u8>>,

    size: usize, // configured logical history capacity, at most the backing allocation
    have: usize, // number of initialized/logically available bytes, bounded by size
    next: usize, // write head
}

impl Window<'_> {
    #[must_use = "The raw parts must be retained to manage the window allocation."]
    #[cfg(any(test, feature = "__internal-api"))]
    pub const fn into_raw_parts(self) -> (*mut u8, usize) {
        let (ptr, len) = self.buf.into_raw_parts();
        (ptr.cast(), len)
    }

    /// Bind caller-owned history storage without assuming any byte is initialized yet.
    ///
    /// # Safety
    ///
    /// `ptr` must address `len` writable bytes and remain uniquely owned for the returned lifetime.
    pub const unsafe fn from_raw_parts(ptr: *mut u8, len: usize) -> Self {
        Self {
            // SAFETY: the constructor contract grants this exact writable span uniquely.
            buf: unsafe { WeakSliceMut::from_raw_parts_mut(ptr.cast(), len) },
            size: len,
            have: 0,
            next: 0,
        }
    }

    #[cfg(test)]
    pub(crate) const fn from_initialized_slice<'a>(storage: &'a mut [u8]) -> Window<'a> {
        // SAFETY: a mutable byte slice is fully initialized, writable, and uniquely borrowed for
        // the returned window lifetime.
        unsafe { Window::<'a>::from_raw_parts(storage.as_mut_ptr(), storage.len()) }
    }

    #[must_use = "The boolean reports whether the collection is empty."]
    #[cfg(any(test, feature = "__internal-api"))]
    pub const fn is_empty(&self) -> bool {
        self.size() == 0
    }

    #[must_use = "The size describes the window capacity."]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Physical storage remains allocated across resets and size changes.
    #[cfg(any(test, feature = "__internal-api"))]
    pub(super) const fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Select the configured history extent within the owned storage.
    /// The whole-buffer decoder has no history allocation and remains empty.
    pub(super) fn set_size(&mut self, size: usize) {
        if self.buf.is_empty() {
            return;
        }
        assert!(size <= self.buf.len());
        if size != self.size {
            self.clear();
            self.size = size;
        }
    }

    /// Number of initialized logical history bytes, saturating at `size()`.
    #[must_use = "The count describes the available window history."]
    pub const fn have(&self) -> usize {
        self.have
    }

    /// Position where the next byte will be written
    #[must_use = "The returned index describes the next window write position."]
    pub const fn next(&self) -> usize {
        self.next
    }

    #[must_use = "The returned empty window must be retained to use it."]
    pub const fn empty() -> Self {
        Self {
            buf: WeakSliceMut::empty(),
            size: 0,
            have: 0,
            next: 0,
        }
    }

    pub const fn clear(&mut self) {
        self.have = 0;
        self.next = 0;
    }

    ///
    /// # Panics
    ///
    /// Panics if the logical history length exceeds storage or a partially filled
    /// window's write cursor differs from the initialized prefix length.
    #[must_use = "The borrowed bytes are the result of this accessor."]
    pub fn as_slice(&self) -> &[u8] {
        assert!(self.have <= self.size, "inflate history stays in-bounds");
        if self.have < self.size {
            assert_eq!(self.next, self.have, "partial inflate history is a prefix");
        }
        // SAFETY: before the circular window fills, `extend` initializes exactly `0..have` and
        // keeps `next == have`. Once `have == len`, every byte has been initialized.
        unsafe { self.buf.as_slice()[..self.have].assume_init_ref() }
    }

    #[must_use = "The pointer is the result of this accessor."]
    #[cfg(any(test, feature = "__internal-api"))]
    pub const fn as_ptr(&self) -> *const u8 {
        self.buf.as_ptr().cast()
    }

    /// Return the logical inflate dictionary as at most two contiguous segments, oldest first.
    ///
    /// Before the circular window fills, all history is one initialized prefix. Once full, `next`
    /// points at the oldest byte, so the logical dictionary is the tail followed by the head.
    #[must_use = "Both returned segments describe the current history."]
    #[cfg(any(test, feature = "__internal-api"))]
    pub fn dictionary_segments(&self) -> (&[u8], &[u8]) {
        let initialized = self.as_slice();
        if self.have < self.size() {
            debug_assert_eq!(self.next, self.have);
            (initialized, &[])
        } else {
            debug_assert!(self.next <= self.have);
            let (head, tail) = initialized.split_at(self.next);
            (tail, head)
        }
    }

    #[cfg(test)]
    fn extend_adler32(&mut self, slice: &[u8], checksum: &mut u32) {
        self.extend(slice, 0, true, checksum, &mut Crc32Fold::new());
    }

    pub(crate) fn extend(
        &mut self,
        slice: &[u8],
        flags: i32,
        update_checksum: bool,
        checksum: &mut u32,
        crc_fold: &mut Crc32Fold,
    ) {
        // Checksum every incoming byte, even when only its trailing window
        // survives as history. The checksum is independent of the ring split.
        if update_checksum {
            if flags != 0 {
                crc_fold.fold(slice);
            } else {
                *checksum = adler32(*checksum, slice);
            }
        }

        let len = slice.len();
        let wsize = self.size();

        if len >= wsize {
            let window_slice = &slice[len - wsize..];
            self.buf.as_mut_slice()[..wsize].write_copy_of_slice(window_slice);
            self.next = 0;
            self.have = wsize;
            return;
        }

        let end_len = Ord::min(wsize - self.next, len);
        let (end_part, start_part) = slice.split_at(end_len);

        self.buf.as_mut_slice()[self.next..][..end_part.len()].write_copy_of_slice(end_part);

        if start_part.is_empty() {
            self.next += end_len;
            if self.next == wsize {
                self.next = 0;
            }
            if self.have < wsize {
                self.have += end_len;
            }
        } else {
            self.buf.as_mut_slice()[..start_part.len()].write_copy_of_slice(start_part);
            self.next = start_part.len();
            self.have = wsize;
        }
    }

    #[cfg(test)]
    #[must_use = "A successful window allocation must be retained and eventually released."]
    pub fn new_in<'a>(
        alloc: &crate::inflate::Allocator<'a>,
        window_bits: usize,
    ) -> Option<Window<'a>> {
        let len = 1 << window_bits;
        let ptr = alloc.allocate_slice_raw::<u8>(len)?;

        // SAFETY: the allocator returned a unique writable allocation of exactly len bytes.
        Some(unsafe { Window::<'a>::from_raw_parts(ptr.as_ptr(), len) })
    }

    /// Clone only proven-initialized history into independent raw storage.
    ///
    /// # Safety
    /// `ptr` must be valid and uniquely writable for `self.buf.len()` bytes, and must not overlap
    /// this window's backing allocation.
    #[cfg(any(test, feature = "__internal-api"))]
    pub(super) unsafe fn clone_to(&self, ptr: *mut u8) -> Self {
        let len = self.buf.len();
        let initialized = self.as_slice();
        // SAFETY: initialized covers only live history; clone_to guarantees non-overlap,
        // writable destination storage and enough space for its full extent.
        unsafe { core::ptr::copy_nonoverlapping(initialized.as_ptr(), ptr, initialized.len()) };

        Self {
            // SAFETY: clone_to guarantees the destination is uniquely writable for len bytes.
            buf: unsafe { WeakSliceMut::from_raw_parts_mut(ptr.cast(), len) },
            size: self.size,
            have: self.have,
            next: self.next,
        }
    }
}

/// Caller-owned `inflateBack` output/history storage.
///
/// Unlike ordinary inflate's [`Window`], this backing allocation is allowed to start completely
/// uninitialized. Keeping it as `MaybeUninit<u8>` means callback mode cannot accidentally
/// materialize a typed byte slice over unwritten tail storage. History is represented only as
/// "no previous full window" or "one complete previous full window"; the current output prefix is
/// owned by `BackOutput`.
#[cfg(any(test, feature = "__internal-api"))]
#[derive(Debug)]
pub struct BackWindow<'a> {
    buf: WeakSliceMut<'a, MaybeUninit<u8>>,
    has_full_history: bool,
}

#[cfg(any(test, feature = "__internal-api"))]
impl BackWindow<'_> {
    /// Bind caller-owned scratch storage without reading or initializing it.
    ///
    /// # Safety
    ///
    /// `ptr` must be writable for `len` bytes and remain uniquely owned for the returned lifetime.
    pub const unsafe fn from_raw_parts(ptr: *mut u8, len: usize) -> Self {
        Self {
            // SAFETY: the constructor contract grants unique mutable access to the full span.
            buf: unsafe { WeakSliceMut::from_raw_parts_mut(ptr.cast(), len) },
            has_full_history: false,
        }
    }

    pub(crate) const fn empty() -> Self {
        Self {
            buf: WeakSliceMut::empty(),
            has_full_history: false,
        }
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub(crate) const fn buffer_size(&self) -> usize {
        self.buf.len()
    }

    pub(crate) const fn history_len(&self) -> usize {
        if self.has_full_history {
            self.buf.len()
        } else {
            0
        }
    }

    pub(crate) const fn mark_full_history(&mut self) {
        self.has_full_history = true;
    }

    pub(crate) const fn clear(&mut self) {
        self.has_full_history = false;
    }

    /// Borrow storage without asserting that its unwritten tail is initialized.
    pub(crate) const fn as_uninit_slice(&mut self) -> &mut [MaybeUninit<u8>] {
        self.buf.as_mut_slice()
    }
}

#[cfg(test)]
impl<'a> BackWindow<'a> {
    pub(crate) const fn from_initialized_slice(storage: &'a mut [u8]) -> Self {
        // SAFETY: representing initialized writable bytes as `MaybeUninit<u8>` only weakens the
        // initialization guarantee while preserving the exclusive borrow.
        unsafe { Self::from_raw_parts(storage.as_mut_ptr(), storage.len()) }
    }

    pub(crate) const fn from_window_storage(window: Window<'a>) -> Self {
        let (ptr, len) = window.into_raw_parts();
        // SAFETY: `Window` owns this writable storage uniquely for its lifetime. Its initialized
        // history is tracked logically, while both window types keep the backing bytes as
        // `MaybeUninit<u8>`, so transferring the raw storage does not strengthen initialization.
        unsafe { Self::from_raw_parts(ptr, len) }
    }
}

#[cfg(all(test, feature = "rust-allocator"))]
mod test {
    use super::*;

    fn alloc_window(window_bits_log2: usize) -> Result<Window<'static>, &'static str> {
        Window::new_in(&crate::allocate::RUST, window_bits_log2)
            .ok_or("inflate window test allocation failed")
    }

    /// Release the single allocation that belongs to a test-created window.
    fn free_window(window: Window<'static>) {
        let (ptr, size) = window.into_raw_parts();
        // SAFETY: alloc_window created this allocation with RUST. It is now
        // consumed and no references into its backing storage survive.
        unsafe { crate::allocate::RUST.deallocate(ptr, size) };
    }

    #[test]
    fn back_window_tracks_only_complete_previous_history() {
        let mut storage = [MaybeUninit::<u8>::uninit(); 8];
        // SAFETY: storage is writable for len bytes and stays borrowed for the whole test.
        let mut window =
            unsafe { BackWindow::from_raw_parts(storage.as_mut_ptr().cast(), storage.len()) };

        assert_eq!(window.history_len(), 0);
        window.mark_full_history();
        assert_eq!(window.history_len(), storage.len());
        window.clear();
        assert_eq!(window.history_len(), 0);
    }

    #[test]
    fn raw_constructor_does_not_initialize_backing_storage() {
        use core::mem::MaybeUninit;

        let mut storage = [MaybeUninit::new(0xa5u8); 80];
        // SAFETY: storage is uniquely writable for its full length in this test scope.
        let window = unsafe { Window::from_raw_parts(storage.as_mut_ptr().cast(), storage.len()) };
        assert_eq!(window.have(), 0);
        assert_eq!(window.as_slice(), &[]);

        let (ptr, len) = window.into_raw_parts();
        // SAFETY: this test initialized every backing byte to 0xa5 before constructing the window.
        let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
        assert!(bytes.iter().all(|&byte| byte == 0xa5));
    }

    #[test]
    fn clone_copies_only_initialized_history_prefix() {
        use core::mem::MaybeUninit;

        let mut source_storage = [MaybeUninit::<u8>::uninit(); 16];
        let mut destination_storage = [MaybeUninit::new(0x5au8); 16];
        // SAFETY: source_storage is uniquely writable for its entire test lifetime.
        let mut source = unsafe {
            Window::from_raw_parts(source_storage.as_mut_ptr().cast(), source_storage.len())
        };
        let mut checksum = 0;
        source.extend_adler32(&[1, 2, 3, 4, 5], &mut checksum);

        // SAFETY: destination_storage is independently writable, initialized, and at least
        // source.size() bytes long; neither storage span overlaps the other.
        let cloned = unsafe { source.clone_to(destination_storage.as_mut_ptr().cast()) };
        assert_eq!(cloned.have(), 5);
        assert_eq!(cloned.next(), 5);
        assert_eq!(cloned.size(), 16);
        assert_eq!(cloned.as_slice(), &[1, 2, 3, 4, 5]);

        // SAFETY: destination_storage was initialized to 0x5a before clone_to. The clone must not
        // touch the uninitialized logical tail, so those initialized sentinel bytes remain intact.
        let destination = unsafe { destination_storage.assume_init_ref() };
        assert_eq!(&destination[..5], &[1, 2, 3, 4, 5]);
        assert!(destination[5..].iter().all(|&byte| byte == 0x5a));
    }

    #[test]
    fn window_init() -> Result<(), &'static str> {
        let window = alloc_window(2)?;
        assert_eq!(window.size(), 4);
        assert_eq!(window.have(), 0);
        assert!(!window.is_empty());
        let start = window.as_ptr();
        let size = window.size();
        let (ptr, len) = window.into_raw_parts();
        assert_eq!(ptr.cast_const(), start);
        assert_eq!(len, size);
        // SAFETY: this allocation came from RUST and into_raw_parts consumed its sole owner.
        unsafe { crate::allocate::RUST.deallocate(ptr, len) };
        Ok(())
    }

    #[test]
    fn extend_in_bounds() -> Result<(), &'static str> {
        let mut checksum = 0;

        let mut window = alloc_window(4)?;

        window.extend_adler32(&[1; 5], &mut checksum);
        assert_eq!(window.have, 5);
        assert_eq!(window.next, 5);

        let slice = window.as_slice();
        assert_eq!(&[1, 1, 1, 1, 1], slice);

        window.extend_adler32(&[2; 7], &mut checksum);
        assert_eq!(window.have, 12);
        assert_eq!(window.next, 12);

        let slice = window.as_slice();
        assert_eq!(&[1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2], slice);

        assert_eq!(checksum, 6_946_835);

        free_window(window);
        Ok(())
    }

    #[test]
    fn extend_crosses_bounds() -> Result<(), &'static str> {
        let mut checksum = 0;

        let mut window = alloc_window(2)?;

        window.extend_adler32(&[1; 3], &mut checksum);
        assert_eq!(window.have, 3);
        assert_eq!(window.next, 3);

        let slice = window.as_slice();
        assert_eq!(&[1, 1, 1], slice);

        window.extend_adler32(&[2; 3], &mut checksum);
        assert_eq!(window.have, 4);
        assert_eq!(window.next, 2);

        let slice = window.as_slice();
        assert_eq!(&[2, 2, 1, 2], slice);

        assert_eq!(checksum, 1_769_481);

        free_window(window);
        Ok(())
    }

    #[test]
    fn crc_tracks_original_input_across_wrap_and_replacement() {
        let mut storage = [0u8; 8];
        let mut window = Window::from_initialized_slice(&mut storage);
        let mut checksum = 0;
        let mut crc = Crc32Fold::new();

        window.extend(&[10, 11, 12], 1, true, &mut checksum, &mut crc);
        window.extend(&[13, 14, 15, 16, 17, 18], 1, true, &mut checksum, &mut crc);
        assert_eq!(window.next(), 1);
        assert_eq!(window.have(), 8);
        let (tail, head) = window.dictionary_segments();
        assert_eq!(tail, &[11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(head, &[18]);

        window.extend(
            &[19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
            1,
            true,
            &mut checksum,
            &mut crc,
        );
        assert_eq!(window.as_slice(), &[25, 26, 27, 28, 29, 30, 31, 32]);
        assert_eq!(window.next(), 0);

        let expected = crc32fast::hash(&(10u8..=32).collect::<Vec<_>>());
        assert_eq!(crc.finish(), expected);
    }

    #[test]
    fn dictionary_segments_preserve_logical_history_order() -> Result<(), &'static str> {
        let mut checksum = 0;
        let mut window = alloc_window(2)?;

        window.extend_adler32(&[1, 2, 3], &mut checksum);
        let (first, second) = window.dictionary_segments();
        assert_eq!(first, &[1, 2, 3]);
        assert_eq!(second, &[]);

        window.extend_adler32(&[4, 5, 6], &mut checksum);
        let (first, second) = window.dictionary_segments();
        assert_eq!(first, &[3, 4]);
        assert_eq!(second, &[5, 6]);

        free_window(window);
        Ok(())
    }

    #[test]
    fn extend_out_of_bounds() -> Result<(), &'static str> {
        let mut checksum = 0;

        let mut window = alloc_window(3)?;

        // adds 9 numbers, that won't fit into a window of size 8
        window.extend_adler32(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &mut checksum);
        assert_eq!(window.have, 8);
        assert_eq!(window.next, 0);

        let slice = window.as_slice();
        assert_eq!(&[2, 3, 4, 5, 6, 7, 8, 9], slice);

        assert_eq!(checksum, 10_813_485);

        free_window(window);
        Ok(())
    }
}
