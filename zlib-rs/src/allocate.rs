#[cfg(all(
    unix,
    feature = "c-allocator",
    any(test, feature = "__internal-api", not(feature = "rust-allocator"))
))]
use core::ffi::c_int;
use core::{
    alloc::Layout,
    ffi::{c_uint, c_void},
    marker::PhantomData,
    mem,
    ptr::NonNull,
};

#[cfg(all(
    feature = "c-allocator",
    any(test, feature = "__internal-api", not(feature = "rust-allocator"))
))]
#[expect(
    non_camel_case_types,
    reason = "size_t is the standard C allocator ABI type"
)]
type size_t = usize;

const ALIGN: usize = 64;

/// One cache-line of typed allocation storage, shared by Deflate and Inflate.
/// The allocator enforces this alignment even for custom C callbacks.
#[repr(align(64))]
pub struct AlignedAllocationBlock {
    _bytes: [u8; ALIGN],
}
pub const ALLOCATION_BLOCK_BYTES: usize = mem::size_of::<AlignedAllocationBlock>();

const _: () = assert!(mem::align_of::<AlignedAllocationBlock>() == ALIGN);
const _: () = assert!(ALLOCATION_BLOCK_BYTES == ALIGN);

// posix_memalign requires that the alignment be a power of two and a multiple of sizeof(void*).
const _: () = assert!(ALIGN.is_power_of_two());
const _: () = assert!(ALIGN.is_multiple_of(mem::size_of::<*mut c_void>()));

/// Check the C callback's multiplication without wrapping to an undersized allocation.
#[cfg(any(test, feature = "rust-allocator", feature = "c-allocator"))]
fn allocation_size(items: c_uint, size: c_uint) -> Option<usize> {
    usize::try_from(items)
        .ok()?
        .checked_mul(usize::try_from(size).ok()?)
}

/// # Safety
///
/// This function is safe, but must have this type signature to be used elsewhere in the library
#[cfg(all(
    unix,
    feature = "c-allocator",
    any(test, feature = "__internal-api", not(feature = "rust-allocator"))
))]
unsafe extern "C" fn zalloc_c(opaque: *mut c_void, items: c_uint, size: c_uint) -> *mut c_void {
    // SAFETY: declarations match the linked C library's ABI and types.
    unsafe extern "C" {
        fn posix_memalign(memptr: *mut *mut c_void, align: size_t, size: size_t) -> c_int;
    }

    let _ = opaque;
    let mut ptr = core::ptr::null_mut();
    let Some(size) = allocation_size(items, size) else {
        return core::ptr::null_mut();
    };
    if size == 0 {
        return ptr;
    }
    // SAFETY: ALIGN is a power of 2 and multiple of sizeof(void*), as required by posix_memalign.
    // In addition, since posix_memalign is allowed to return a unique but non-null pointer when
    // called with a size of zero, we returned above if the size was zero.
    match unsafe { posix_memalign(&raw mut ptr, ALIGN, size) } {
        0 => ptr,
        _ => core::ptr::null_mut(),
    }
}

/// # Safety
///
/// This function is safe, but must have this type signature to be used elsewhere in the library
#[cfg(all(
    not(unix),
    feature = "c-allocator",
    any(test, feature = "__internal-api", not(feature = "rust-allocator"))
))]
unsafe extern "C" fn zalloc_c(opaque: *mut c_void, items: c_uint, size: c_uint) -> *mut c_void {
    let _ = opaque;

    let Some(size) = allocation_size(items, size) else {
        return core::ptr::null_mut();
    };
    if size == 0 {
        return core::ptr::null_mut();
    }

    // SAFETY: declarations match the linked C library's ABI and types.
    unsafe extern "C" {
        fn malloc(size: size_t) -> *mut c_void;
    }

    // SAFETY: malloc is allowed to return a unique but non-null pointer when given a size
    // of zero. To prevent potentially undefined behavior from such a pointer reaching Rust code
    // and being dereferenced, we handled the zero-size case separately above.
    unsafe { malloc(size) }
}

/// # Safety
///
/// The `ptr` must be allocated with the allocator that is used internally by `zcfree`
#[cfg(all(
    feature = "c-allocator",
    any(test, feature = "__internal-api", not(feature = "rust-allocator"))
))]
unsafe extern "C" fn zfree_c(opaque: *mut c_void, ptr: *mut c_void) {
    // SAFETY: declarations match the linked C library's ABI and types.
    unsafe extern "C" {
        fn free(p: *mut c_void);
    }

    let _ = opaque;
    // SAFETY: The caller ensured that ptr was obtained from the same allocator. Also,
    // free properly handles the case where ptr == NULL.
    unsafe { free(ptr) }
}

/// # Safety
///
/// This function is safe to call.
#[cfg(feature = "rust-allocator")]
unsafe extern "C" fn zalloc_rust(_opaque: *mut c_void, count: c_uint, size: c_uint) -> *mut c_void {
    let Some(size) = allocation_size(count, size) else {
        return core::ptr::null_mut();
    };
    if size == 0 {
        return core::ptr::null_mut();
    }

    // internally, we want to align allocations to 64 bytes (in part for SIMD reasons)
    let Ok(layout) = Layout::from_size_align(size, ALIGN) else {
        return core::ptr::null_mut();
    };

    // SAFETY: alloc requires that the layout have a nonzero size, so we return null
    // above (and never reach this call) if the requested count * size is zero.
    let ptr = unsafe { alloc::alloc::alloc(layout) };

    ptr.cast()
}

/// # Safety
///
/// - `ptr` must be allocated with the rust `alloc::alloc` allocator
/// - `opaque` is a `&usize` that represents the size of the allocation
#[cfg(feature = "rust-allocator")]
unsafe extern "C" fn zfree_rust(opaque: *mut c_void, ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }

    // we can't really do much else. Deallocating with an invalid layout is UB.
    debug_assert!(!opaque.is_null());
    if opaque.is_null() {
        return;
    }

    // SAFETY: The caller ensured that *opaque is valid to dereference.
    let size = unsafe { *opaque.cast::<usize>() };

    // zalloc_rust bypasses the Rust allocator and just returns null when asked to
    // allocate something of zero size. So if a caller tries to
    // free something of zero size, we return here rather than trying to call the
    // Rust deallocator.
    if size == 0 {
        return;
    }

    let Ok(layout) = Layout::from_size_align(size, ALIGN) else {
        return;
    };

    // SAFETY: The caller ensured that ptr was allocated with the `alloc` allocator,
    // and the size check above ensures that we are not trying to use a zero-size layout
    // that would produce undefined behavior in the allocator.
    unsafe { alloc::alloc::dealloc(ptr.cast(), layout) };
}

#[cfg(test)]
const unsafe extern "C" fn zalloc_fail(_: *mut c_void, _: c_uint, _: c_uint) -> *mut c_void {
    core::ptr::null_mut()
}

#[cfg(test)]
const unsafe extern "C" fn zfree_fail(_: *mut c_void, _: *mut c_void) {
    // do nothing
}

/// An allocator whose callback pair and context satisfy the allocation contract.
#[cfg_attr(
    feature = "__internal-api",
    doc = r"
The callback context cannot be modified by safe Rust:

```compile_fail,E0616
use zlib_rs::allocate::Allocator;
fn replace_context(allocator: &mut Allocator<'_>) {
    allocator.opaque = core::ptr::null_mut();
}
```
"
)]
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Allocator<'a> {
    zalloc: crate::c_api::alloc_func,
    zfree: crate::c_api::free_func,
    opaque: crate::c_api::voidpf,
    _marker: PhantomData<&'a ()>,
}

// These are copyable callback configurations, not globally shared mutable allocator objects.
// Keeping them const avoids claiming that arbitrary user-supplied opaque callbacks are Sync.
#[cfg(feature = "rust-allocator")]
pub const RUST: Allocator<'static> = Allocator {
    zalloc: zalloc_rust,
    zfree: zfree_rust,
    opaque: core::ptr::null_mut(),
    _marker: PhantomData,
};

#[cfg(all(
    feature = "c-allocator",
    any(test, feature = "__internal-api", not(feature = "rust-allocator"))
))]
pub const C: Allocator<'static> = Allocator {
    zalloc: zalloc_c,
    zfree: zfree_c,
    opaque: core::ptr::null_mut(),
    _marker: PhantomData,
};

#[cfg(test)]
const FAIL: Allocator<'static> = Allocator {
    zalloc: zalloc_fail,
    zfree: zfree_fail,
    opaque: core::ptr::null_mut(),
    _marker: PhantomData,
};

// Offsets are part of the internal ABI overlay proof, not a way to mutate
// callback configuration.
#[cfg(feature = "rust-allocator")]
pub const DEFAULT_ALLOCATOR: Option<Allocator<'static>> = Some(RUST);
#[cfg(all(not(feature = "rust-allocator"), feature = "c-allocator"))]
pub const DEFAULT_ALLOCATOR: Option<Allocator<'static>> = Some(C);
#[cfg(not(any(feature = "rust-allocator", feature = "c-allocator")))]
pub const DEFAULT_ALLOCATOR: Option<Allocator<'static>> = None;

impl Allocator<'_> {
    pub(crate) const ZALLOC_OFFSET: usize = core::mem::offset_of!(Self, zalloc);
    pub(crate) const ZFREE_OFFSET: usize = core::mem::offset_of!(Self, zfree);
    pub(crate) const OPAQUE_OFFSET: usize = core::mem::offset_of!(Self, opaque);

    /// Bind an allocation callback pair and its context.
    ///
    /// # Safety
    /// The callbacks must form a matching allocator. A successful allocation
    /// must return a fresh writable span of at least the requested size; its
    /// original pointer must be accepted by the matching deallocator. The
    /// context and both callbacks must remain valid for every use of this
    /// configuration (including copies), and for all allocations made with it.
    /// Callbacks must not unwind or invalidate another live allocation.
    #[cfg(any(test, feature = "__internal-api"))]
    pub const unsafe fn from_callbacks(
        zalloc: crate::c_api::alloc_func,
        zfree: crate::c_api::free_func,
        opaque: crate::c_api::voidpf,
    ) -> Self {
        Self {
            zalloc,
            zfree,
            opaque,
            _marker: PhantomData,
        }
    }

    #[must_use = "The callback is needed to configure a raw ABI stream."]
    #[cfg(any(test, feature = "__internal-api"))]
    pub const fn zalloc(&self) -> crate::c_api::alloc_func {
        self.zalloc
    }
    #[must_use = "The callback is needed to configure a raw ABI stream."]
    #[cfg(any(test, feature = "__internal-api"))]
    pub const fn zfree(&self) -> crate::c_api::free_func {
        self.zfree
    }
    #[must_use = "The context is needed to configure a raw ABI stream."]
    #[cfg(any(test, feature = "__internal-api"))]
    pub const fn opaque(&self) -> crate::c_api::voidpf {
        self.opaque
    }
}

impl Allocator<'_> {
    #[cfg(feature = "rust-allocator")]
    fn uses_rust_allocator(&self) -> bool {
        core::ptr::fn_addr_eq(self.zalloc, RUST.zalloc)
            && core::ptr::fn_addr_eq(self.zfree, RUST.zfree)
    }

    fn allocate_layout(&self, layout: Layout) -> *mut c_void {
        // The built-in Rust allocator can honor the exact requested Layout,
        // including alignments larger than the 64-byte C ABI callback alignment.
        // Both callbacks must match: arbitrary C callback pairs use the same
        // prefix-metadata layout for allocation and deallocation.
        #[cfg(feature = "rust-allocator")]
        if self.uses_rust_allocator() {
            // Keep the C allocator size limit despite bypassing its callback.
            // A zero-sized Layout must never be passed to alloc::alloc::alloc.
            if layout.size() == 0 || c_uint::try_from(layout.size()).is_err() {
                return core::ptr::null_mut();
            }

            // SAFETY: Layout was checked by the caller or Layout::array,
            // and its size is nonzero; the caller takes ownership of this block.
            return unsafe { alloc::alloc::alloc(layout).cast() };
        }

        // The C allocator may return any byte alignment. Reserve space for the original
        // callback pointer immediately before an aligned payload pointer. The payload
        // offset is exactly:
        //
        //     size_of::<*mut c_void>() + padding_to_layout_alignment
        //
        // where padding is in 0..layout.align(). This also covers alignments smaller
        // than a pointer without special cases. Keep the original allocation pointer
        // in the prefix so deallocate can return precisely it to zfree.
        let pointer_bytes = core::mem::size_of::<*mut c_void>();
        let Some(extra_space) = pointer_bytes.checked_add(layout.align()) else {
            return core::ptr::null_mut();
        };

        let Some(required_size) = layout.size().checked_add(extra_space) else {
            return core::ptr::null_mut();
        };
        let Ok(allocation_size) = c_uint::try_from(required_size) else {
            return core::ptr::null_mut();
        };
        // SAFETY: the custom C allocator promises a writable allocation of at least
        // allocation_size bytes on success, valid until the matching zfree call.
        let ptr = unsafe { (self.zalloc)(self.opaque, allocation_size, 1) };
        if ptr.is_null() {
            return ptr;
        }

        // SAFETY: extra_space includes the pointer prefix and an entire alignment
        // unit, so these offsets and the eventual payload remain inside the C
        // allocation. Compute padding from the pointer after the metadata prefix.
        let after_prefix = unsafe { ptr.cast::<u8>().add(pointer_bytes) };
        let remainder = after_prefix.addr() % layout.align();
        let padding = (layout.align() - remainder) % layout.align();
        // SAFETY: padding is smaller than layout.align(), and extra_space reserved
        // that entire alignment unit beyond the pointer metadata prefix.
        let aligned = unsafe { after_prefix.add(padding) };

        // SAFETY: aligned is at least pointer_bytes past the allocation start;
        // unaligned access is necessary because the C callback's pointer may not
        // be aligned even for a raw pointer.
        unsafe {
            core::ptr::write_unaligned(aligned.sub(pointer_bytes).cast::<*mut c_void>(), ptr);
        }
        let ptr = aligned.cast::<c_void>();

        debug_assert_eq!(ptr.addr() % layout.align(), 0);

        ptr
    }

    #[must_use = "A successful allocation must be retained and eventually freed."]
    #[cfg(any(test, feature = "__internal-api"))]
    pub fn allocate_raw<T>(&self) -> Option<NonNull<T>> {
        NonNull::new(self.allocate_layout(Layout::new::<T>()).cast())
    }

    #[must_use = "A successful allocation must be retained and eventually freed."]
    pub fn allocate_slice_raw<T>(&self, len: usize) -> Option<NonNull<T>> {
        NonNull::new(self.allocate_layout(Layout::array::<T>(len).ok()?).cast())
    }

    /// # Panics
    ///
    /// - when `len` is 0
    ///
    /// # Safety
    ///
    /// - `ptr` must be allocated with this allocator
    /// - `len` must be the number of `T`s that are in this allocation
    pub unsafe fn deallocate<T>(&self, ptr: *mut T, len: usize) {
        #[cfg(not(feature = "rust-allocator"))]
        let _ = len;
        if !ptr.is_null() {
            // Use the exact original typed Layout for both allocation and free,
            // rather than the fixed 64-byte Layout of the raw Rust C callback.
            #[cfg(feature = "rust-allocator")]
            if self.uses_rust_allocator() {
                // SAFETY: deallocate requires the exact T and len from a previous
                // successful typed allocation. That allocation could succeed only
                // after Layout::array::<T>(len) returned Ok, so this is infallible.
                let layout = unsafe { Layout::array::<T>(len).unwrap_unchecked() };
                assert_ne!(layout.size(), 0, "invalid zero-sized allocation");
                // SAFETY: the caller promises a live pointer allocated by this
                // allocator with precisely T[len]. Both paths use this Layout.
                return unsafe { alloc::alloc::dealloc(ptr.cast(), layout) };
            }

            // General case for c-style allocation
            // SAFETY: allocate_layout allocates extra space at the start so that *ptr is preceded
            // by a pointer holding the pointer to the actual allocation. Therefore, it is safe to
            // subtract size_of::<*const c_void> from pointer, dereference the resulting address,
            // and use that as the argument to the low-level free function.
            unsafe {
                let original_ptr = ptr.cast::<u8>().sub(core::mem::size_of::<*const c_void>());
                let free_ptr = core::ptr::read_unaligned(original_ptr.cast::<*mut c_void>());

                (self.zfree)(self.opaque, free_ptr);
            }
        }
    }
}

/// Reusable test-only C allocator simulating every raw pointer residue.
/// The per-stream context avoids global callbacks and cross-test contention.
#[cfg(test)]
use std::{vec, vec::Vec};

#[cfg(test)]
pub struct MisalignedAlloc {
    pub(super) remainder: usize,
    pub(super) modulus: usize,
    pub(super) fill: u8,
    pub(super) allocations: usize,
    pub(super) frees: usize,
    pub(super) buffers: Vec<(*mut core::ffi::c_void, Vec<u8>)>,
}

/// # Safety
///
/// The opaque pointer must identify the live, exclusively accessible per-test
/// `MisalignedAlloc` context supplied to the matching `z_stream`. Its lifetime
/// extends across every zalloc callback until the corresponding frees.
#[cfg(test)]
pub unsafe extern "C" fn misaligned_alloc_callback(
    opaque: *mut core::ffi::c_void,
    items: crate::c_api::uInt,
    size: crate::c_api::uInt,
) -> *mut core::ffi::c_void {
    // SAFETY: init and copy receive a live pointer to our stack-local allocator context.
    let Some(ctx) = (unsafe { opaque.cast::<MisalignedAlloc>().as_mut() }) else {
        return core::ptr::null_mut();
    };
    let Some(length) = usize::try_from(items)
        .ok()
        .and_then(|count| usize::try_from(size).ok()?.checked_mul(count))
        .and_then(|size| size.checked_add(ctx.modulus))
    else {
        return core::ptr::null_mut();
    };
    // Vec owns the allocation through a raw pointer. Moving the vector
    // into the callback's ownership table does not retag its buffer as
    // moving a uniquely owning Box would.
    let mut data = vec![ctx.fill; length];
    let base = data.as_mut_ptr().addr();
    let delta = (ctx.remainder + ctx.modulus - base % ctx.modulus) % ctx.modulus;
    // SAFETY: the allocation reserves one full alignment unit beyond the requested
    // size, so the shifted pointer still has all requested bytes available.
    let ptr = unsafe { data.as_mut_ptr().add(delta) }.cast();
    ctx.buffers.push((ptr, data));
    ctx.allocations += 1;
    ptr
}

/// # Safety
///
/// The opaque pointer must identify the same live per-test allocator context
/// used for allocation, and `ptr` must be null or a pointer returned by it.
/// The context records unexpected releases as outstanding allocations.
#[cfg(test)]
pub unsafe extern "C" fn misaligned_free_callback(
    opaque: *mut core::ffi::c_void,
    ptr: *mut core::ffi::c_void,
) {
    // SAFETY: zfree is invoked before the stack-local context is destroyed, and
    // receives the exact pointer previously returned by the matching allocator.
    if let Some(ctx) = unsafe { opaque.cast::<MisalignedAlloc>().as_mut() }
        && let Some(index) = ctx.buffers.iter().position(|(address, _)| *address == ptr)
    {
        ctx.buffers.swap_remove(index);
        ctx.frees += 1;
    }
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicPtr, Ordering};
    use std::ptr;
    use std::sync::Mutex;

    use super::*;

    // Nonzero-sized types used throughout the allocator alignment tests.
    // The fields are intentionally not initialized or read.
    #[repr(align(128))]
    struct Align128 {
        _byte: u8,
    }
    #[repr(align(256))]
    struct Align256 {
        _byte: u8,
    }
    #[repr(align(4096))]
    struct Align4096 {
        _byte: u8,
    }

    #[test]
    fn allocation_size_rejects_unrepresentable_products() {
        assert_eq!(allocation_size(0, c_uint::MAX), Some(0));
        assert_eq!(allocation_size(17, 19), Some(323));
        let max_product = u64::from(c_uint::MAX) * u64::from(c_uint::MAX);
        assert_eq!(
            allocation_size(c_uint::MAX, c_uint::MAX),
            usize::try_from(max_product).ok()
        );
    }

    #[cfg(all(feature = "rust-allocator", target_pointer_width = "64"))]
    #[test]
    fn rust_allocator_rejects_oversized_requests_before_narrowing() {
        let beyond_c_uint = u64::from(c_uint::MAX) + 16;
        assert!(
            usize::try_from(beyond_c_uint)
                .is_ok_and(|len| RUST.allocate_slice_raw::<u8>(len).is_none())
        );

        // A representable usize can still exceed Layout's ISIZE_MAX limit. The callback must
        // reject it rather than panic across an extern "C" boundary.
        // SAFETY: the callback ignores its opaque pointer.
        assert!(unsafe { zalloc_rust(ptr::null_mut(), c_uint::MAX, c_uint::MAX) }.is_null());
    }

    static PTR: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
    static MUTEX: Mutex<()> = Mutex::new(());

    unsafe extern "C" fn unaligned_alloc(
        _opaque: *mut c_void,
        _items: c_uint,
        _size: c_uint,
    ) -> *mut c_void {
        PTR.load(Ordering::Relaxed)
    }

    unsafe extern "C" fn unaligned_free(_opaque: *mut c_void, ptr: *mut c_void) {
        let expected = PTR.load(Ordering::Relaxed);
        assert_eq!(expected, ptr);
    }

    fn unaligned_allocator_help<T>() -> Result<(), &'static str> {
        let mut buf = [0u8; 1024];

        // Only one test may install the global mock allocator callback at a time.
        let _guard = MUTEX.lock().map_err(|_| "allocator test mutex poisoned")?;

        for i in 0..64 {
            let ptr = buf[i..].as_mut_ptr().cast();
            PTR.store(ptr, Ordering::Relaxed);

            let allocator = Allocator {
                zalloc: unaligned_alloc,
                zfree: unaligned_free,
                opaque: core::ptr::null_mut(),
                _marker: PhantomData,
            };

            let ptr = allocator
                .allocate_raw::<T>()
                .ok_or("mock allocator failed to return an aligned object")?
                .as_ptr();
            assert_eq!(ptr.addr() % core::mem::align_of::<T>(), 0);
            // SAFETY: the allocation was obtained from allocator for exactly one T.
            unsafe { allocator.deallocate(ptr, 1) };

            let ptr = allocator
                .allocate_slice_raw::<T>(10)
                .ok_or("mock allocator failed to return an aligned slice")?
                .as_ptr();
            assert_eq!(ptr.addr() % core::mem::align_of::<T>(), 0);
            // SAFETY: the allocation was obtained from allocator for ten Ts.
            unsafe { allocator.deallocate(ptr, 10) };
        }
        Ok(())
    }

    #[test]
    fn unaligned_allocator_0() -> Result<(), &'static str> {
        unaligned_allocator_help::<()>()
    }

    #[test]
    fn unaligned_allocator_1() -> Result<(), &'static str> {
        unaligned_allocator_help::<u8>()
    }

    #[test]
    fn unaligned_allocator_2() -> Result<(), &'static str> {
        unaligned_allocator_help::<u16>()
    }
    #[test]
    fn unaligned_allocator_4() -> Result<(), &'static str> {
        unaligned_allocator_help::<u32>()
    }
    #[test]
    fn unaligned_allocator_8() -> Result<(), &'static str> {
        unaligned_allocator_help::<u64>()
    }
    #[test]
    fn unaligned_allocator_16() -> Result<(), &'static str> {
        unaligned_allocator_help::<u128>()
    }

    #[test]
    fn unaligned_allocator_32() -> Result<(), &'static str> {
        #[repr(C, align(32))]
        struct Align32(u8);

        unaligned_allocator_help::<Align32>()
    }

    #[test]
    fn unaligned_allocator_64() -> Result<(), &'static str> {
        #[repr(C, align(64))]
        struct Align64(u8);

        unaligned_allocator_help::<Align64>()
    }

    /// Test every possible C callback pointer residue for each requested
    /// alignment, including alignments larger than the codec's cache-line unit.
    fn check_custom_allocator_alignment<T>() -> Result<(), &'static str> {
        let modulus = mem::align_of::<T>();
        assert!(modulus > ALLOCATION_BLOCK_BYTES);
        for remainder in 0..modulus {
            let mut ctx = MisalignedAlloc {
                remainder,
                modulus,
                fill: 0,
                allocations: 0,
                frees: 0,
                buffers: Vec::new(),
            };
            let allocator = Allocator {
                zalloc: misaligned_alloc_callback,
                zfree: misaligned_free_callback,
                opaque: (&raw mut ctx).cast(),
                _marker: PhantomData,
            };
            let ptr = allocator
                .allocate_raw::<T>()
                .ok_or("overaligned C allocation failed")?;
            assert_eq!(ptr.as_ptr().addr() % modulus, 0);
            // SAFETY: the allocation was obtained for exactly one T.
            unsafe { allocator.deallocate(ptr.as_ptr(), 1) };

            let ptr = allocator
                .allocate_slice_raw::<T>(3)
                .ok_or("overaligned C array allocation failed")?;
            assert_eq!(ptr.as_ptr().addr() % modulus, 0);
            let byte_len = mem::size_of::<T>() * 3;
            // SAFETY: the fresh three-element allocation is writable for byte_len
            // bytes; only raw u8 writes/reads are performed, including its last byte.
            unsafe {
                let bytes = ptr.as_ptr().cast::<u8>();
                bytes.write(0xa5);
                bytes.add(byte_len - 1).write(0x5a);
                assert_eq!(bytes.read(), 0xa5);
                assert_eq!(bytes.add(byte_len - 1).read(), 0x5a);
            }
            // SAFETY: the allocation was obtained for exactly three Ts.
            unsafe { allocator.deallocate(ptr.as_ptr(), 3) };

            assert_eq!(ctx.allocations, 2);
            assert_eq!(ctx.frees, 2);
            assert_eq!(ctx.buffers.len(), 0, "unreleased C allocator buffers");
        }
        Ok(())
    }

    #[test]
    fn custom_allocator_supports_large_alignment() -> Result<(), &'static str> {
        check_custom_allocator_alignment::<Align128>()?;
        check_custom_allocator_alignment::<Align256>()?;
        check_custom_allocator_alignment::<Align4096>()
    }

    #[cfg(feature = "rust-allocator")]
    #[test]
    fn rust_allocator_supports_large_alignment() -> Result<(), &'static str> {
        fn check<T>(count: usize) -> Result<(), &'static str> {
            let ptr = RUST
                .allocate_slice_raw::<T>(count)
                .ok_or("overaligned Rust allocation failed")?;
            assert_eq!(ptr.as_ptr().addr() % mem::align_of::<T>(), 0);
            let byte_len = mem::size_of::<T>() * count;
            // SAFETY: the global allocator returned a writable byte_len-byte block.
            unsafe {
                let bytes = ptr.as_ptr().cast::<u8>();
                bytes.write(0xa5);
                bytes.add(byte_len - 1).write(0x5a);
                assert_eq!(bytes.read(), 0xa5);
                assert_eq!(bytes.add(byte_len - 1).read(), 0x5a);
            }
            // SAFETY: successful allocation used this type and exact element count.
            unsafe { RUST.deallocate(ptr.as_ptr(), count) };
            Ok(())
        }
        check::<Align128>(1)?;
        check::<Align4096>(3)
    }

    #[cfg(feature = "c-allocator")]
    #[test]
    fn default_c_allocator_supports_large_alignment() -> Result<(), &'static str> {
        let ptr = C
            .allocate_slice_raw::<Align4096>(2)
            .ok_or("default C allocator could not provide 4096-byte alignment")?;
        assert_eq!(ptr.as_ptr().addr() % 4096, 0);
        // SAFETY: C allocated two Align4096 objects through the generic
        // alignment-prefix path; this returns the exact original C pointer.
        unsafe { C.deallocate(ptr.as_ptr(), 2) };
        Ok(())
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn oversized_c_alignment_is_rejected_before_callback() -> Result<(), &'static str> {
        unsafe extern "C" fn count_calls(
            opaque: *mut c_void,
            _items: c_uint,
            _size: c_uint,
        ) -> *mut c_void {
            // SAFETY: the test supplies a live exclusive counter throughout the call.
            let count = unsafe { &mut *opaque.cast::<usize>() };
            *count += 1;
            core::ptr::null_mut()
        }

        unsafe extern "C" fn no_free(_: *mut c_void, _: *mut c_void) {}

        let mut calls = 0usize;
        let allocator = Allocator {
            zalloc: count_calls,
            zfree: no_free,
            opaque: (&raw mut calls).cast(),
            _marker: PhantomData,
        };
        let layout = Layout::from_size_align(1, 1usize << 32)
            .map_err(|_| "a 4-GiB alignment should form a valid Layout on 64-bit targets")?;
        assert!(allocator.allocate_layout(layout).is_null());
        assert_eq!(calls, 0);
        Ok(())
    }

    #[cfg(feature = "rust-allocator")]
    #[test]
    fn native_rust_allocation_rejects_zero_sized_types() {
        // The Rust global allocator must not receive zero-sized Layouts.
        assert!(RUST.allocate_raw::<()>().is_none());
        assert!(RUST.allocate_slice_raw::<u8>(0).is_none());
    }

    #[cfg(feature = "rust-allocator")]
    #[test]
    fn mixed_rust_callbacks_use_generic_pointer_metadata() -> Result<(), &'static str> {
        struct Context {
            allocated_bytes: usize,
            frees: usize,
        }

        unsafe extern "C" fn wrapped_rust_free(opaque: *mut c_void, ptr: *mut c_void) {
            // SAFETY: the test passes its live, uniquely borrowed Context via opaque,
            // and this callback is invoked only for the matching Rust allocation.
            let Some(ctx) = (unsafe { opaque.cast::<Context>().as_mut() }) else {
                return;
            };
            let mut size = ctx.allocated_bytes;
            // SAFETY: the built-in Rust callback allocated exactly size bytes at
            // its fixed 64-byte alignment, and this is the original raw pointer.
            unsafe { zfree_rust((&raw mut size).cast(), ptr) };
            ctx.frees += 1;
        }

        let typed_layout = Layout::new::<Align4096>();
        let mut ctx = Context {
            allocated_bytes: typed_layout.size()
                + mem::size_of::<*mut c_void>()
                + typed_layout.align(),
            frees: 0,
        };
        let allocator = Allocator {
            zalloc: RUST.zalloc,
            zfree: wrapped_rust_free,
            opaque: (&raw mut ctx).cast(),
            _marker: PhantomData,
        };
        let ptr = allocator
            .allocate_raw::<Align4096>()
            .ok_or("generic path with a mixed callback pair failed")?;
        assert_eq!(ptr.as_ptr().addr() % typed_layout.align(), 0);
        // SAFETY: this is the pointer returned by the mixed-pair allocator for
        // precisely one Align4096; its free callback releases the original base.
        unsafe { allocator.deallocate(ptr.as_ptr(), 1) };
        assert_eq!(ctx.frees, 1);
        Ok(())
    }

    fn test_allocate_raw_help(allocator: Allocator<'_>) -> Result<(), &'static str> {
        #[repr(C, align(64))]
        struct Align64(u8);

        let ptr = allocator
            .allocate_raw::<Align64>()
            .ok_or("failed to allocate 64-byte aligned object")?;
        // SAFETY: ptr was allocated by allocator for one Align64 and is owned by this test.
        unsafe { allocator.deallocate(ptr.as_ptr(), 1) };
        Ok(())
    }

    #[test]
    fn test_allocate_raw() -> Result<(), &'static str> {
        #[cfg(feature = "rust-allocator")]
        test_allocate_raw_help(RUST)?;

        #[cfg(feature = "c-allocator")]
        test_allocate_raw_help(C)?;

        assert!(FAIL.allocate_raw::<u128>().is_none());
        Ok(())
    }

    #[test]
    fn test_deallocate_null() {
        // SAFETY: all three allocator callback implementations accept a null pointer
        // without consulting their opaque argument or releasing any allocation.
        unsafe {
            #[cfg(feature = "rust-allocator")]
            (RUST.zfree)(core::ptr::null_mut(), core::ptr::null_mut());

            #[cfg(feature = "c-allocator")]
            (C.zfree)(core::ptr::null_mut(), core::ptr::null_mut());

            (FAIL.zfree)(core::ptr::null_mut(), core::ptr::null_mut());
        }
    }

    #[cfg(any(feature = "c-allocator", feature = "rust-allocator"))]
    #[test]
    fn test_allocate_zero_size() {
        // Verify that zero-size allocation requests return a null pointer.
        // SAFETY: zero-sized requests are handled explicitly by these C callbacks;
        // no caller memory or opaque state is read or written.
        unsafe {
            #[cfg(feature = "c-allocator")]
            assert!(zalloc_c(ptr::null_mut(), 1, 0).is_null());
            #[cfg(feature = "c-allocator")]
            assert!(zalloc_c(ptr::null_mut(), 0, 1).is_null());
            #[cfg(feature = "rust-allocator")]
            assert!(zalloc_rust(ptr::null_mut(), 1, 0).is_null());
            #[cfg(feature = "rust-allocator")]
            assert!(zalloc_rust(ptr::null_mut(), 0, 1).is_null());
        }
    }

    #[test]
    fn allocate_more_than_c_uint_max() {
        unsafe extern "C" fn small_alloc(
            _opaque: *mut c_void,
            _items: c_uint,
            _size: c_uint,
        ) -> *mut c_void {
            unreachable!("we should return NULL before this");
        }

        unsafe extern "C" fn small_free(_opaque: *mut c_void, _ptr: *mut c_void) {}

        let mut storage = [0u8; 64];
        let allocator = Allocator {
            zalloc: small_alloc,
            zfree: small_free,
            opaque: storage.as_mut_ptr().cast(),
            _marker: PhantomData,
        };

        let Some(len) = (c_uint::MAX as usize).checked_add(1) else {
            return;
        };
        assert!(allocator.allocate_slice_raw::<u8>(len).is_none());
    }
}
