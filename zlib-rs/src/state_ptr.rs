use core::{
    ops::{Deref, DerefMut},
    ptr::NonNull,
};

/// Live state handle in the typed stream representation. The raw C shell
/// can store null; a typed stream can only be constructed after validation.
/// References to the separately allocated state are confined to each borrow.
#[repr(transparent)]
pub struct StatePtr<T>(NonNull<T>);

impl<T> StatePtr<T> {
    /// # Safety
    /// The pointer must designate a uniquely owned, live initialized T for
    /// the lifetime of the stream, with shared/exclusive accesses confined
    /// to the corresponding borrows of this handle.
    pub(crate) const unsafe fn new(ptr: NonNull<T>) -> Self {
        Self(ptr)
    }

    #[cfg(any(test, feature = "__internal-api"))]
    pub(crate) const fn as_ptr(&self) -> *mut T {
        self.0.as_ptr()
    }
}

impl<T> Deref for StatePtr<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        // SAFETY: the live-state construction contract and the shared
        // borrow establish a readable, initialized T for this borrow.
        unsafe { self.0.as_ref() }
    }
}

impl<T> DerefMut for StatePtr<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: the live-state construction contract and exclusive
        // handle borrow establish unique access to the state.
        unsafe { self.0.as_mut() }
    }
}

const _: () = {
    assert!(core::mem::size_of::<StatePtr<u8>>() == core::mem::size_of::<*mut u8>());
    assert!(core::mem::align_of::<StatePtr<u8>>() == core::mem::align_of::<*mut u8>());
    assert!(core::mem::size_of::<Option<StatePtr<u8>>>() == core::mem::size_of::<*mut u8>());
};
