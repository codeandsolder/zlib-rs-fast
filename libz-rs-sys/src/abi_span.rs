//! Address-only validation before forming Rust references from C arguments.
//! These checks cannot establish provenance or allocation liveness.

#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
}

impl Span {
    fn new<T>(pointer: *const T, count: usize) -> Option<Self> {
        let bytes = count.checked_mul(core::mem::size_of::<T>())?;
        let start = pointer.addr();
        if bytes > isize::MAX as usize
            || (bytes != 0 && (pointer.is_null() || !pointer.is_aligned()))
        {
            return None;
        }
        Some(Self {
            start,
            end: start.checked_add(bytes)?,
        })
    }

    const fn overlaps(self, other: Self) -> bool {
        // Empty spans do not occupy any byte addresses. The intersection
        // of two half-open nonempty ranges is itself nonempty iff its
        // later start precedes its earlier end.
        if self.start == self.end || other.start == other.end {
            return false;
        }
        let start = if self.start > other.start {
            self.start
        } else {
            other.start
        };
        let end = if self.end < other.end {
            self.end
        } else {
            other.end
        };
        start < end
    }
}

fn disjoint(spans: &[Span]) -> bool {
    let mut remaining = spans;
    while let Some((first, rest)) = remaining.split_first() {
        if rest.iter().any(|other| first.overlaps(*other)) {
            return false;
        }
        remaining = rest;
    }
    true
}

pub fn shells_disjoint<T>(destination: *mut T, source: *const T) -> bool {
    match (Span::new(destination, 1), Span::new(source, 1)) {
        (Some(destination), Some(source)) => disjoint(&[destination, source]),
        _ => false,
    }
}

/// The lengths themselves are writable C objects. Validate their geometry
/// alongside the input and output buffers, including wrapper-width lengths.
pub fn buffers_disjoint<L>(
    destination: *mut u8,
    capacity: usize,
    source: *const u8,
    length: usize,
    destination_length: *mut L,
    source_length: Option<*mut L>,
) -> bool {
    let (Some(output), Some(input), Some(produced)) = (
        Span::new(destination, capacity),
        Span::new(source, length),
        Span::new(destination_length, 1),
    ) else {
        return false;
    };
    if let Some(source_length) = source_length {
        let Some(consumed) = Span::new(source_length, 1) else {
            return false;
        };
        disjoint(&[output, input, produced, consumed])
    } else {
        disjoint(&[output, input, produced])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_rejects_nonrepresentable_address_geometry() {
        // These are numeric address fixtures only; no pointer is dereferenced.
        assert!(Span::new(core::ptr::without_provenance::<u8>(usize::MAX), 2).is_none());
        assert!(Span::new(core::ptr::without_provenance::<u32>(4), usize::MAX).is_none());
        assert!(
            Span::new(
                core::ptr::without_provenance::<u8>(1),
                isize::MAX as usize + 1
            )
            .is_none()
        );
        assert!(Span::new(core::ptr::without_provenance::<u32>(1), 1).is_none());
        assert!(Span::new(core::ptr::null::<u8>(), 1).is_none());
        assert!(Span::new(core::ptr::null::<u8>(), 0).is_some());
    }
}
