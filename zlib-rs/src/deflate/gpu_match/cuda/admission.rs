//! Context-wide admission of exclusively leased CUDA workspaces.
use super::{DenseBounds, GpuMatchError, Retirement, resident::LaneCapacity};
use std::sync::{Condvar, Mutex, MutexGuard};

pub(super) const MAX_LANES: usize = 8;

#[derive(Clone, Copy, Debug)]
pub(super) enum Capacity {
    Dense(DenseBounds),
    Resident(LaneCapacity),
}

impl Capacity {
    fn bytes(self) -> Result<usize, GpuMatchError> {
        match self {
            Self::Dense(bounds) => bounds.bytes(),
            Self::Resident(bounds) => bounds.bytes(),
        }
    }

    const fn dense(self) -> bool {
        matches!(self, Self::Dense(_))
    }

    const fn fits(self, requested: Self) -> bool {
        match (self, requested) {
            (Self::Dense(a), Self::Dense(b)) => a.fits(b),
            (Self::Resident(a), Self::Resident(b)) => a.fits(b),
            _ => false,
        }
    }
}

pub(super) struct CreationFailure {
    pub primary: GpuMatchError,
    pub cleanup: Result<(), GpuMatchError>,
}

impl From<GpuMatchError> for CreationFailure {
    fn from(primary: GpuMatchError) -> Self {
        Self {
            primary,
            cleanup: Ok(()),
        }
    }
}

pub(super) struct Cached<T> {
    pub resource: T,
    pub capacity: Capacity,
    pub bytes: usize,
}

struct State<T> {
    idle: Vec<Cached<T>>,
    active: usize,
    dense_active: bool,
    reserved: usize,
    peak_reserved: usize,
    peak_active: usize,
    retirement: Retirement,
    next_ticket: u64,
    serving: u64,
}

impl<T> State<T> {
    fn retire(&mut self, cached: Cached<T>, retire: fn(T) -> Result<(), GpuMatchError>) {
        let result = retire(cached.resource);
        if result.is_ok() {
            self.reserved -= cached.bytes;
        }
        self.retirement.record(result);
    }

    fn activate(&mut self, capacity: Capacity) {
        self.active += 1;
        self.dense_active |= capacity.dense();
        self.peak_active = self.peak_active.max(self.active);
    }

    fn reserve(&mut self, bytes: usize) {
        // Admission establishes that the sum fits the hard context limit.
        self.reserved += bytes;
        self.peak_reserved = self.peak_reserved.max(self.reserved);
    }
}

/// One budget for all allocations owned by this backend's CUDA context.
/// The soft limit preserves headroom; one exclusive oversized lease may use
/// the remainder of the initial free-memory ceiling. Idle retained resources
/// remain charged until their stream-ordered retirement is confirmed.
pub(super) struct Pool<T> {
    budget: usize,
    hard_limit: usize,
    state: Mutex<State<T>>,
    ready: Condvar,
    retire: fn(T) -> Result<(), GpuMatchError>,
}

impl<T> Pool<T> {
    pub(super) const fn new(hard_limit: usize, retire: fn(T) -> Result<(), GpuMatchError>) -> Self {
        Self {
            budget: hard_limit - hard_limit / 4,
            hard_limit,
            state: Mutex::new(State {
                idle: Vec::new(),
                active: 0,
                dense_active: false,
                reserved: 0,
                peak_reserved: 0,
                peak_active: 0,
                retirement: Retirement { error: None },
                next_ticket: 0,
                serving: 0,
            }),
            ready: Condvar::new(),
            retire,
        }
    }

    pub(super) const fn budget(&self) -> usize {
        self.budget
    }

    pub(super) fn can_fit(&self, capacity: Capacity) -> Result<bool, GpuMatchError> {
        Ok(capacity.bytes()? <= self.hard_limit)
    }

    fn lock(&self) -> Result<MutexGuard<'_, State<T>>, GpuMatchError> {
        self.state.lock().map_err(GpuMatchError::poisoned)
    }

    pub(super) fn stats(&self) -> Result<crate::GpuCudaStats, GpuMatchError> {
        let state = self.lock()?;
        let snapshot = crate::GpuCudaStats {
            memory_budget_bytes: self.budget,
            memory_ceiling_bytes: self.hard_limit,
            reserved_bytes: state.reserved,
            peak_reserved_bytes: state.peak_reserved,
            active_lanes: state.active,
            idle_lanes: state.idle.len(),
            peak_active_lanes: state.peak_active,
            dense_active: state.dense_active,
            dense_idle: state.idle.iter().any(|cached| cached.capacity.dense()),
        };
        drop(state);
        Ok(snapshot)
    }

    pub(super) fn acquire(
        &self,
        capacity: Capacity,
        create: impl FnOnce() -> Result<T, CreationFailure>,
    ) -> Result<Lease<'_, T>, GpuMatchError> {
        let bytes = capacity.bytes()?;
        if bytes > self.hard_limit {
            return Err(GpuMatchError::CudaMemoryLimit {
                requested: bytes,
                limit: self.hard_limit,
            });
        }
        let mut state = self.lock()?;
        state.retirement.check()?;
        let ticket = state.next_ticket;
        state.next_ticket = state.next_ticket.wrapping_add(1);
        // FIFO admission prevents a steady stream of small resident jobs
        // from starving a dense or oversized request waiting for VRAM.
        while state.serving != ticket {
            state = self.ready.wait(state).map_err(GpuMatchError::poisoned)?;
        }
        drop(state);
        let _turn = AdmissionTurn(self);
        self.admit(capacity, bytes, create)
    }

    fn admit(
        &self,
        capacity: Capacity,
        bytes: usize,
        create: impl FnOnce() -> Result<T, CreationFailure>,
    ) -> Result<Lease<'_, T>, GpuMatchError> {
        let mut state = self.lock()?;
        loop {
            state.retirement.check()?;
            if !capacity.dense() || !state.dense_active {
                if let Some((index, _)) = state
                    .idle
                    .iter()
                    .enumerate()
                    .filter(|(_, cached)| cached.capacity.fits(capacity))
                    .min_by_key(|(_, cached)| cached.bytes)
                {
                    let cached = state.idle.swap_remove(index);
                    state.activate(capacity);
                    return Ok(Lease::new(self, cached));
                }
                // Dense jobs share one stream and one cache entry. Retire an
                // incompatible dense workspace even if another would fit.
                while let Some(index) = self.reclaim_index(&state, capacity, bytes) {
                    let cached = state.idle.swap_remove(index);
                    state.retire(cached, self.retire);
                    state.retirement.check()?;
                }
                if state.active < MAX_LANES && self.fits_budget(state.reserved, bytes) {
                    // Reserve before allocating. A failed cleanup deliberately
                    // retains the charge and blocks all future admissions.
                    state.reserve(bytes);
                    return match create() {
                        Ok(resource) => {
                            state.activate(capacity);
                            Ok(Lease::new(
                                self,
                                Cached {
                                    resource,
                                    capacity,
                                    bytes,
                                },
                            ))
                        }
                        Err(CreationFailure { primary, cleanup }) => {
                            if cleanup.is_ok() {
                                state.reserved -= bytes;
                            }
                            state.retirement.record(cleanup);
                            Err(primary)
                        }
                    };
                }
            }
            state = self.ready.wait(state).map_err(GpuMatchError::poisoned)?;
        }
    }

    const fn fits_budget(&self, reserved: usize, requested: usize) -> bool {
        if requested > self.budget {
            reserved == 0
        } else {
            reserved <= self.budget - requested
        }
    }

    fn reclaim_index(&self, state: &State<T>, capacity: Capacity, bytes: usize) -> Option<usize> {
        if capacity.dense()
            && let Some(index) = state.idle.iter().position(|cached| cached.capacity.dense())
        {
            return Some(index);
        }
        if !self.fits_budget(state.reserved, bytes) || state.active + state.idle.len() >= MAX_LANES
        {
            return state
                .idle
                .iter()
                .enumerate()
                .max_by_key(|(_, cached)| cached.bytes)
                .map(|(index, _)| index);
        }
        None
    }

    #[cfg(test)]
    pub(super) fn inspect_idle(
        &self,
        mut inspect: impl FnMut(&Cached<T>) -> Result<(), GpuMatchError>,
    ) -> Result<(), GpuMatchError> {
        let state = self.lock()?;
        for cached in &state.idle {
            inspect(cached)?;
        }
        drop(state);
        Ok(())
    }
}

impl<T> Drop for Pool<T> {
    fn drop(&mut self) {
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while let Some(cached) = state.idle.pop() {
            state.retire(cached, self.retire);
        }
    }
}

struct AdmissionTurn<'a, T>(&'a Pool<T>);

impl<T> Drop for AdmissionTurn<'_, T> {
    fn drop(&mut self) {
        let mut state = self
            .0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.serving = state.serving.wrapping_add(1);
        drop(state);
        self.0.ready.notify_all();
    }
}

pub(super) struct Lease<'a, T> {
    pool: &'a Pool<T>,
    cached: Option<Cached<T>>,
    reusable: bool,
}

impl<'a, T> Lease<'a, T> {
    const fn new(pool: &'a Pool<T>, cached: Cached<T>) -> Self {
        Self {
            pool,
            cached: Some(cached),
            reusable: false,
        }
    }

    #[cfg(test)]
    pub(super) fn resource(&self) -> &T {
        &self
            .cached
            .as_ref()
            .unwrap_or_else(|| unreachable!("live lease owns its workspace"))
            .resource
    }

    pub(super) fn run<R>(
        mut self,
        operation: impl FnOnce(&mut T) -> Result<R, GpuMatchError>,
    ) -> Result<R, GpuMatchError> {
        let cached = self
            .cached
            .as_mut()
            .unwrap_or_else(|| unreachable!("live lease owns its workspace"));
        let result = operation(&mut cached.resource);
        self.reusable = result.is_ok();
        result
    }

    #[cfg(test)]
    pub(super) fn capacity(&self) -> Capacity {
        self.cached
            .as_ref()
            .unwrap_or_else(|| unreachable!("live lease owns its workspace"))
            .capacity
    }
}

impl<T> Drop for Lease<'_, T> {
    fn drop(&mut self) {
        if let Some(cached) = self.cached.take() {
            let mut state = self
                .pool
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.active -= 1;
            if cached.capacity.dense() {
                state.dense_active = false;
            }
            if self.reusable && state.retirement.is_healthy() {
                state.idle.push(cached);
            } else {
                state.retire(cached, self.pool.retire);
            }
            drop(state);
            self.pool.ready.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct Fixture {
        id: usize,
        retired: Arc<AtomicUsize>,
        fail: bool,
    }

    fn retire(fixture: Fixture) -> Result<(), GpuMatchError> {
        let Fixture { retired, fail, .. } = fixture;
        retired.fetch_add(1, Ordering::Relaxed);
        drop(retired);
        if fail {
            return Err(GpuMatchError::Message("injected free failure".into()));
        }
        Ok(())
    }

    fn fixture(id: usize, retired: &Arc<AtomicUsize>, fail: bool) -> Fixture {
        Fixture {
            id,
            retired: Arc::clone(retired),
            fail,
        }
    }

    fn dense(words: usize) -> Capacity {
        Capacity::Dense(DenseBounds {
            results: words,
            ..DenseBounds::INITIAL
        })
    }

    fn resident() -> Capacity {
        Capacity::Resident(LaneCapacity::compression(1024 * 1024))
    }

    #[test]
    fn cuda_shared_admission_reclaims_across_modes() -> Result<(), GpuMatchError> {
        let resident = resident();
        let bytes = resident.bytes()?;
        let request = dense(bytes / 4);
        let dense_bytes = request.bytes()?;
        let ceiling = bytes.max(dense_bytes) + bytes / 4;
        let pool = Pool::new(ceiling, retire);
        let retired = Arc::new(AtomicUsize::new(0));
        pool.acquire(resident, || Ok(fixture(1, &retired, false)))?
            .run(|_| Ok(()))?;
        assert_eq!(pool.stats()?.reserved_bytes, bytes);
        pool.acquire(request, || Ok(fixture(2, &retired, false)))?
            .run(|_| Ok(()))?;
        assert_eq!(retired.load(Ordering::Relaxed), 1);
        assert_eq!(pool.stats()?.reserved_bytes, dense_bytes);
        assert!(pool.stats()?.dense_idle);
        pool.acquire(dense(1), || Ok(fixture(3, &retired, false)))?
            .run(|resource| {
                assert_eq!(resource.id, 2);
                Ok(())
            })?;
        pool.acquire(resident, || Ok(fixture(4, &retired, false)))?
            .run(|_| Ok(()))?;
        assert_eq!(retired.load(Ordering::Relaxed), 2);
        assert!(!pool.stats()?.dense_idle);
        assert_eq!(pool.stats()?.reserved_bytes, bytes);
        assert!(pool.stats()?.peak_reserved_bytes <= ceiling);
        Ok(())
    }

    #[test]
    fn cuda_shared_admission_exclusive_oversize_and_impossible_request() -> Result<(), GpuMatchError>
    {
        let capacity = resident();
        let bytes = capacity.bytes()?;
        let pool = Pool::new(bytes, retire);
        let retired = Arc::new(AtomicUsize::new(0));
        pool.acquire(dense(1), || Ok(fixture(1, &retired, false)))?
            .run(|_| Ok(()))?;
        let lease = pool.acquire(capacity, || Ok(fixture(2, &retired, false)))?;
        assert_eq!(pool.stats()?.reserved_bytes, bytes);
        assert_eq!(pool.stats()?.idle_lanes, 0);
        assert_eq!(pool.stats()?.active_lanes, 1);
        lease.run(|_| Ok(()))?;
        let impossible = pool.acquire(dense(bytes), || Ok(fixture(3, &retired, false)));
        assert!(
            matches!(impossible, Err(GpuMatchError::CudaMemoryLimit { limit, requested }) if limit == bytes && requested > bytes)
        );
        pool.acquire(dense(1), || Ok(fixture(4, &retired, false)))?
            .run(|_| Ok(()))?;
        assert_eq!(retired.load(Ordering::Relaxed), 2);
        Ok(())
    }

    #[test]
    fn cuda_shared_admission_failed_operations_and_unwind_retire() -> Result<(), GpuMatchError> {
        let capacity = dense(1);
        let pool = Pool::new(capacity.bytes()? * 4, retire);
        let retired = Arc::new(AtomicUsize::new(0));
        let create = || Ok(fixture(1, &retired, false));
        pool.acquire(capacity, create)?.run(|resource| {
            resource.id += 1;
            Ok(())
        })?;
        pool.acquire(capacity, create)?.run(|resource| {
            assert_eq!(resource.id, 2);
            Ok(())
        })?;
        let failure = pool
            .acquire(capacity, create)?
            .run(|_| Err::<(), _>(GpuMatchError::Message("injected operation error".into())));
        assert!(failure.is_err());
        let unwind = std::panic::catch_unwind(|| {
            pool.acquire(capacity, create)?
                .run::<()>(|_| std::panic::resume_unwind(Box::new("injected operation unwind")))
        });
        assert!(unwind.is_err());
        assert_eq!(retired.load(Ordering::Relaxed), 2);
        assert_eq!(pool.stats()?.reserved_bytes, 0);
        pool.acquire(capacity, create)?.run(|resource| {
            assert_eq!(resource.id, 1);
            Ok(())
        })?;
        Ok(())
    }

    #[test]
    fn cuda_shared_admission_failed_retirement_blocks_both_modes() -> Result<(), GpuMatchError> {
        let resident = resident();
        let bytes = resident.bytes()?;
        let pool = Pool::new(bytes * 4, retire);
        let retired = Arc::new(AtomicUsize::new(0));
        let pending = pool.acquire(resident, || Ok(fixture(1, &retired, false)))?;
        drop(pool.acquire(dense(1), || Ok(fixture(2, &retired, true)))?);
        assert!(
            pool.acquire(resident, || Ok(fixture(3, &retired, false)))
                .is_err()
        );
        assert!(
            pool.acquire(dense(1), || Ok(fixture(4, &retired, false)))
                .is_err()
        );
        pending.run(|_| Ok(()))?;
        assert_eq!(retired.load(Ordering::Relaxed), 2);
        let stats = pool.stats()?;
        assert_eq!(
            (stats.active_lanes, stats.idle_lanes, stats.reserved_bytes),
            (0, 0, dense(1).bytes()?)
        );
        Ok(())
    }

    #[test]
    fn cuda_shared_admission_failed_creation_keeps_uncertain_reservation()
    -> Result<(), GpuMatchError> {
        let capacity = dense(1);
        let bytes = capacity.bytes()?;
        let pool = Pool::<Fixture>::new(bytes * 4, retire);
        let fail = || GpuMatchError::Message("injected constructor error".into());
        assert!(pool.acquire(capacity, || Err(fail().into())).is_err());
        assert_eq!(pool.stats()?.reserved_bytes, 0);
        assert!(
            pool.acquire(capacity, || Err(CreationFailure {
                primary: fail(),
                cleanup: Err(fail())
            }))
            .is_err()
        );
        assert_eq!(pool.stats()?.reserved_bytes, bytes);
        assert!(
            pool.acquire(capacity, || unreachable!(
                "retirement failure must reject creation"
            ))
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn cuda_shared_admission_waiters_do_not_bypass_oversized_request() -> Result<(), GpuMatchError>
    {
        use std::{sync::mpsc, time::Duration};
        let request = resident();
        let bytes = request.bytes()?;
        let pool = Pool::new(bytes, retire);
        let retired = Arc::new(AtomicUsize::new(0));
        let held = pool.acquire(dense(1), || Ok(fixture(0, &retired, false)))?;
        std::thread::scope(|scope| {
            let (order, received) = mpsc::channel();
            let first_order = order.clone();
            let pool_ref = &pool;
            let retired_ref = &retired;
            let first = scope.spawn(move || {
                pool_ref
                    .acquire(request, || Ok(fixture(1, retired_ref, false)))?
                    .run(|_| first_order.send(1).map_err(super::super::failure))
            });
            // Observe the actual queued ticket under the admission lock, not
            // a scheduling-dependent sleep or assumption about thread order.
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while pool.lock()?.next_ticket < 2 {
                if std::time::Instant::now() >= deadline {
                    drop(held);
                    return Err(GpuMatchError::Message(
                        "first waiter did not enqueue".into(),
                    ));
                }
                std::thread::yield_now();
            }
            let second = scope.spawn(move || {
                pool_ref
                    .acquire(dense(1), || Ok(fixture(2, retired_ref, false)))?
                    .run(|_| order.send(2).map_err(super::super::failure))
            });
            held.run(|_| Ok(()))?;
            assert_eq!(
                received
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(super::super::failure)?,
                1
            );
            assert_eq!(
                received
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(super::super::failure)?,
                2
            );
            first
                .join()
                .map_err(|_| GpuMatchError::Message("first admission worker panicked".into()))??;
            second
                .join()
                .map_err(|_| GpuMatchError::Message("second admission worker panicked".into()))??;
            Ok(())
        })
    }
}
