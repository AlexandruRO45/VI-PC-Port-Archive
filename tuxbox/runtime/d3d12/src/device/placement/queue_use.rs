//! Order access to one native image when several guest queues gather its pages.
//! Only batches that have reached the fronts of their queues compete for images.
//! A future title fence can therefore release an earlier submitted batch.
use super::{QueueAccess, Texture, lock, queue_copies::QueuedCopies, remapped};
use std::collections::HashSet;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY, S_OK};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::core::{Interface, Result};

#[derive(Default)]
pub(super) struct Images {
    busy: Mutex<HashSet<usize>>,
    released: Condvar,
}

impl Images {
    fn at_head(
        &self,
        images: &[usize],
        arrive: impl FnOnce() -> Result<()>,
        run: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        arrive()?;
        let mut busy = self
            .released
            .wait_while(lock(&self.busy), |busy| images.iter().any(|image| busy.contains(image)))
            .unwrap_or_else(|error| error.into_inner());
        busy.extend(images);
        drop(busy);
        let result = run();
        let mut busy = lock(&self.busy);
        for key in images {
            busy.remove(key);
        }
        self.released.notify_all();
        result
    }
}

struct Job {
    fence: ID3D12Fence,
    images: Vec<usize>,
    writes: bool,
    // Keep the recording, scratch, mapped buffers and tile heaps alive until completion.
    _copies: Arc<Vec<QueuedCopies>>,
}

pub(super) struct Worker(mpsc::Sender<Job>);

fn wait(waiter: &crate::diagnostics::WorkerFenceWait, fence: &ID3D12Fence, value: u64) -> Result<()> {
    let _ = waiter.wait("queued texture copy", fence, value);
    loop {
        // SAFETY: the worker owns the fence until its queue has finished this recording.
        let reached = unsafe { fence.GetCompletedValue() };
        if reached == u64::MAX {
            return Err(DXGI_ERROR_DEVICE_REMOVED.into());
        }
        if reached >= value {
            return Ok(());
        }
        // A failure registering an event does not prove the GPU has retired.
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

impl Worker {
    fn for_queue<'a>(access: &'a QueueAccess, images: &Arc<Images>, failed: &Arc<AtomicI32>) -> Result<&'a Self> {
        if let Some(worker) = access.copies.get() {
            return Ok(worker);
        }
        let (sender, jobs) = mpsc::channel::<Job>();
        let images = images.clone();
        let errors = [access.error.clone(), failed.clone()];
        std::thread::Builder::new()
            .name("TuxBox queued texture copies".into())
            .spawn(move || {
                let waiter = crate::diagnostics::WorkerFenceWait::new();
                let remember = |result: Result<()>| {
                    if let Err(error) = &result {
                        for slot in &errors {
                            let _ = slot.compare_exchange(S_OK.0, error.code().0, Ordering::AcqRel, Ordering::Acquire);
                        }
                        crate::diagnostics::recording_error(format_args!("queued texture copy failed: {error}"));
                    }
                    result
                };
                for job in jobs {
                    let done = images.at_head(
                        &job.images,
                        || wait(&waiter, &job.fence, 1),
                        || {
                            // SAFETY: this private fence releases only this recording on its native queue.
                            let _ = remember(unsafe { job.fence.Signal(2).or_else(|_| job.fence.Signal(2)) });
                            wait(&waiter, &job.fence, 3)?;
                            if job.writes {
                                remapped::PUBLICATIONS.fetch_add(1, Ordering::Release);
                            }
                            Ok(())
                        },
                    );
                    if remember(done).is_ok() {
                        // SAFETY: later title signals must observe the CPU cache invalidation above.
                        let _ = remember(unsafe { job.fence.Signal(4).or_else(|_| job.fence.Signal(4)) });
                    }
                }
            })
            .map_err(|_| E_OUTOFMEMORY)?;
        Ok(access.copies.get_or_init(|| Self(sender)))
    }
}

pub(super) struct Batch {
    pub(super) reads: Vec<Arc<Texture>>,
    pub(super) writes: Vec<Arc<Texture>>,
}

fn copy_views<T: Clone>(
    reads: impl Iterator<Item = T>,
    writes: impl Iterator<Item = T>,
    native: impl Fn(&T) -> usize,
) -> (Vec<T>, Vec<T>) {
    let mut seen = HashSet::new();
    let writes: Vec<_> = writes.filter(|view| seen.insert(native(view))).collect();
    // The gather and scatter must use the same representative view of a writer.
    let reads = writes.iter().cloned().chain(reads.filter(|view| seen.insert(native(view)))).collect();
    (reads, writes)
}

impl Batch {
    pub(super) fn new(textures: &[Arc<Texture>], writers: &[Arc<Texture>]) -> Self {
        let reads = textures.iter().filter(|t| t.queue_backing().is_some()).cloned();
        let writes = writers.iter().filter(|t| t.queue_backing().is_some()).cloned();
        let (reads, writes) = copy_views(reads, writes, |texture| texture.native.as_raw().addr());
        Self { reads, writes }
    }

    pub(super) fn execute(
        &self,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        access: &QueueAccess,
        memory: &super::PlacementMemory,
        phases: &[Batch],
        execute: impl FnOnce(&[super::Handoff]) -> Result<()>,
    ) -> Result<()> {
        if self.reads.is_empty() {
            return execute(&[]);
        }
        // SAFETY: queue and device are live; both calls take values or read a description.
        let (kind, fence): (_, ID3D12Fence) =
            unsafe { (queue.GetDesc().Type, device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?) };
        // Record all transfers before issuing the first guest list. A later
        // recording failure must not submit a prefix of the guest's batch.
        let record = |part: &Batch| QueuedCopies::record(device, kind, &part.reads, &part.writes);
        let ordered = !phases.is_empty();
        let copies = Arc::new(if ordered {
            phases.iter().map(record).collect::<Result<Vec<_>>>()?
        } else {
            vec![record(self)?]
        });
        let handoffs = if ordered { super::handoffs::lists(&copies) } else { Vec::new() };
        let worker = Worker::for_queue(access, &memory.queue_images, &memory.failed)?;
        let keys = self.reads.iter().map(|texture| texture.native.as_raw().addr()).collect();
        let job = Job { fence: fence.clone(), images: keys, writes: !self.writes.is_empty(), _copies: copies.clone() };
        // SAFETY: the queue signals arrival behind prior GPU work, then waits for exclusive image access.
        unsafe {
            queue.Signal(&fence, 1)?;
            queue.Wait(&fence, 2)?;
        }
        if worker.0.send(job).is_err() {
            // SAFETY: no native list was issued; release the gate already added to the queue.
            unsafe { fence.Signal(2)? };
            return Err(E_FAIL.into());
        }
        if !ordered {
            for list in &copies[0].before {
                // SAFETY: each closed list matches this queue; the worker retains its backing through fence 3.
                unsafe { queue.ExecuteCommandLists(&[Some(list.clone())]) };
            }
        }
        let result = execute(&handoffs);
        if !ordered && result.is_ok() {
            for list in &copies[0].after {
                // SAFETY: scatter follows the guest lists and the worker retains the recording.
                unsafe { queue.ExecuteCommandLists(&[Some(list.clone())]) };
            }
        }
        // SAFETY: fence 3 releases native resources even if a guest list failed to submit.
        unsafe {
            queue.Signal(&fence, 3).or_else(|_| queue.Signal(&fence, 3))?;
            queue.Wait(&fence, 4)?;
        }
        result
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/queue_use.rs"]
mod tests;
