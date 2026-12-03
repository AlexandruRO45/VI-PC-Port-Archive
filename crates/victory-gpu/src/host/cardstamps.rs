use super::*;

impl Host {
    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    pub(super) fn card_done(&self, plan: CardPlan) {
        #[cfg(feature = "diagnostics")]
        if let Some(stamps) = plan.stamps.as_ref() {
            stamps.read(&self.queue);
        }
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        if let Some(slot) = plan.up {
            upq::give_back(slot);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    sync: bool,
    compare: bool,
}

#[cfg(feature = "diagnostics")]
impl Stamps {
    pub(super) fn make(host: &Host) -> Option<Self> {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| crate::switch::on("VICTORY_CARD_BATCH_TIMING")) {
            return None;
        }
        let mut heap = None;
        // SAFETY: object creation with a valid timestamp-heap descriptor.
        unsafe {
            host.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 5, NodeMask: 0 },
                &mut heap,
            ).ok()?;
        }
        Some(Self { heap: heap?, back: host.read_back_buffer(40)?, sync: false, compare: false })
    }

    fn read(&self, queue: &ID3D12CommandQueue) {
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: 40 };
        // SAFETY: card_done runs after the queue signal. Only the recorded regions are read.
        unsafe {
            let Ok(hz) = queue.GetTimestampFrequency() else { return };
            if hz == 0 || self.back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return;
            }
            let data = data.cast::<u64>();
            let report = |key, start: usize, end: usize| {
                let elapsed = data.add(end).read().saturating_sub(data.add(start).read());
                crate::copystat::command_took(key, elapsed as f64 * 1_000.0 / hz as f64);
            };
            if self.sync {
                report("card-batch sync", 0, 1);
                report("card-batch hash", 1, 2);
            }
            if self.compare {
                report("card-batch compare", 3, 4);
            }
            self.back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn mark(stamps: Option<&Stamps>, list: &ID3D12GraphicsCommandList, at: u32) {
    if let Some(stamps) = stamps {
        // SAFETY: the command list is recording and the plan owns its query heap.
        unsafe { list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn finish(stamps: Option<&mut Stamps>, list: &ID3D12GraphicsCommandList, first: u32, last: u32) {
    let Some(stamps) = stamps else { return };
    mark(Some(stamps), list, last);
    // SAFETY: this command list recorded each query in the resolved range.
    unsafe {
        list.ResolveQueryData(
            &stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, first, last - first + 1,
            &stamps.back, u64::from(first) * 8,
        );
    }
    if first == 0 { stamps.sync = true; } else { stamps.compare = true; }
}
