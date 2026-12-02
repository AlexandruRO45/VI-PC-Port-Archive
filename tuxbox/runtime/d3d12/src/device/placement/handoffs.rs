//! Copies at ordered switches between an Xbox buffer and a native texture.
use super::*;

#[derive(Default, Clone)]
pub(crate) struct Phase {
    pub(crate) reads: Vec<Arc<Texture>>,
    pub(crate) writes: Vec<Arc<Texture>>,
    pub(crate) heaps: Vec<Range<usize>>,
    pub(crate) read_heaps: Vec<Range<usize>>,
    pub(crate) fed_heaps: Vec<Range<usize>>,
    pub(crate) bitmaps: Vec<crate::commands::heap_writes::Use>,
    pub(crate) buffers: crate::device::shader_buffers::ShaderBuffers,
    pub(crate) copies: crate::commands::BufferCopies,
}

pub(crate) struct Handoff {
    pub(crate) at: usize,
    pub(crate) list: ID3D12CommandList,
}

fn boundaries<'a, T: 'a>(phases: impl Iterator<Item = (&'a [T], &'a [T])>) -> impl Iterator<Item = (usize, &'a T)> {
    phases.enumerate().flat_map(|(index, (before, after))| {
        before.iter().map(move |list| (index, list)).chain(after.iter().map(move |list| (index + 1, list)))
    })
}

pub(super) fn lists(copies: &[queue_copies::QueuedCopies]) -> Vec<Handoff> {
    boundaries(copies.iter().map(|copy| (copy.before.as_slice(), copy.after.as_slice())))
        .map(|(at, list)| Handoff { at, list: list.clone() })
        .collect()
}

impl Phase {
    fn resolve(
        &self,
        device: &Device,
        narrow: Option<&dyn Fn(&Texture) -> bool>,
        stable_gate: bool,
    ) -> Result<queue_use::Batch> {
        let (mut reads, mut writes) = (self.reads.clone(), self.writes.clone());
        let views = &device.state.placements.views;
        views.gather(&self.heaps, &self.read_heaps, &self.fed_heaps, narrow, &mut reads, &mut writes);
        let ranges: Vec<_> =
            self.bitmaps.iter().flat_map(|used| used.heaps.iter().map(|heap| heap.range.clone())).collect();
        let mut candidates = Vec::new();
        views.writable(&ranges, &mut candidates);
        writes.extend(candidates.into_iter().map(|(_, texture)| texture));
        if self.copies.conflicts(|| !reads.is_empty(), || !writes.is_empty())
            || remapped::conflicts_in_batch(
                device,
                &reads,
                &writes,
                &self.buffers,
                [&self.heaps, &self.read_heaps, &self.fed_heaps],
                stable_gate,
            )? != remapped::Overlap::Independent
        {
            return Err(windows::core::Error::from_hresult(E_NOTIMPL));
        }
        Ok(queue_use::Batch::new(&reads, &writes))
    }
}

/// Each image use in an ordered batch must be accounted for, including
/// descriptors rewritten after Close. Only native page-backed resources can
/// exchange bytes at GPU boundaries; a host upload mirror would remain stale.
pub(super) fn plan(
    device: &Device,
    phases: &[Phase],
    reads: &[Arc<Texture>],
    writes: &[Arc<Texture>],
    buffers: &crate::device::shader_buffers::ShaderBuffers,
    heaps: [&[Range<usize>]; 3],
    copies: crate::commands::BufferCopies,
    narrow: Option<&dyn Fn(&Texture) -> bool>,
    stable_gate: bool,
) -> Result<Vec<queue_use::Batch>> {
    let mapped = |texture: &Arc<Texture>| texture.queue_mapping().is_some() || texture.mapped_pages().is_some();
    let direct = copies.conflicts(|| reads.iter().any(mapped), || writes.iter().any(mapped));
    let overlap = remapped::conflicts_in_batch(device, reads, writes, buffers, heaps, stable_gate)?;
    if !direct && overlap == remapped::Overlap::Independent {
        return Ok(Vec::new());
    }
    let unsupported = || windows::core::Error::from_hresult(E_NOTIMPL);
    if phases.len() < 2
        || copies.untracked
        || overlap == remapped::Overlap::FixedOrMirroredBuffer
        || reads.iter().chain(writes).any(|t| t.queue_backing().is_none())
    {
        return Err(unsupported());
    }
    let batches: Vec<_> = phases.iter().map(|p| p.resolve(device, narrow, stable_gate)).collect::<Result<_>>()?;
    let image_ids = |textures: &[Arc<Texture>]| -> std::collections::BTreeSet<usize> {
        textures.iter().map(|t| t.native.as_raw().addr()).collect()
    };
    // Per-phase heap resolution can expose additional readers or writers that
    // aggregate heap narrowing dropped. The outer image lease must cover all of them.
    let aggregate = queue_use::Batch::new(reads, writes);
    let mut all_reads = std::collections::BTreeSet::new();
    let mut all_writes = std::collections::BTreeSet::new();
    for batch in &batches {
        all_reads.extend(image_ids(&batch.reads));
        all_writes.extend(image_ids(&batch.writes));
    }
    if all_reads != image_ids(&aggregate.reads) || all_writes != image_ids(&aggregate.writes) {
        return Err(unsupported());
    }
    Ok(batches)
}

#[cfg(test)]
#[path = "../../tests/device/placement/handoffs.rs"]
mod tests;
