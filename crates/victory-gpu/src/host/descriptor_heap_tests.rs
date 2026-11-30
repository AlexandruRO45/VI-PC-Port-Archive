use super::*;
use crate::descriptor::host::HostHeap;
use std::sync::Arc;

const SHADER: &str = r#"
#define RS "DescriptorTable(CBV(b0)), RootConstants(num32BitConstants=1, b1), UAV(u0)"
cbuffer Input : register(b0) { uint value; };
cbuffer Output : register(b1) { uint offset; };
RWByteAddressBuffer result : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { result.Store(offset, value); }
"#;

pub(crate) fn upload_constants(host: &Host, values: &[u32]) -> ID3D12Resource {
    let (buffer, mapped) = host
        .upload_buffer(values.len() as u64 * 256)
        .expect("CBV source buffer");
    for (index, value) in values.iter().copied().enumerate() {
        // SAFETY: each value is inside its own aligned part of the mapped upload buffer.
        unsafe { mapped.add(index * 256).cast::<u32>().write(value) };
    }
    buffer
}

struct Probe {
    list: HostList,
    _pipeline: ID3D12PipelineState,
    _root: ID3D12RootSignature,
    _output: ID3D12Resource,
    readback: ID3D12Resource,
    count: usize,
}

impl Probe {
    fn record(host: &Host, slots: &[(&HostHeap, u32)]) -> Self {
        let code = compile(
            SHADER,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .expect("CBV probe shader");
        let list = host.new_list().expect("CBV probe list");
        let size = (slots.len() * size_of::<u32>()) as u64;
        let output = host.uav_buffer(size).expect("CBV probe output");
        let readback = host.read_back_buffer(size).expect("CBV probe readback");
        // SAFETY: the compiled shader contains the root signature. All objects in
        // the commands are live until the probe's completion fence is reached.
        let (root, pipeline) = unsafe {
            let root: ID3D12RootSignature = host
                .device
                .CreateRootSignature(0, &code)
                .expect("CBV probe root signature");
            let pipeline: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("CBV probe pipeline");
            let commands = &list.list;
            commands.ResourceBarrier(&[transition(
                &output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            commands.SetPipelineState(&pipeline);
            for (word, &(heap, index)) in slots.iter().enumerate() {
                commands.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                commands.SetComputeRootSignature(&root);
                commands.SetComputeRootDescriptorTable(0, heap.gpu_handle(index));
                commands.SetComputeRoot32BitConstant(1, word as u32 * 4, 0);
                commands.SetComputeRootUnorderedAccessView(2, output.GetGPUVirtualAddress());
                commands.Dispatch(1, 1, 1);
            }
            commands.ResourceBarrier(&[transition(
                &output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            commands.CopyBufferRegion(&readback, 0, &output, 0, size);
            (root, pipeline)
        };
        list.close();
        Self {
            list,
            _pipeline: pipeline,
            _root: root,
            _output: output,
            readback,
            count: slots.len(),
        }
    }

    /// Call after the probe's completion fence has been reached.
    fn values(&self) -> Vec<u32> {
        let mut mapped = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: self.count * size_of::<u32>(),
        };
        // SAFETY: the GPU copy has finished and the read is within the mapping.
        unsafe {
            self.readback
                .Map(0, Some(&range), Some(&mut mapped))
                .expect("map CBV probe result");
            let values = std::slice::from_raw_parts(mapped.cast::<u32>(), self.count).to_vec();
            let empty = D3D12_RANGE { Begin: 0, End: 0 };
            self.readback.Unmap(0, Some(&empty));
            values
        }
    }
}

fn new_queue(host: &Host) -> ID3D12CommandQueue {
    // SAFETY: a direct queue for the probe's direct command list.
    unsafe {
        host.device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
    }
    .expect("CBV probe queue")
}

fn new_fence(host: &Host) -> ID3D12Fence {
    // SAFETY: creates a fence at zero.
    unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("CBV probe fence")
}

fn submit(queue: &ID3D12CommandQueue, probe: &Probe, done: &ID3D12Fence) {
    // SAFETY: the closed list and its resources remain live through `done`.
    unsafe {
        queue.ExecuteCommandLists(&[Some(
            probe.list.list.cast().expect("CBV probe command list"),
        )]);
        queue.Signal(done, 1).expect("signal CBV probe completion");
    }
}

fn wait(done: &ID3D12Fence) {
    let limit = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        // SAFETY: the completion fence is live.
        let completed = unsafe { done.GetCompletedValue() };
        if completed == 1 {
            return;
        }
        assert_eq!(completed, 0, "device removed during CBV probe");
        assert!(
            std::time::Instant::now() < limit,
            "GPU did not finish the CBV probe"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

pub(crate) fn read_constants(host: &Host, slots: &[(&HostHeap, u32)]) -> Vec<u32> {
    let probe = Probe::record(host, slots);
    let done = new_fence(host);
    let queue = new_queue(host);
    submit(&queue, &probe, &done);
    wait(&done);
    probe.values()
}

#[test]
fn list_keeps_descriptor_owner_through_its_fence_then_releases_on_reset() {
    let Some(host) = host() else {
        eprintln!("skipping fence lifetime test: no D3D12 device");
        return;
    };
    const VALUE: u32 = 0x7ea1_cafe;
    const KEY: windows::core::GUID =
        windows::core::GUID::from_u128(0x6f73c2c9_86af_430f_a4fa_319e89e4a5dd);
    let heap = Arc::new(HostHeap::new(false, 1).expect("descriptor heap"));
    let slot = heap.dynamic(1).expect("dynamic CBV slot");
    let buffer = upload_constants(host, &[VALUE]);
    let marker = new_fence(host);
    let unheld = references(&marker);
    // SAFETY: the marker is owned by the buffer's COM private data until it dies.
    unsafe { buffer.SetPrivateDataInterface(&KEY, &marker) }
        .expect("attach buffer lifetime marker");
    // SAFETY: the live buffer covers the aligned CBV.
    heap.constant_at(slot, &buffer, unsafe { buffer.GetGPUVirtualAddress() }, 256);

    let probe = Probe::record(host, &[(&heap, slot)]);
    probe.list.keep_heap(&heap);
    let weak = Arc::downgrade(&heap);
    drop(heap);
    drop(buffer);
    assert!(
        weak.strong_count() > 0,
        "the recorded list retains the heap owner"
    );
    assert_eq!(
        references(&marker),
        unheld + 1,
        "the descriptor retains its buffer"
    );
    let queue = new_queue(host);
    let gate = new_fence(host);
    let done = new_fence(host);
    // SAFETY: the queue waits behind the gate until after the lifetime observations.
    unsafe { queue.Wait(&gate, 1) }.expect("gate submitted descriptor work");
    submit(&queue, &probe, &done);
    // SAFETY: the completion fence is live.
    let pending = unsafe { done.GetCompletedValue() };
    let heap_retained = weak.upgrade().is_some();
    let buffer_retained = references(&marker);
    // SAFETY: the gate is live and only this test signals it.
    unsafe { gate.Signal(1) }.expect("release descriptor work");
    wait(&done);

    assert_eq!(pending, 0, "the submitted list was fence-gated");
    assert!(heap_retained, "the in-flight list retains the heap owner");
    assert_eq!(
        buffer_retained,
        unheld + 1,
        "the descriptor retains its buffer in flight"
    );
    assert_eq!(probe.values(), [VALUE], "the GPU reads the retained buffer");
    assert_eq!(
        references(&marker),
        unheld + 1,
        "completion leaves the buffer held until reset"
    );
    probe.list.reset();
    assert!(weak.upgrade().is_none(), "reset releases the heap owner");
    assert_eq!(
        references(&marker),
        unheld,
        "reset releases the descriptor's buffer"
    );
}
