#!/usr/bin/env python3
"""Exercise the production transition helper against a recording test double."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1] / 'src/startup_stubs/d3d12_xs_device.cpp').read_text()
start = source.index('bool fixed_heap_resource(')
end = source.index('\nLONG draw_dump_frame();', start)
helper = source[start:end]
fixture = r'''
#include <cassert>
using D3D12_RESOURCE_STATES = int;
constexpr int D3D12_RESOURCE_BARRIER_TYPE_TRANSITION = 0;
constexpr unsigned D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES = ~0u;
constexpr int D3D12_HEAP_TYPE_DEFAULT = 1, D3D12_HEAP_TYPE_UPLOAD = 2, D3D12_HEAP_TYPE_READBACK = 3;
#define SUCCEEDED(x) ((x) == 0)
struct D3D12_HEAP_PROPERTIES { int Type = 0; };
struct ID3D12Resource {
    int GetHeapProperties(D3D12_HEAP_PROPERTIES* heap, void*) {
        heap->Type = D3D12_HEAP_TYPE_DEFAULT;
        return 0;
    }
};
struct D3D12_RESOURCE_BARRIER {
    int Type;
    struct { ID3D12Resource* pResource; unsigned Subresource; int StateBefore, StateAfter; } Transition;
};
struct ID3D12GraphicsCommandList {
    int count = 0;
    D3D12_RESOURCE_BARRIER last{};
    void ResourceBarrier(unsigned n, const D3D12_RESOURCE_BARRIER* b) { count += n; last = *b; }
};
''' + helper + r'''
int main() {
    ID3D12GraphicsCommandList list;
    ID3D12Resource resource;
    transition(&list, &resource, 0, 0); // already COMMON at Close
    assert(list.count == 0);
    transition(&list, &resource, 4, 0); // restore to COMMON
    assert(list.count == 1 && list.last.Transition.pResource == &resource);
    assert(list.last.Transition.StateBefore == 4 && list.last.Transition.StateAfter == 0);
    assert(list.last.Transition.Subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
    transition(&list, &resource, 4, 4);
    assert(list.count == 1);
}
'''
compiler = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++') or shutil.which('cl')
if not compiler:
    print('SKIP: C++ compiler unavailable')
    raise SystemExit(77)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path / 'fixture.cpp').write_text(fixture)
    exe = path / ('fixture.exe' if os.name == 'nt' else 'fixture')
    if Path(compiler).stem.lower() == 'cl':
        command = [compiler, '/nologo', '/EHsc', '/std:c++17', str(path / 'fixture.cpp'), '/Fe:' + str(exe)]
    else:
        command = [compiler, '-std=c++17', str(path / 'fixture.cpp'), '-o', str(exe)]
    subprocess.run(command, check=True, cwd=tmp)
    subprocess.run([str(exe)], check=True)
print('transition barrier: equal states omitted; different states recorded')
