#!/usr/bin/env python3
"""Exercise the fixed-heap guard and state tracking with production code."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1] / 'src/startup_stubs/d3d12_xs_device.cpp').read_text()
def extract(start, end):
    return source[source.index(start):source.index(end, source.index(start))]

functions = extract('bool fixed_heap_resource(', '\nLONG draw_dump_frame();')
require = extract('void require_state(Wrapper* self, ID3D12Resource* resource, D3D12_RESOURCE_STATES state)\n{', '\n// State for a draw')
fixture = r'''
#include <cassert>
#include <vector>
#include <utility>
using D3D12_RESOURCE_STATES = unsigned;
constexpr unsigned D3D12_RESOURCE_STATE_GENERIC_READ = 0xAC3, D3D12_RESOURCE_STATE_COPY_DEST = 0x400, D3D12_RESOURCE_STATE_COMMON = 0, OTHER = 8;
constexpr int D3D12_HEAP_TYPE_DEFAULT = 1, D3D12_HEAP_TYPE_UPLOAD = 2, D3D12_HEAP_TYPE_READBACK = 3, D3D12_HEAP_TYPE_CUSTOM = 4;
#define SUCCEEDED(x) ((x) == 0)
struct D3D12_HEAP_PROPERTIES { int Type = 0; };
struct ID3D12Resource { int type; int GetHeapProperties(D3D12_HEAP_PROPERTIES* p, void*) { p->Type = type; return 0; } };
constexpr int D3D12_RESOURCE_BARRIER_TYPE_TRANSITION = 0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES = -1;
struct D3D12_RESOURCE_BARRIER { int Type; struct { ID3D12Resource* pResource; int Subresource; unsigned StateBefore, StateAfter; } Transition; };
struct ID3D12GraphicsCommandList { int barriers = 0; void ResourceBarrier(int, D3D12_RESOURCE_BARRIER*) { ++barriers; } };
FUNCTIONS
struct States : std::vector<std::pair<ID3D12Resource*, unsigned>> {
 auto find(ID3D12Resource* r) { for (auto i = begin(); i != end(); ++i) if (i->first == r) return i; return end(); }
};
struct Pass { States states; };
struct Wrapper { struct { void* real; } data; Pass pass; auto& own() { return data; } };
Pass& pass_of(Wrapper* w) { return w->pass; }
REQUIRE
int main() {
 ID3D12GraphicsCommandList list; Wrapper w{{&list}, {}};
 ID3D12Resource upload{2}, readback{3}, normal{1}, custom{4};
 for (auto* r : {&upload, &readback}) {
  for (unsigned state : {0u, 1u, OTHER, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_COPY_DEST}) {
   require_state(&w, r, state); transition(&list, r, 0, state);
   assert(w.pass.states.empty() && list.barriers == 0);
  }
 }
 require_state(&w, nullptr, OTHER); assert(w.pass.states.empty());
 require_state(&w, &normal, OTHER); assert(w.pass.states.size() == 1 && list.barriers == 1);
 require_state(&w, &custom, OTHER); assert(w.pass.states.size() == 2 && list.barriers == 2);
}
'''.replace('FUNCTIONS', functions).replace('REQUIRE', require)
compiler = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++') or shutil.which('cl')
if not compiler:
    print('SKIP: C++ compiler unavailable')
    raise SystemExit(77)
with tempfile.TemporaryDirectory() as tmp:
    cpp = Path(tmp) / 'fixture.cpp'
    exe = Path(tmp) / ('fixture.exe' if os.name == 'nt' else 'fixture')
    def run(code):
        cpp.write_text(code)
        if Path(compiler).stem.lower() == 'cl':
            command = [compiler, '/nologo', '/EHsc', '/std:c++17', str(cpp), '/Fe:' + str(exe)]
        else:
            command = [compiler, '-std=c++17', str(cpp), '-o', str(exe)]
        subprocess.run(command, check=True, cwd=tmp)
        return subprocess.run([str(exe)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    assert run(fixture) == 0
    for heap in ('UPLOAD', 'READBACK'):
        mutated = fixture.replace('heap.Type == D3D12_HEAP_TYPE_' + heap, 'false')
        assert run(mutated) != 0, heap + ' negative control unexpectedly passed'
print('PASS: fixed heaps remain untracked and never transition; negative control failed')
