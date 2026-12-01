#!/usr/bin/env python3
"""Exercise the real submission filter and close/reset state assignments with fake lists."""
import os
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1] / 'src/startup_stubs/d3d12_xs_device.cpp').read_text()
start = source.index('        for (UINT i = 0; i < count; ++i) {', source.index('void __stdcall queue_execute'))
end = source.index('        bool split = false;', start)
filter_code = source[start:end]
close_start = source.index('    state.list_ready = SUCCEEDED(hr);', source.index('HRESULT __stdcall list_close'))
close_end = source.index('    if (FAILED(hr)) {', close_start)
close_code = source[close_start:close_end]
reset_start = source.index('                    state.list_close_failed = false;', source.index('HRESULT __stdcall list_reset'))
reset_end = source.index('\n                }', reset_start)
reset_code = source[reset_start:reset_end]
program = r'''
#include <cassert>
#include <cstdarg>
#include <vector>
using UINT = unsigned; using HRESULT = long;
constexpr HRESULT S_OK = 0, E_INVALIDARG = -1;
#define SUCCEEDED(hr) ((hr) >= 0)
#define FAILED(hr) ((hr) < 0)
struct ID3D12CommandList {};
constexpr int list_kind = 1;
struct State { int kind = list_kind; bool list_ready = false, list_close_failed = false;
  HRESULT list_close_hr = S_OK; bool list_close_skip_logged = false; void* real = nullptr; };
struct Wrapper { State state; State& own() { return state; } };
Wrapper* as_wrapper(void* p) { return static_cast<Wrapper*>(p); }
bool released_chunks_recycled(Wrapper*) { return false; }
int logs = 0; void log(const char*, ...) { ++logs; }
void close_recording(State& state, HRESULT hr) { CLOSE_CODE }
void reset_recording(State& state) { RESET_CODE }
std::vector<Wrapper*> execute(UINT count, void* const* lists) {
  std::vector<ID3D12CommandList*> ready; std::vector<Wrapper*> submitted;
  FILTER_CODE
  assert(ready.size() == submitted.size()); return submitted;
}
int main() {
  ID3D12CommandList a, b; Wrapper bad, good;
  bad.state.real = &a; good.state.real = &b;
  close_recording(bad.state, E_INVALIDARG); close_recording(good.state, S_OK);
  void* lists[] = {&bad, &good};
  auto submitted = execute(2, lists); assert(submitted.size() == 1 && submitted[0] == &good);
  assert(logs == 1); execute(2, lists); assert(logs == 1);
  bad.state.list_ready = true; // Guard still rejects an inconsistent recording.
  submitted = execute(2, lists); assert(submitted.size() == 1 && submitted[0] == &good);
  reset_recording(bad.state); assert(!bad.state.list_close_failed);
  close_recording(bad.state, S_OK); submitted = execute(2, lists); assert(submitted.size() == 2);
}
'''.replace('CLOSE_CODE', close_code).replace('RESET_CODE', reset_code).replace('FILTER_CODE', filter_code)
with tempfile.TemporaryDirectory() as tmp:
    cpp = Path(tmp) / 'check.cpp'
    exe = Path(tmp) / 'check'
    cpp.write_text(program)
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-o', str(exe), str(cpp)], check=True)
    subprocess.run([str(exe)], check=True)
    # Remove the explicit guard: the inconsistent-ready negative control must fail.
    cpp.write_text(program.replace('w->own().list_close_failed) {', 'false) {', 1))
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-o', str(exe), str(cpp)], check=True)
    result = subprocess.run([str(exe)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert result.returncode != 0, 'negative control unexpectedly passed'
print('PASS: close failure submission and reset')

# Capture the device reason before failed-close cleanup changes the recording.
close_body = source[source.index('HRESULT __stdcall list_close'):source.index('// A fence signalled', source.index('HRESULT __stdcall list_close'))]
assert close_body.index('list->Close()') < close_body.index('GetDeviceRemovedReason()') < close_body.index('discard_upload_chunks(')
assert 'device_removed=0x%08x' in close_body
