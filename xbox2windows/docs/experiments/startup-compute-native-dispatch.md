# In-process compute translation in the stand-in (#2934)

[The fixture](../../tests/startup_compute_dispatch_native_check.py) dispatches a source-built gfx1013 compute
program through the stand-in's device slot 67 and Dispatch path with `X2W_NATIVE_SHADERS` set, an empty shader
cache and no offline translator, and compares all 320 output words with a CPU reference.

## Route

1. Slot 67 creation publishes the request as before.
2. On the first Dispatch of the pipeline, `translate_compute_natively`
   (`src/startup_stubs/d3d12_compute_dispatch.inl`) reads the request back with `x2w::read_compute_request`,
   which checks the six parts against the key in the file name. It then runs the C++ frontend
   (`x2w::translate_compute`, entry 0) and compiles the module with `ShaderDxilCompiler::runtime_worker`.
3. The entry values and views fill the same `ComputeTranslation` a published `<key>.txt` fills. The existing
   dispatch path then resolves the table descriptors, sets the resource states and records the Dispatch.

Accepted bindings include root constants, scalar and per-lane raw table buffer inputs, raw buffer outputs,
supported half-buffer outputs, 2D texture inputs, four-channel float and packed half4 texture outputs
(1D, 2D, 2D-array and 3D), and exact-width float texture outputs (2D, 2D-array and 3D).
The native route samples 2D textures through constant samplers, including comparison samplers
([note](startup-compute-native-samplers.md)). The stand-in refuses samplers read from memory, indexed views,
other unsupported view shapes, more than 32 entry values or inputs or 8 outputs, and adapters that lack wave32
or report a shader model below 6.6. It logs the first 16 refusals of a process
with their reason. A refused key is left to a published translation. The in-process translation is tried
once per key and before a published `<key>.txt`.

`NativeRecording` and `NativeDispatchStates` are not used. The dispatch path already allocates the descriptors
and tracks the states of these buffers.

## Program and controls

The program is case A of [`startup_gfx2hlsl_compute_check.py`](../../tests/startup_gfx2hlsl_compute_check.py):
two root constants, group size 2x3x4, 3x2x2 groups, one input word read and one word stored per thread. Its
`s_load_dwordx8` is replaced by two `s_load_dwordx4`, at table bytes 0 and 32. The C++ frontend reads a table as
32-byte records. It refuses case A as written (`unaligned descriptor table entry`), because that program takes
its second descriptor from table byte 16. The fixture checks the two replaced instructions with the Python
decoder, and the consumer's `dispatch-records32` mode writes the table with the output's descriptor at byte 32.

1. Native: all 320 words match the case's CPU expectation (288 written, 32 left at the sentinel). The log names
   the native translation. Afterwards the cache holds the request files and the compiler's own cache, and no
   `<key>.txt`, `<key>.cs.cso` or `<key>.fail`.
2. The same program over the plain table layout has no descriptor at byte 32. Its Dispatch is refused when it is
   bound and every word keeps the sentinel, so the record at byte 32 is what the first run bound.
3. Unsupported workload: case A as written. The stand-in logs the frontend's reason, the Dispatch is refused with
   `no translation` and every word keeps the sentinel.
4. Fallback: `gfx2hlsl.py --pending` then publishes both requests. With native translation still on, the next
   run dispatches case A through the published translation and all 320 words match.
5. Order: the first program runs again with its published translation in the cache. The log still names the
   native translation, and all 320 words match.

Without wave32 or shader model 6.6, step 1 instead checks the named capability refusal with every word
untouched. Step 2 is left out, steps 3 and 4 run, step 5 runs the first program through its published
translation, and the check exits 77.

## Command and result

```powershell
cmake --build --preset dev --target d3d12_xs_shim startup_stream_consumer compile_dxil native_wave_request_gpu offscreen_check
ctest --preset dev --no-tests=error -V -R '^startup_compute_dispatch_(native_)?(warp|hardware)$'
ctest --preset dev --no-tests=error -V -R '^native_wave_request_hardware$'
```

Commit `a58e08f9` on `cpp-migration` at `e3670100`, Windows 11 build 26300.9974, Debug build, D3D12 debug layer
enabled.

| Test | Adapter, driver | Result |
|---|---|---|
| `startup_compute_dispatch_native_hardware` | NVIDIA GeForce RTX 4090, 32.0.16.1088 | PASS. All 320 words match after the in-process translation from an empty cache and again with a published translation in the cache. The plain table layout and case A are refused with every word untouched. No debug-layer error message. |
| `startup_compute_dispatch_hardware` | NVIDIA GeForce RTX 4090, 32.0.16.1088 | PASS (the published-translation route, unchanged). |
| `native_wave_request_hardware` | the same machine (the test prints no adapter line) | PASS. |
| `startup_compute_dispatch_warp` | Microsoft Basic Render Driver, 10.0.26100.9818 | PASS. |

Capability skip, not a pass: `startup_compute_dispatch_native_warp` exits 77 on the Microsoft Basic Render
Driver 10.0.26100.9818, which reports no 32-lane waves. Before it exits, the check confirms that the native
translation is refused by that name with every word untouched, that case A is refused and then runs through a
published translation, and that the first program matches all 320 words through its published translation.

The other WARP dispatch tests were run as a regression check and pass (9 tests):

```powershell
ctest --preset dev --no-tests=error -V -R '^(startup_compute_dispatch(_.*)?|startup_slot67_indirect_dispatch|startup_compute_translate_e2e)_warp$'
```

## Limits

- Compute only. Graphics pipelines are not translated in-process.
- The published-manifest route (`<key>.txt` from `compile_dxil --requests`) also binds a
  title's 1D, 2D, 2D-array and 3D texture SRV (`srv N tex1d|tex2d|tex2da|tex3d table R B`). For 1D, 2D-array
  and 3D the title's view must be described, have the manifest's dimension and fit its texture, otherwise the
  Dispatch is refused (on a dimension mismatch the draw path binds a null view instead). "Fits" is
  `address_view_fits`: the view format is the storage format or a member of its typeless family, the mip and
  slice range lie inside the texture, and ResourceMinLODClamp is 0.
- A cube sample or gather (`image_sample*` or `image_gather4*` with the cube dimension) is published as
  `srv N texcubearr table R B`, because the translator declares a TextureCubeArray (DXIL resource kind 9; the layer is `face >> 3`). The title's view must be a
  described TEXTURECUBE of a six-slice 2D texture: a view of another dimension (a TEXTURECUBEARRAY or TEXTURE2DARRAY
  view included) is refused as "an input texture view is not cube", a missing description as "an input cube texture
  has no recorded view description", and a view that does not fit as for the other dimensions. The Dispatch then
  creates the view as a TEXTURECUBEARRAY of one cube (First2DArrayFace 0, NumCubes 1, the title's mips and format).
  A face id of 8 or more addresses layer `face >> 3` of that one-cube view, which is not tested here; cube arrays
  in the program, cube comparison samples and descriptor arrays stay refused by name at publication. `image_load`
  on a cube does not reach publication: the translator refuses it first (`unsupported cube or multisample
  operation`), and a dimension-3 `texture_srv` comes only from the size query. `gfx2hlsl.py` still refuses a cube
  in a compute program.
  This binding is read only on the published route. With the launchers' default `X2W_NATIVE_SHADERS_ONLY=1`
  (no `-Translate`), `load_compute_translation` returns before it reads `<key>.txt`, and the in-process route
  refuses `cube_sample_srv` ("view kind ... is not bound for a natively translated program"). The cube binding
  therefore applies only with `-Translate` or `X2W_NATIVE_SHADERS_ONLY=0`.
  The fixture is `startup_compute_dispatch_cube_check.py`: 24 texels (6 faces of 2x2) sampled at face coordinates
  (+-0.5, +-0.5) against a D3D face mapping written in the test. On hardware the translator's DXIL runs; WARP cannot
  create its `[WaveSize(32)]` shader, so on WARP the test substitutes an HLSL equivalent for the compiled shader and
  covers the manifest and the reader only. Gather on a cube is published the same way but not run by the fixture.
  The TEXTURECUBEARRAY rewrite follows the declared resource kind; with it removed, WARP and hardware gave the same
  words and no debug-layer message, so no run here tells the two apart.
- One descriptor shape was dispatched: stride 4 and 320 records, for the input and for the output.
- An indirect Dispatch of a natively translated program was not run.
- A captured request starts with a 36-byte prefix of `v_nop` words before `s_inst_prefetch`. The route passes
  entry 0. With `compile_dxil`, a synthetic prefix translates to the same bindings from entry 0 and from entry
  36. The fixture does not dispatch a prefixed program.
- Only the two adapters above were run, in a Debug build. `run.ps1` takes its stand-ins from the release build
  directory by default, and no start-up run used the switch. The launcher switch was checked with stubs.
- An adapter whose lane range excludes 32 refuses every program.
- The result is not published, so each process translates a key again. The compiler's DXIL cache under
  `<shader cache>\native` is reused.
- The GPU-check package ships `offscreen_check.exe`, which compiles the stand-in source without
  `X2W_NATIVE_SHADERS`. That variant builds and `offscreen_warp` passes. The package script (`tools/package-gpu-check.ps1`) was run at
  `89a75318` (the same code): the extracted package passes its WARP run on the Microsoft Basic Render Driver
  10.0.26100.9818 with 11 tests passing and 68 of 68 recorded shader cases. `bvh_wave64_warp` reports a capability
  skip there (no 64-lane waves).
