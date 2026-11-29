# Debug colour tile for draws that draw nothing

`X2W_PIPELINE_COLOUR=1` is a debug switch for finding refused graphics pipelines. It is not
a fallback and not a rendering feature: a draw the runtime refuses still draws nothing, and
the switch does not make a title render, start or run. Use it only while debugging, and
leave it unset for any other run (see [Not measured](#not-measured) for what the tiles can
tint).

In render mode (`X2W_D3D12_RENDER=1`), a graphics draw that the runtime records nothing for
gets one small flat marker tile, in a colour taken from its pipeline key, and that key is
logged once with the reason it was refused. A frame then shows how many distinct refused
pipelines it has, and the log says which ones. It does not show where their geometry would
have been: the tile has its own vertex and pixel shaders, not the refused draw's.

The switch is off by default. Unset, each hooked draw reads one cached flag, and nothing is
drawn or logged.

## What is hooked

| Call | Tile drawn when |
|---|---|
| list slot 12, `DrawInstanced` (`draw_startup_direct`) | `draw_translated` returns false and the [missing-shader fallback](missing-shader-fallback.md) was not used |
| list slot 13, `DrawIndexedInstanced` (`list_draw_indexed`) | `draw_translated` returns false |
| `ExecuteIndirect` draws (`draw_translated_indirect`) | the indirect draw is refused; one tile per refused call |

Mesh draws (list slot 86) are not hooked.

## Colour, tile and log

- The key is the translation key from `cached_translation`, the one in the `req_<key>.*`
  request names and `translate.txt`. It is a content hash, so the same pipeline gets the same
  colour in every run of the same input and runtime revision. A draw refused before a
  translation was found has key 0, and its reason text is hashed instead.
- `src/startup_stubs/pipeline_colour.h` maps the key through a splitmix64 finaliser to a hue
  (1536 steps), a saturation of 160 to 255 and a value of 192 to 255, with 6 bits per channel.
  That gives about 91,000 bright colours, so some keys share a colour; the log line tells them
  apart. The logged `#rrggbb` is what the pixel shader outputs. An 8-bit UNORM render target
  stores exactly that value. An sRGB, 10-bit or float target stores its own conversion of it,
  so a pixel read back from such a target can differ from the logged colour.
- Tiles are 1/64 by 1/36 of the bound viewport, 64 to a row from the top-left corner, in the
  order their keys were first seen (1024 slots, then they wrap). Colour and slot travel in
  `SV_VertexID` of a `DrawInstanced(6, 1, first_vertex, 0)`, since the tile keeps the bound
  root signature and has no root constants.
- The tile writes render target 0 only. Other targets are write-masked, and so is an integer
  render target 0. Depth and stencil are off. The draw reads no guest data: no descriptor
  heap, vertex buffer or index buffer.
- After the tile, the title's topology is set again, and so is its pipeline state when that is
  a desktop pipeline (as list slots 20 and 25 forward them). The root signature stays at the
  pass's (or an empty one when none is bound), as with the missing-shader fallback.
- Log lines, the first 4096 keys:

  ```text
  x2w-draw colour #rrggbb for <key16> <reason> (tile N, targets T, format0 F[, not drawable])
  x2w-draw colour fallback: N tiles drawn, M keys        (at powers of two)
  ```

  `not drawable` means only the log line was written: the list is not a direct list, no
  targets are bound, a target is multisampled, or the pass has no viewport or scissor.
  The reasons are those named in `draw_translated`, for example `no translation (manifest
  absent)`, `translation unusable (manifest refused)`, `native graphics refused: <message>`,
  `fixed vertex stream refused` and `resource binding refused after the pipeline was created`.
  For an `ExecuteIndirect` draw, the indirect path's own refusal text is logged when it has
  one, for example `translated draw requires a matching sampled texture distinct from the
  target`. This is the same text as the `x2w-render translated ExecuteIndirect Draw refused`
  line.

## Check

`tests/pipeline_colour_check.py` builds `tests/pipeline_colour_probe.cpp` against the header
with the host C++ compiler and compares it with its own copy of the formula over 6200
synthetic FNV-1a keys. It needs no Windows, D3D12 or game files, and it runs in the
`python-linux` CI job (`tests/checks/python-linux/pipeline_colour.txt`).

```bash
python3 -B tests/pipeline_colour_check.py
```

Measured on Debian with g++ 14.2.0:

```text
1 match: header == reference, tiles decode (6200 keys)     ok
2 stable: two probe processes and repeated keys            ok
3 distinct: 3 x 64 structured keys, 6000 hash-like keys share 5.70% ok
4 bright: a channel >= 192 for every key                   ok
control: constant colour fails 3                           rejected
control: high 32 key bits ignored fails 3                  rejected
control: colour salted per process fails 2                 rejected
control: header with one mixing constant changed fails 1   rejected
pipeline colour: 0 failure(s)
```

Each negative control is a broken colour function that the named check must reject. Without
a host C++ compiler the check exits 77, a capability skip.

## Not measured

- No WARP or hardware fixture records a tile, so the D3D12 path (pipeline creation, the
  restored state, the tile's position) is not covered by a test. The tile shaders compile with
  DXC 1.9 at `vs_6_0` and `ps_6_0`; the runtime compiles them with `D3DCompile` at `vs_5_0` and
  `ps_5_0`, which was not run on Windows for this note.
- A tile lands in whatever render target 0 is bound (a shadow map, a G-buffer target, a lookup
  table or an offscreen target) and can tint later passes that read it. That is why the switch
  is for debugging only: a frame taken with it set is not a rendering result.
