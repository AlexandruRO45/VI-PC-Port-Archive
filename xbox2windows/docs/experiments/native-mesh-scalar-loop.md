# Uniform scalar loops in the mesh frontend

The C++ mesh frontend (`lower_mesh`) emits DXIL in one forward pass, so it accepted only forward branches. It now also
accepts one narrow loop shape, a *uniform scalar loop*. The loop has one header and one back edge
(`s_cbranch_scc0`, `s_cbranch_scc1` or `s_branch`). The body contains only:

- the 32-bit scalar ALU already allowed between a diamond join and its EXEC restore;
- scalar compares;
- scalar loads (`s_load_dword*`, `s_buffer_load_dword*`);
- `s_waitcnt`, `s_nop` and `s_clause`;
- forward exits (`s_cbranch_scc0/scc1`) past the back edge, inside the enclosing EXECZ region.

The pass stays forward-only. A value the body writes is *carried* into the next iteration in two cases: one pass
reads it before that write, or an exit branch comes before that write, so the exit sees the previous iteration's
value. SCC counts as a value here, like an SGPR: the body defines it with a compare or with any of the scalar ALU
above except the moves, `s_cselect_b32`, the multiplies, `s_brev_b32`, `s_bfm_b32` and the packs. A carried value
lives in a local slot. The slot is stored before the header and at the back edge, and loaded in the header. In the
header a carried register becomes a plain number. A register the body writes only before every exit is unbound
there. A register the body never writes keeps its entry value. The exits use the existing forward-join merge. The
trip count comes from guest data, as on the GPU.

The scan for back edges stops at the first word without a known opcode, so such a word cannot refuse a stage whose
forward pass never reaches it (`trailing-data` and `scalar-loop-trailing-data`).

A value that only an exit sees can lack a value before the loop. It then stays unbound at that exit, and a read after
the loop refuses with `unbound numeric SGPR sN`.

The following keep a refusal:

| Case | Refusal |
|---|---|
| Two back edges to one header | `mesh loop needs exactly one back edge` |
| A vector, LDS, EXEC or export instruction in the body | `mesh loop body holds an unsupported instruction: <name>` |
| A back edge on VCC or EXEC | `mesh loop back edge needs SCC or an unconditional branch` |
| A branch into the body other than at the header | `mesh loop is entered other than at its header` |
| A loop after GS_ALLOC_REQ, under a per-lane else, or outside full EXEC and any EXECZ region | `mesh loop outside a uniform scalar region` |
| A register read in the body before the body writes it, without a numeric entry value | `mesh loop carries a register without a numeric entry value: sN` |
| SCC read in the body before the body defines it, without a known entry value | `mesh loop reads SCC before the body defines it, without a known entry value` |

## Checks

`tests/native_direct_mesh_check.py`, `scalar-loop`: a source-built loop counts s20 from 0 while it is below the root
constant s21, and leaves early when s20 is 5. The two exits set s20 to 7 or 9 and join before the export reads s20.
The IR check covers:

- only s20 gets a slot: the bound s21 is read in place, and the body defines SCC before reading it;
- s20 is stored twice, before the header and at the back edge;
- the back edge branches on SCC == 0;
- the body compares with 5 and with s21.

`scalar-loop-branch-back` uses an unconditional `s_branch` back edge. Its only exit is the early one, and it emits
no exit block after the back edge. The refusals above each have a case: `scalar-loop-vector`, `-vcc-back`,
`-two-back` and `-enter-body`.

SCC entering the loop:

- `scalar-loop-scc-unknown` exits on SCC at the top of the body, and nothing before the loop set SCC: it is refused.
- `scalar-loop-scc-after-move` puts `s_mov_b32` before that exit; a move leaves SCC alone, so the refusal stays.
- `scalar-loop-scc-known` sets SCC from the root constant before the loop. SCC gets a slot, and the slot's two stores
  are IR values, never a literal 0.

A value seen only at an early exit: s22 = 7 before the loop, the header exits when s20 reaches the bound, the body
then sets s22 = 9, and only the export after the exit reads s22. The guest exports 7 after zero trips and 9 after
one. `scalar-loop-exit-read-{80,81,15}` (bound 0, bound 1 and the root constant s21) follow the exported x back to
the header's load of the s22 slot. They also check that the slot's only stores are 7 before the loop and 9 at the
back edge. `scalar-loop-exit-unset` leaves s22 unset before the loop: it translates while nothing reads s22, and
`-unset-read` refuses the read at the exit.

Controls (one changed line each, `native_direct_mesh` fails):

- Without the frontend change, `scalar-loop` fails with `unsupported mesh scalar branch destination`.
- With the back-edge stores removed, the store count assertion fails.
- Leaving an unknown SCC uncarried instead of refusing: `scalar-loop-scc-unknown` no longer gets its refusal.
- Carrying only values read before their write (the exit rule off): `scalar-loop-exit-read-80` fails with
  `unbound numeric SGPR s22`.
- Carrying an exit-only value even without an entry value: `scalar-loop-exit-unset` is refused.
- Counting `s_mov_b32` as an SCC write: `scalar-loop-scc-after-move` loses its refusal.

## Local requests

In 18 captured slot 86 mesh requests, the same loop searches records of 0x130 bytes for a flag bit, bounded by dword
0 of root SRV 3 (#3703). With #3702 and #3704 applied, all 18 now pass the loop without any stand-in. Their next
refusal is `mesh image load lacks a remapped Texture1D heap contract` (item 4 of #3703). These are counts only, from
`compile_dxil <dxc> <out> gfx1013-container-ms-texture-heap <request>.m86 <out>.cso`.
