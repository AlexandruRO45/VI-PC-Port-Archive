# Delayed local EXEC restores in mesh SAVEEXEC arms

Part of #3703, census row E2. The work split identifies CMPX regions with distant
restores. This covers the local-restore case where a then arm copies EXEC, runs
one CMPX, and branches on EXECZ to a common scalar tail. The tail ends in
`s_mov_b64 exec, s[saved:saved+1]` inside the enclosing then arm.

The existing nested diamond merges the VGPRs at the EXECZ target and lowers the
common tail once at the join. Its admitted scalar ALU and wait instructions
execute independently of EXEC. Both the child's copy and the enclosing saved
mask must survive until their respective restores. Reads of values defined only
inside the skip stay subject to the incoming-path checks. The tail rejects
branches, vector work, memory operations and mask-dependent scalar operations.

The [source-built fixture](../../tests/native_mesh_saveexec_cmpx_tail_check.py)
checks the DXIL join and scalar result on wave32 and wave64, both with an
enclosing inverse arm and with an empty inner EXEC mask in the second guest
wave. Each WARP and hardware run compares four 32 × 32 images and verifies
that omitting the tail on the empty edge gives 512 mismatches per wave size.
The IR test also checks 11 refusal controls.

```powershell
ctest --preset dev --no-tests=error -j 1 -R '^native_mesh_saveexec_cmpx_tail_(ir|warp|hardware)$' -V
ctest --preset release --no-tests=error -j 1 -R '^native_mesh_saveexec_cmpx_tail_(ir|warp|hardware)$' -V
```

The private capture has not been rerun. Whether its distant restores use this
scalar-tail schedule, and how many advance past E2, remain open.
