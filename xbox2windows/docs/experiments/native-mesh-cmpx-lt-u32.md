# Unsigned less-than CMPX inside mesh SAVEEXEC

A VOP3 `v_cmpx_lt_u32` can narrow a verified SAVEEXEC then arm. The mesh
frontend recognizes the child region from an EXEC copy, a compare, an
EXECZ skip and the matching restore. Both VOPC and VOP3 use the shared
unsigned comparison. The child write uses the intersection of the
enclosing arm's lane mask and the comparison result. The restore and joins
preserve the incoming values for lanes outside the child.

The source-built fixture checks the DXIL predicate, guarded write and
both joins. It also covers the straight-line forms, including a comparison
against UINT32_MAX. SDWA, DPP, integer operand modifiers, nonzero unused
SRC2 and a mismatched restore continue to refuse.

```powershell
ctest --preset pr --no-tests=error -R '^native_mesh_cmpx_lt_u32_ir$'
```

The [mesh census](https://github.com/R0Y00/Xbox2Windows/issues/3703#issuecomment-7368154618)
counts 178 first refusals naming this instruction. The fixture isolates
the VOP3 refusal in the verified child region. Census coverage needs a
separate rerun.
