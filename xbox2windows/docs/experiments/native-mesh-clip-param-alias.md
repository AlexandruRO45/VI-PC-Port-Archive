# Reflected mesh clip-distance PARAM aliases

A native mesh shader can export a clip-distance row through POS1 and repeat
that row as a PARAM export. The translator keeps the POS1 stores when
`PA_CL_VS_OUT_CNTL` and the reflection identify one clip row in matching
columns, the PARAM record uniquely identifies the same row, and the two
exports agree on mask and enabled VGPRs. Other PARAM exports may appear
between the two in the same EXEC scope.

```powershell
cmake --build out/build/dev --target compile_dxil -- -j 6
ctest --preset dev --no-tests=error -R '^native_mesh_clip_param_alias_dxil$'
```

The source-built fixture checks full and partial masks, reordered exports
and a staged SAVEEXEC region. It checks that the DXIL contains one set of
clip-distance stores. Controls change an enabled source, rewrite a source
between exports, change the mask or columns, duplicate the output record
and substitute cull distance or an unsupported usage.
