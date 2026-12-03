// PS-less slot 86 source: the mesh stage reads one DWORD from its root SRV.
// A matching word writes depth 0.5; any other value (including an unbound or
// mistranslated SRV) leaves depth at the 1.0 clear.
ByteAddressBuffer source : register(t0);

struct Vertex {
    float4 position : SV_Position;
};

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void mesh(out vertices Vertex verts[3], out indices uint3 triangles[1]) {
    const uint word = source.Load(0);
    const float z = word == 0x12345678u ? 0.5 : 1.0;
    SetMeshOutputCounts(3, 1);
    verts[0].position = float4(-1, -1, z, 1);
    verts[1].position = float4(-1, 3, z, 1);
    verts[2].position = float4(3, -1, z, 1);
    triangles[0] = uint3(0, 1, 2);
}
