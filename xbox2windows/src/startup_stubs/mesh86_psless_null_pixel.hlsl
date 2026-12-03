// WARP removes the device when a PS-less mesh pipeline dispatches into depth.
// This empty stage preserves the absence of color writes while keeping the
// rasterizer active for the mesh position depth.
void main()
{
}
