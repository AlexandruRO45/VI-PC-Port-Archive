#pragma once
// X2W_PIPELINE_COLOUR=1 (d3d12_draw.inl, draw_pipeline_colour) is a debug switch: a draw the runtime cannot
// translate still draws nothing, and one flat marker tile in a colour taken from its pipeline key is added to the
// pass. It is not a fallback: none of the refused draw's geometry is drawn. The key is a content hash
// (cached_translation), so the colour of a pipeline is the same in every run of the same title and runtime.
//
// Pure integer arithmetic with no Windows dependency: tests/pipeline_colour_check.py builds this header on the
// host and pins it against its own copy of the formula.
#include <cstdint>

namespace x2w_startup::pipeline_colour {

// splitmix64 finaliser: every key bit reaches every output bit, so keys that differ in one bit get unrelated colours.
constexpr std::uint64_t mix(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// 6 bits per channel widened to 8 by repeating the top bits: the pixel shader outputs exactly the logged 0xRRGGBB,
// as byte / 255.0. An 8-bit UNORM render target 0 stores those bytes. Any other format (sRGB, 10-bit, float)
// stores the format's conversion of that value, so a pixel read back from it can differ from the logged colour.
constexpr std::uint32_t widen6(std::uint32_t c6) { return (c6 << 2) | (c6 >> 4); }

// 0xRRGGBB. Hue from the hash (1536 steps), saturation 160..255 and value 192..255 so a tile shows on a dark frame.
constexpr std::uint32_t colour(std::uint64_t key)
{
    const std::uint64_t h = mix(key);
    const std::uint32_t hue = static_cast<std::uint32_t>(h % 1536);
    const std::uint32_t s = 160 + static_cast<std::uint32_t>((h >> 16) % 96);
    const std::uint32_t v = 192 + static_cast<std::uint32_t>((h >> 32) % 64);
    const std::uint32_t f = hue % 256;
    const std::uint32_t p = v * (255 - s) / 255;
    const std::uint32_t q = v * (255 - s * f / 255) / 255;
    const std::uint32_t t = v * (255 - s * (255 - f) / 255) / 255;
    std::uint32_t r = v, g = t, b = p;
    switch (hue / 256) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default: r = v; g = p; b = q; break;
    }
    return widen6(r >> 2) << 16 | widen6(g >> 2) << 8 | widen6(b >> 2);
}

// The debug tile keeps the title's root signature bound, so it has no root constants: colour and tile travel in
// SV_VertexID. The draw is DrawInstanced(6, 1, first_vertex(rgb, slot), 0); code = slot << 18 | r6 << 12 | g6 << 6 | b6.
constexpr std::uint32_t tile_slots = 1024;
constexpr std::uint32_t code(std::uint32_t rgb, std::uint32_t slot)
{
    return (slot % tile_slots) << 18 | ((rgb >> 18) & 63) << 12 | ((rgb >> 10) & 63) << 6 | ((rgb >> 2) & 63);
}
constexpr std::uint32_t first_vertex(std::uint32_t rgb, std::uint32_t slot) { return code(rgb, slot) * 6; }  // < 2^31

// C++ copies of the decode in vertex_shader below.
constexpr std::uint32_t decoded_rgb(std::uint32_t vertex_id)
{
    const std::uint32_t c = vertex_id / 6;
    return widen6(c >> 12 & 63) << 16 | widen6(c >> 6 & 63) << 8 | widen6(c & 63);
}
constexpr std::uint32_t decoded_slot(std::uint32_t vertex_id) { return vertex_id / 6 >> 18; }

// Tiles of 1/64 x 1/36 of the viewport (square on 16:9), 64 per row from the top-left corner, with a gap.
constexpr char shader_source[] =
    "struct V { float4 position : SV_Position; nointerpolation float4 colour : COLOR0; };\n"
    "V vertex(uint id : SV_VertexID) {\n"
    "    const uint code = id / 6, corner = id % 6, slot = code >> 18;\n"
    "    const uint3 c6 = uint3(code >> 12, code >> 6, code) & 63;\n"
    "    const float2 uv = float2(corner == 1 || corner == 2 || corner == 4 ? 0.9 : 0.1,\n"
    "                             corner == 2 || corner == 4 || corner == 5 ? 0.9 : 0.1);\n"
    "    const float2 cell = float2(slot % 64, slot / 64) + uv;\n"
    "    V o;\n"
    "    o.position = float4(cell.x / 32.0 - 1.0, 1.0 - cell.y / 18.0, 0.0, 1.0);\n"
    "    o.colour = float4(float3((c6 << 2) | (c6 >> 4)) / 255.0, 1.0);\n"
    "    return o;\n"
    "}\n"
    "float4 pixel(V v) : SV_Target0 { return v.colour; }\n";

}  // namespace x2w_startup::pipeline_colour
