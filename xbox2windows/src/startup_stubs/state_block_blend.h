// Experimental (docs/startup-runtime.md): the blend state of a pipeline created through device
// slot 57, read from its state block A (#1216).
//
// State block A holds eight consecutive CB_BLENDn_CONTROL words, one per render target. They
// start at +0xD0 for vertex pipelines (tag 4 at +0x004) and +0x124 for mesh pipelines (tag 6).
// CB_TARGET_MASK has not been located, so every target keeps all four channels.
#pragma once

#include "cb_blend.h"
#include "pipeline_state_decode.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>

namespace x2w_startup {
constexpr std::size_t state_block_blend_offset = 0xD0;

// Dual-source blending reads the pixel shader's second output, which exists for render target 0
// only; a SRC1 factor on any other target, or blending another target alongside a dual-source
// target 0, is not a valid D3D12 blend state.
inline bool uses_dual_source(const D3D12_RENDER_TARGET_BLEND_DESC& t)
{
    for (const D3D12_BLEND f : {t.SrcBlend, t.DestBlend, t.SrcBlendAlpha, t.DestBlendAlpha})
        if (f == D3D12_BLEND_SRC1_COLOR || f == D3D12_BLEND_INV_SRC1_COLOR || f == D3D12_BLEND_SRC1_ALPHA || f == D3D12_BLEND_INV_SRC1_ALPHA)
            return true;
    return false;
}

// Fills out and optionally read_offset from state block A. On refusal both stay untouched, reason
// names the cause, and refused_targets has a bit per refused target. A short block, unknown layout,
// or unsupported word leaves the caller on its previous path.
inline bool state_block_blend(const unsigned char* block, std::size_t bytes, bool alpha_factor_supported, D3D12_BLEND_DESC* out,
                              const char** reason = nullptr, unsigned* refused_targets = nullptr, std::size_t* read_offset = nullptr)
{
    const char* ignored = nullptr;
    const char*& why = reason ? *reason : ignored;
    why = nullptr;
    if (refused_targets) *refused_targets = 0;
    const auto shift = x2w_pipeline_state::state_block_a_shift(block, bytes);
    const std::size_t offset = state_block_blend_offset + shift.value_or(0);
    if (!block || bytes < offset + 8 * sizeof(std::uint32_t)) {
        why = "state block A shorter than the blend words";
        return false;
    }
    if (!shift) {
        why = "unknown state block A layout";
        return false;
    }
    D3D12_BLEND_DESC blend{};
    blend.IndependentBlendEnable = TRUE;
    unsigned refused = 0;
    bool target0_dual_source = false;
    for (unsigned target = 0; target < 8; ++target) {
        std::uint32_t word;
        std::memcpy(&word, block + offset + sizeof(word) * target, sizeof(word));
        const x2w_cb_blend::Decoded decoded = x2w_cb_blend::decode(word, 0xF, alpha_factor_supported);
        if (decoded.ok && decoded.desc.BlendEnable) {
            const bool dual = uses_dual_source(decoded.desc);
            if (target == 0) {
                target0_dual_source = dual;
            } else if (dual || target0_dual_source) {
                if (!refused)
                    why = dual ? "dual-source factor on a target other than 0"
                               : "dual-source blend on target 0 with another blending target";
                refused |= 1u << target;
                continue;
            }
        }
        if (decoded.ok) {
            blend.RenderTarget[target] = decoded.desc;
            continue;
        }
        if (!refused) why = decoded.reason;
        refused |= 1u << target;
    }
    if (refused_targets) *refused_targets = refused;
    if (refused) return false;
    *out = blend;
    if (read_offset) *read_offset = offset;
    return true;
}
}  // namespace x2w_startup
