// Experimental (docs/startup-runtime.md, #870): the names the x2w-noop log gives to command list slots
// (src/startup_stubs/command_list_slot_names.h). Plain standard C++; the table is checked against names
// written out here, slot by slot, for the slots the implementation already handles and for the runs
// between them, and the slots that must stay unnamed are listed. Synthetic: no title data.
#include "startup_stubs/command_list_slot_names.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {
int failures;

void expect(bool ok, const std::string& what)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

bool is(int slot, const char* want)
{
    const char* got = x2w_list_slots::name(slot);
    return got && std::strcmp(got, want) == 0;
}
}  // namespace

int main()
{
    // The constants the mapping is built from, and the desktop
    // table entries the shifted and marker ranges index into.
    expect(x2w_list_slots::desktop_method_count == 51, "desktop_method_count is 51");
    expect(x2w_list_slots::first_desktop_method == 9, "first_desktop_method is 9");
    expect(x2w_list_slots::console_shift == 4, "console_shift is 4");
    expect(x2w_list_slots::resource_barrier_slot == 26, "resource_barrier_slot is 26");
    expect(x2w_list_slots::first_shifted_slot == 32, "first_shifted_slot is 32");
    expect(x2w_list_slots::last_shifted_slot == 55, "last_shifted_slot is 55");
    expect(x2w_list_slots::first_desktop_marker_slot == 56, "first_desktop_marker_slot is 56");
    expect(x2w_list_slots::last_desktop_marker_slot == 58, "last_desktop_marker_slot is 58");
    expect(x2w_list_slots::execute_indirect_slot == 61, "execute_indirect_slot is 61");
    expect(x2w_list_slots::reset_slot == 139, "reset_slot is 139");
    expect(std::strcmp(x2w_list_slots::desktop_names[0], "Close") == 0, "desktop_names[0] is Close");
    expect(std::strcmp(x2w_list_slots::desktop_names[17], "ResourceBarrier") == 0,
           "desktop_names[17] is ResourceBarrier");
    expect(std::strcmp(x2w_list_slots::desktop_names[19], "SetDescriptorHeaps") == 0,
           "desktop_names[19] is SetDescriptorHeaps");
    expect(std::strcmp(x2w_list_slots::desktop_names[42], "DiscardResource") == 0,
           "desktop_names[42] is DiscardResource");
    expect(std::strcmp(x2w_list_slots::desktop_names[43], "BeginQuery") == 0, "desktop_names[43] is BeginQuery");
    expect(std::strcmp(x2w_list_slots::desktop_names[47], "SetMarker") == 0, "desktop_names[47] is SetMarker");
    expect(std::strcmp(x2w_list_slots::desktop_names[50], "ExecuteIndirect") == 0,
           "desktop_names[50] is ExecuteIndirect");

    // Slots the implementation in d3d12_xs_device.cpp already handles, with the desktop method each one is.
    const std::vector<std::pair<int, const char*>> handled = {
        {7, "GetDevice"},
        {9, "Close"},
        {12, "DrawInstanced"},
        {13, "DrawIndexedInstanced"},
        {20, "IASetPrimitiveTopology"},
        {21, "RSSetViewports"},
        {22, "RSSetScissorRects"},
        {23, "OMSetBlendFactor"},
        {25, "SetPipelineState"},
        {26, "ResourceBarrier"},
        {32, "SetDescriptorHeaps"},
        {34, "SetGraphicsRootSignature"},
        {36, "SetGraphicsRootDescriptorTable"},
        {40, "SetGraphicsRoot32BitConstants"},
        {42, "SetGraphicsRootConstantBufferView"},
        {44, "SetGraphicsRootShaderResourceView"},
        {47, "IASetIndexBuffer"},
        {48, "IASetVertexBuffers"},
        {50, "OMSetRenderTargets"},
        {52, "ClearRenderTargetView"},
        {61, "ExecuteIndirect"},
        {139, "Reset (console)"},
    };
    for (const auto& entry : handled) expect(is(entry.first, entry.second), "slot " + std::to_string(entry.first) + " is " + entry.second);

    // The runs between the handled slots take the desktop order.
    const std::vector<std::pair<int, const char*>> between = {
        {0, "QueryInterface"}, {1, "AddRef"}, {2, "Release"}, {3, "GetPrivateData"}, {4, "SetPrivateData"},
        {5, "SetPrivateDataInterface"}, {6, "SetName"}, {8, "GetType"},
        {10, "Reset"}, {11, "ClearState"},
        {14, "Dispatch"}, {15, "CopyBufferRegion"}, {16, "CopyTextureRegion"}, {17, "CopyResource"}, {18, "CopyTiles"},
        {19, "ResolveSubresource"}, {24, "OMSetStencilRef"},
        {27, "ExecuteBundle"},
        {28, "BeginQuery"}, {29, "EndQuery"}, {30, "ResolveQueryData"}, {31, "SetPredication"},
        {56, "SetMarker"}, {57, "BeginEvent"}, {58, "EndEvent"},
    };
    for (const auto& entry : between) expect(is(entry.first, entry.second), "slot " + std::to_string(entry.first) + " is " + entry.second);

    // From SetDescriptorHeaps through DiscardResource the console slot is the desktop slot plus four.
    const std::vector<const char*> shifted = {
        "SetDescriptorHeaps", "SetComputeRootSignature", "SetGraphicsRootSignature", "SetComputeRootDescriptorTable",
        "SetGraphicsRootDescriptorTable", "SetComputeRoot32BitConstant", "SetGraphicsRoot32BitConstant",
        "SetComputeRoot32BitConstants", "SetGraphicsRoot32BitConstants", "SetComputeRootConstantBufferView",
        "SetGraphicsRootConstantBufferView", "SetComputeRootShaderResourceView", "SetGraphicsRootShaderResourceView",
        "SetComputeRootUnorderedAccessView", "SetGraphicsRootUnorderedAccessView", "IASetIndexBuffer", "IASetVertexBuffers",
        "SOSetTargets", "OMSetRenderTargets", "ClearDepthStencilView", "ClearRenderTargetView",
        "ClearUnorderedAccessViewUint", "ClearUnorderedAccessViewFloat", "DiscardResource"};
    expect(shifted.size() == 24, "the shifted run has 24 methods");
    for (std::size_t i = 0; i < shifted.size(); ++i)
        expect(is(32 + static_cast<int>(i), shifted[i]), "slot " + std::to_string(32 + i) + " is " + shifted[i]);
    // The run ends at 55 with DiscardResource; 56 to 58 keep the desktop marker names.
    expect(is(55, "DiscardResource"), "slot 55 is the desktop slot 51 plus four");
    expect(is(56, "SetMarker"), "slot 56 is SetMarker");
    expect(is(57, "BeginEvent"), "slot 57 is BeginEvent");
    expect(is(58, "EndEvent"), "slot 58 is EndEvent");

    // Slots that are not known stay unnamed: a name there would be a guess.
    // 59 and 60 are console-only markers; 62 and up are console-only methods not named in this table.
    // 148 is the console allocation method and stays unnamed. -1 and 4096: outside the table.
    std::vector<int> unknown = {59, 60, 62, 63, 64, 66, 68, 70, 71, 72, 74, 75, 100, 126,
                                131, 132, 138, 140, 142, 146, 147, 148, 149, 255, 256, 999, 4096, -1, -100};
    for (const int slot : unknown) expect(x2w_list_slots::name(slot) == nullptr, "slot " + std::to_string(slot) + " has no name");

    // The integer limits stay unnamed, and every slot in the
    // unnamed console range 62 to 138 stays unnamed, not just
    // the boundaries: a name there would be a guess.
    expect(x2w_list_slots::name(-2) == nullptr, "slot -2 has no name");
    expect(x2w_list_slots::name((std::numeric_limits<int>::min)()) == nullptr, "slot INT_MIN has no name");
    expect(x2w_list_slots::name((std::numeric_limits<int>::max)()) == nullptr, "slot INT_MAX has no name");
    for (int slot = 62; slot <= 138; ++slot)
        expect(x2w_list_slots::name(slot) == nullptr, "slot " + std::to_string(slot) + " has no name");
    expect(x2w_list_slots::name(140) == nullptr, "slot 140 has no name");
    expect(x2w_list_slots::name(141) == nullptr, "slot 141 has no name");
    expect(x2w_list_slots::name(1000) == nullptr, "slot 1000 has no name");

    // Names are unique within the table and never empty, so a log line says which method it was.
    std::vector<std::string> seen;
    for (int slot = 0; slot < 200; ++slot) {
        const char* got = x2w_list_slots::name(slot);
        if (!got) continue;
        expect(*got != '\0', "slot " + std::to_string(slot) + " has a non-empty name");
        for (const std::string& earlier : seen) expect(earlier != got, std::string("the name ") + got + " is used once");
        seen.push_back(got);
    }
    expect(seen.size() == 61, "the named slots are 0 to 58, 61 and 139");

    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("command list slot name checks passed\n");
    return 0;
}
