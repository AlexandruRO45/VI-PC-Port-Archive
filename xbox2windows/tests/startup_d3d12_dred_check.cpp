// Checks src/startup_stubs/d3d12_dred_report.h without a device: the X2W_D3D12_DRED=1 breadcrumb and page fault
// lines from DRED structures filled here (unfinished nodes first, the newest nodes and a summary per queue, the
// ops of a partly completed node, op names 45 and 46, breadcrumb context strings), the node, op and line caps with
// their skipped counts, the "none" lines, the SetMarker text, the marker journal lines (the marker before the first
// op not completed, a short and an absent journal, the cap), X2W_STOP_AFTER_DEVICE_REMOVED parsing, and the switch
// itself (--phase switch-on with X2W_D3D12_DRED=1 writes x2w-d3d12-dred lines, --phase switch-off with
// X2W_D3D12_DRED=0 writes none). Expected lines are written out below, not computed with the header.
#include "startup_stubs/d3d12_dred_report.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <string>
#include <vector>

namespace {

int failures, cases;

void expect(bool condition, const char* label)
{
    ++cases;
    if (condition) return;
    ++failures;
    std::printf("FAIL %s\n", label);
}

void expect_line(const std::vector<std::string>& lines, std::size_t index, const std::string& expected, const char* label)
{
    ++cases;
    if (index < lines.size() && lines[index] == expected) return;
    ++failures;
    std::printf("FAIL %s: line %zu expected '%s', got '%s'\n", label, index, expected.c_str(),
                index < lines.size() ? lines[index].c_str() : "<missing>");
}

std::string pointer_text(std::uintptr_t value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%p", reinterpret_cast<const void*>(value));
    return text;
}

// 45 and 46 by value: an older SDK lacks the BARRIER and BEGIN_COMMAND_LIST constants.
const auto op_barrier = static_cast<D3D12_AUTO_BREADCRUMB_OP>(45);
const auto op_begin_list = static_cast<D3D12_AUTO_BREADCRUMB_OP>(46);

// Two breadcrumb nodes on two queues (a partly completed one, then a completed one) and a page fault with two
// existing allocations and one freed allocation.
struct Sample {
    D3D12_AUTO_BREADCRUMB_OP ops0[12];
    D3D12_AUTO_BREADCRUMB_OP ops1[3] = {op_begin_list, op_barrier, D3D12_AUTO_BREADCRUMB_OP_PRESENT};
    UINT completed0 = 6, completed1 = 3;
    D3D12_DRED_BREADCRUMB_CONTEXT contexts[2] = {{5, L"cs 0123456789abcdef"}, {7, L"pass \x00e9"}};
    D3D12_AUTO_BREADCRUMB_NODE1 node0{}, node1{};
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 breadcrumbs{};
    D3D12_DRED_ALLOCATION_NODE1 existing0{}, existing1{}, freed0{};
    D3D12_DRED_PAGE_FAULT_OUTPUT1 fault{};

    Sample()
    {
        for (auto& op : ops0) op = D3D12_AUTO_BREADCRUMB_OP_DISPATCH;
        ops0[5] = D3D12_AUTO_BREADCRUMB_OP_SETMARKER;
        ops0[6] = D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED;
        ops0[9] = static_cast<D3D12_AUTO_BREADCRUMB_OP>(200);
        node0.pCommandListDebugNameA = "list-a";
        node0.pCommandQueueDebugNameW = L"queue-w";
        node0.BreadcrumbCount = 12;
        node0.pLastBreadcrumbValue = &completed0;
        node0.pCommandHistory = ops0;
        node0.pNext = &node1;
        node0.BreadcrumbContextsCount = 2;
        node0.pBreadcrumbContexts = contexts;
        node1.pCommandList = reinterpret_cast<ID3D12GraphicsCommandList*>(std::uintptr_t{0x1000});
        node1.pCommandQueue = reinterpret_cast<ID3D12CommandQueue*>(std::uintptr_t{0x2000});
        node1.BreadcrumbCount = 3;
        node1.pLastBreadcrumbValue = &completed1;
        node1.pCommandHistory = ops1;
        breadcrumbs.pHeadAutoBreadcrumbNode = &node0;
        existing0.ObjectNameA = "tex-a";
        existing0.AllocationType = D3D12_DRED_ALLOCATION_TYPE_RESOURCE;
        existing0.pNext = &existing1;
        existing1.ObjectNameW = L"heap-w";
        existing1.AllocationType = D3D12_DRED_ALLOCATION_TYPE_HEAP;
        freed0.pObject = reinterpret_cast<const IUnknown*>(std::uintptr_t{0x3000});
        freed0.AllocationType = static_cast<D3D12_DRED_ALLOCATION_TYPE>(99);
        fault.PageFaultVA = 0x123456789000ull;
        fault.pHeadExistingAllocationNode = &existing0;
        fault.pHeadRecentFreedAllocationNode = &freed0;
    }
};

void check_full_report()
{
    std::printf("case full report\n");
    const Sample sample;
    std::vector<std::string> lines;
    auto sink = [&lines](const char* line) { lines.push_back(line); };
    const unsigned emitted = x2w_startup::dred_report(&sample.breadcrumbs, &sample.fault, sink);
    const char* label = "full report";
    expect(emitted == 24 && lines.size() == 24, "full report: 24 lines");
    // The partly completed node comes first and lists its ops from op 0 up to 4 past the completed count.
    expect_line(lines, 0, "x2w-d3d12-dred node 0 list=\"list-a\" queue=\"queue-w\" count=12 completed=6", label);
    expect_line(lines, 1, "x2w-d3d12-dred node 0 op 0 Dispatch", label);
    expect_line(lines, 5, "x2w-d3d12-dred node 0 op 4 Dispatch", label);
    expect_line(lines, 6, "x2w-d3d12-dred node 0 op 5 SetMarker \"cs 0123456789abcdef\"", label);
    expect_line(lines, 7, "x2w-d3d12-dred node 0 op 6 DrawInstanced <- first not completed", label);
    expect_line(lines, 8, "x2w-d3d12-dred node 0 op 7 Dispatch \"pass ?\"", label);
    expect_line(lines, 10, "x2w-d3d12-dred node 0 op 9 op200", label);
    expect_line(lines, 11, "x2w-d3d12-dred node 0 op 10 Dispatch", label);
    expect_line(lines, 12, "x2w-d3d12-dred queue \"queue-w\": 1 nodes, 0 completed, 1 partial, 0 not started, 0 unknown",
                label);
    expect_line(lines, 13, "x2w-d3d12-dred queue " + pointer_text(0x2000) +
                               ": 1 nodes, 1 completed, 0 partial, 0 not started, 0 unknown", label);
    expect_line(lines, 14, "x2w-d3d12-dred node 1 list=" + pointer_text(0x1000) + " queue=" + pointer_text(0x2000) +
                               " count=3 completed=3", label);
    expect_line(lines, 15, "x2w-d3d12-dred node 1 op 0 BeginCommandList", label);
    expect_line(lines, 16, "x2w-d3d12-dred node 1 op 1 Barrier", label);
    expect_line(lines, 17, "x2w-d3d12-dred node 1 op 2 Present", label);
    expect_line(lines, 18,
                "x2w-d3d12-dred breadcrumbs: 2 nodes, 1 unfinished shown, 0 unfinished skipped, 1 recent shown, "
                "0 skipped, 0 lines skipped", label);
    expect_line(lines, 19, "x2w-d3d12-dred page fault va=0x0000123456789000", label);
    expect_line(lines, 20, "x2w-d3d12-dred existing allocation \"tex-a\" type=Resource", label);
    expect_line(lines, 21, "x2w-d3d12-dred existing allocation \"heap-w\" type=Heap", label);
    expect_line(lines, 22, "x2w-d3d12-dred freed allocation " + pointer_text(0x3000) + " type=type99", label);
    expect_line(lines, 23,
                "x2w-d3d12-dred allocations: existing 2 shown, 0 skipped, freed 1 shown, 0 skipped, 0 lines skipped",
                label);
    for (const auto& line : lines) std::printf("  %s\n", line.c_str());
}

void check_line_cap()
{
    std::printf("case line cap\n");
    const Sample sample;
    std::vector<std::string> lines;
    auto sink = [&lines](const char* line) { lines.push_back(line); };
    x2w_startup::DredLimits limits;
    limits.lines = 5;
    x2w_startup::dred_report(&sample.breadcrumbs, &sample.fault, sink, limits);
    const char* label = "line cap";
    expect(lines.size() == 9, "line cap: 5 detail lines and 4 summaries");
    expect_line(lines, 4, "x2w-d3d12-dred node 0 op 3 Dispatch", label);
    expect_line(lines, 5, "x2w-d3d12-dred queue \"queue-w\": 1 nodes, 0 completed, 1 partial, 0 not started, 0 unknown",
                label);
    expect_line(lines, 7,
                "x2w-d3d12-dred breadcrumbs: 2 nodes, 1 unfinished shown, 0 unfinished skipped, 1 recent shown, "
                "0 skipped, 11 lines skipped", label);
    expect_line(lines, 8,
                "x2w-d3d12-dred allocations: existing 2 shown, 0 skipped, freed 1 shown, 0 skipped, 4 lines skipped",
                label);
}

// 70 completed nodes on one queue: its summary and its 8 newest nodes; 64 allocation nodes per list.
void check_node_cap()
{
    std::printf("case node cap\n");
    std::vector<D3D12_AUTO_BREADCRUMB_NODE1> nodes(70);
    const UINT zero = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        nodes[i] = D3D12_AUTO_BREADCRUMB_NODE1{};
        nodes[i].pLastBreadcrumbValue = &zero;
        nodes[i].pNext = i + 1 < nodes.size() ? &nodes[i + 1] : nullptr;
    }
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 breadcrumbs{};
    breadcrumbs.pHeadAutoBreadcrumbNode = nodes.data();
    std::vector<D3D12_DRED_ALLOCATION_NODE1> allocations(66);
    for (std::size_t i = 0; i < allocations.size(); ++i) {
        allocations[i] = D3D12_DRED_ALLOCATION_NODE1{};
        allocations[i].ObjectNameA = "buffer";
        allocations[i].AllocationType = D3D12_DRED_ALLOCATION_TYPE_RESOURCE;
        allocations[i].pNext = i + 1 < allocations.size() ? &allocations[i + 1] : nullptr;
    }
    D3D12_DRED_PAGE_FAULT_OUTPUT1 fault{};
    fault.pHeadExistingAllocationNode = allocations.data();
    std::vector<std::string> lines;
    auto sink = [&lines](const char* line) { lines.push_back(line); };
    x2w_startup::dred_report(&breadcrumbs, &fault, sink);
    const char* label = "node cap";
    // The queue summary, 8 node lines, the breadcrumb summary, the fault address, 64 allocation lines and the
    // allocation summary.
    expect(lines.size() == 76, "node cap: 76 lines");
    expect_line(lines, 0, "x2w-d3d12-dred queue " + pointer_text(0) +
                              ": 70 nodes, 70 completed, 0 partial, 0 not started, 0 unknown", label);
    expect_line(lines, 1, "x2w-d3d12-dred node 62 list=" + pointer_text(0) + " queue=" + pointer_text(0) +
                              " count=0 completed=0", label);
    expect_line(lines, 8, "x2w-d3d12-dred node 69 list=" + pointer_text(0) + " queue=" + pointer_text(0) +
                              " count=0 completed=0", label);
    expect_line(lines, 9,
                "x2w-d3d12-dred breadcrumbs: 70 nodes, 0 unfinished shown, 0 unfinished skipped, 8 recent shown, "
                "62 skipped, 0 lines skipped", label);
    expect_line(lines, 75,
                "x2w-d3d12-dred allocations: existing 64 shown, 2 skipped, freed 0 shown, 0 skipped, 0 lines skipped",
                label);
}

// 300 completed nodes on one queue, then a partly completed node on it and a node not started on a second queue,
// at the end of the chain: both unfinished nodes come first, then each queue's summary and newest nodes.
struct LateChain {
    D3D12_AUTO_BREADCRUMB_OP begin[1] = {op_begin_list};
    D3D12_AUTO_BREADCRUMB_OP partial_ops[4] = {op_begin_list, D3D12_AUTO_BREADCRUMB_OP_SETMARKER,
                                               D3D12_AUTO_BREADCRUMB_OP_DISPATCH, op_barrier};
    UINT one = 1, two = 2, zero = 0;
    D3D12_DRED_BREADCRUMB_CONTEXT marker{1, L"cs-xlat 00000000000000aa"};
    std::vector<D3D12_AUTO_BREADCRUMB_NODE1> nodes;
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 breadcrumbs{};

    LateChain() : nodes(302)
    {
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            auto& node = nodes[i];
            node = D3D12_AUTO_BREADCRUMB_NODE1{};
            node.pCommandQueue = reinterpret_cast<ID3D12CommandQueue*>(std::uintptr_t{0x10});
            node.BreadcrumbCount = 1;
            node.pLastBreadcrumbValue = &one;
            node.pCommandHistory = begin;
            node.pNext = i + 1 < nodes.size() ? &nodes[i + 1] : nullptr;
        }
        auto& partial = nodes[300];
        partial.BreadcrumbCount = 4;
        partial.pLastBreadcrumbValue = &two;
        partial.pCommandHistory = partial_ops;
        partial.BreadcrumbContextsCount = 1;
        partial.pBreadcrumbContexts = &marker;
        auto& waiting = nodes[301];
        waiting.pCommandListDebugNameA = "late";
        waiting.pCommandQueue = reinterpret_cast<ID3D12CommandQueue*>(std::uintptr_t{0x20});
        waiting.BreadcrumbCount = 2;
        waiting.pLastBreadcrumbValue = &zero;
        waiting.pCommandHistory = nullptr;
        breadcrumbs.pHeadAutoBreadcrumbNode = nodes.data();
    }
};

void check_late_partial()
{
    std::printf("case late partial\n");
    const LateChain chain;
    std::vector<std::string> lines;
    auto sink = [&lines](const char* line) { lines.push_back(line); };
    x2w_startup::dred_report(&chain.breadcrumbs, nullptr, sink);
    const char* label = "late partial";
    const std::string q1 = pointer_text(0x10), q2 = pointer_text(0x20), none = pointer_text(0);
    expect(lines.size() == 24, "late partial: 24 lines");
    expect_line(lines, 0, "x2w-d3d12-dred node 300 list=" + none + " queue=" + q1 + " count=4 completed=2", label);
    expect_line(lines, 1, "x2w-d3d12-dred node 300 op 0 BeginCommandList", label);
    expect_line(lines, 2, "x2w-d3d12-dred node 300 op 1 SetMarker \"cs-xlat 00000000000000aa\"", label);
    expect_line(lines, 3, "x2w-d3d12-dred node 300 op 2 Dispatch <- first not completed", label);
    expect_line(lines, 4, "x2w-d3d12-dred node 300 op 3 Barrier", label);
    expect_line(lines, 5, "x2w-d3d12-dred node 301 list=\"late\" queue=" + q2 + " count=2 completed=0", label);
    expect_line(lines, 6, "x2w-d3d12-dred queue " + q1 + ": 301 nodes, 300 completed, 1 partial, 0 not started, 0 unknown",
                label);
    // The 8 newest nodes of the first queue are 293 to 300; 300 is already printed.
    expect_line(lines, 7, "x2w-d3d12-dred node 293 list=" + none + " queue=" + q1 + " count=1 completed=1", label);
    expect_line(lines, 8, "x2w-d3d12-dred node 293 op 0 BeginCommandList", label);
    expect_line(lines, 19, "x2w-d3d12-dred node 299 list=" + none + " queue=" + q1 + " count=1 completed=1", label);
    expect_line(lines, 20, "x2w-d3d12-dred node 299 op 0 BeginCommandList", label);
    expect_line(lines, 21, "x2w-d3d12-dred queue " + q2 + ": 1 nodes, 0 completed, 0 partial, 1 not started, 0 unknown",
                label);
    expect_line(lines, 22,
                "x2w-d3d12-dred breadcrumbs: 302 nodes, 2 unfinished shown, 0 unfinished skipped, 7 recent shown, "
                "293 skipped, 0 lines skipped", label);
    expect_line(lines, 23, "x2w-d3d12-dred page fault: none", label);

    // With one unfinished node allowed, the node not started is printed as its queue's newest node.
    x2w_startup::DredLimits limits;
    limits.unfinished = 1;
    lines.clear();
    x2w_startup::dred_report(&chain.breadcrumbs, nullptr, sink, limits);
    label = "unfinished cap";
    expect(lines.size() == 24, "unfinished cap: 24 lines");
    expect_line(lines, 5, "x2w-d3d12-dred queue " + q1 + ": 301 nodes, 300 completed, 1 partial, 0 not started, 0 unknown",
                label);
    expect_line(lines, 20, "x2w-d3d12-dred queue " + q2 + ": 1 nodes, 0 completed, 0 partial, 1 not started, 0 unknown",
                label);
    expect_line(lines, 21, "x2w-d3d12-dred node 301 list=\"late\" queue=" + q2 + " count=2 completed=0", label);
    expect_line(lines, 22,
                "x2w-d3d12-dred breadcrumbs: 302 nodes, 1 unfinished shown, 1 unfinished skipped, 8 recent shown, "
                "293 skipped, 0 lines skipped", label);
}

// A partly completed node with more ops than the cap: the last 64 up to 4 past the completed count.
void check_partial_cap()
{
    std::printf("case partial cap\n");
    std::vector<D3D12_AUTO_BREADCRUMB_OP> ops(100, D3D12_AUTO_BREADCRUMB_OP_DISPATCH);
    const UINT completed = 80;
    D3D12_AUTO_BREADCRUMB_NODE1 node{};
    node.BreadcrumbCount = 100;
    node.pLastBreadcrumbValue = &completed;
    node.pCommandHistory = ops.data();
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 breadcrumbs{};
    breadcrumbs.pHeadAutoBreadcrumbNode = &node;
    std::vector<std::string> lines;
    auto sink = [&lines](const char* line) { lines.push_back(line); };
    x2w_startup::dred_report(&breadcrumbs, nullptr, sink);
    const char* label = "partial cap";
    expect(lines.size() == 69, "partial cap: 69 lines");
    expect_line(lines, 1, "x2w-d3d12-dred node 0 ops 0 to 20 not shown", label);
    expect_line(lines, 2, "x2w-d3d12-dred node 0 op 21 Dispatch", label);
    expect_line(lines, 61, "x2w-d3d12-dred node 0 op 80 Dispatch <- first not completed", label);
    expect_line(lines, 65, "x2w-d3d12-dred node 0 op 84 Dispatch", label);
    expect_line(lines, 66, "x2w-d3d12-dred queue " + pointer_text(0) +
                               ": 1 nodes, 0 completed, 1 partial, 0 not started, 0 unknown", label);
}

// A partly completed node with three SetMarker ops whose first op not completed follows the second, and a marker
// journal lookup that knows one list: its markers, matched by pointer.
struct MarkerChain {
    D3D12_AUTO_BREADCRUMB_OP ops[7] = {op_begin_list,
                                       D3D12_AUTO_BREADCRUMB_OP_SETMARKER, D3D12_AUTO_BREADCRUMB_OP_DISPATCH,
                                       D3D12_AUTO_BREADCRUMB_OP_SETMARKER, D3D12_AUTO_BREADCRUMB_OP_DISPATCH,
                                       D3D12_AUTO_BREADCRUMB_OP_SETMARKER, D3D12_AUTO_BREADCRUMB_OP_DISPATCH};
    UINT completed = 4;
    D3D12_AUTO_BREADCRUMB_NODE1 node{};
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 breadcrumbs{};
    const ID3D12GraphicsCommandList* known = reinterpret_cast<const ID3D12GraphicsCommandList*>(std::uintptr_t{0x4000});
    std::vector<std::string> markers;

    MarkerChain()
    {
        node.pCommandList = reinterpret_cast<ID3D12GraphicsCommandList*>(std::uintptr_t{0x4000});
        node.pCommandListDebugNameA = "list-m";
        node.pCommandQueueDebugNameA = "queue-m";
        node.BreadcrumbCount = 7;
        node.pLastBreadcrumbValue = &completed;
        node.pCommandHistory = ops;
        breadcrumbs.pHeadAutoBreadcrumbNode = &node;
    }

    static bool find(const void* context, const ID3D12GraphicsCommandList* list, unsigned, std::vector<std::string>& out)
    {
        const auto* chain = static_cast<const MarkerChain*>(context);
        if (list != chain->known) return false;
        out = chain->markers;
        return true;
    }

    std::vector<std::string> report() const
    {
        std::vector<std::string> lines;
        x2w_startup::DredMarkerJournal journal;
        journal.find = find;
        journal.context = this;
        x2w_startup::dred_report(&breadcrumbs, nullptr, [&lines](const char* line) { lines.push_back(line); },
                                 x2w_startup::DredLimits{}, journal);
        return lines;
    }
};

void check_marker_journal()
{
    std::printf("case marker journal\n");
    MarkerChain chain;
    chain.markers = {"cs-xlat 00000000000000a1", "cs-xlat 00000000000000a2", "cs-xlat 00000000000000a3"};
    std::vector<std::string> lines = chain.report();
    const char* label = "marker journal";
    expect(lines.size() == 15, "marker journal: 15 lines");
    expect_line(lines, 0, "x2w-d3d12-dred node 0 list=\"list-m\" queue=\"queue-m\" count=7 completed=4", label);
    expect_line(lines, 4, "x2w-d3d12-dred node 0 op 3 SetMarker", label);
    expect_line(lines, 5, "x2w-d3d12-dred node 0 op 4 Dispatch <- first not completed", label);
    expect_line(lines, 7, "x2w-d3d12-dred node 0 op 6 Dispatch", label);
    expect_line(lines, 8, "x2w-d3d12-dred node 0 markers: journal 3, SetMarker ops 3, completed SetMarker ops 2", label);
    expect_line(lines, 9, "x2w-d3d12-dred node 0 marker 0 \"cs-xlat 00000000000000a1\"", label);
    expect_line(lines, 10, "x2w-d3d12-dred node 0 marker 1 \"cs-xlat 00000000000000a2\" <- before first not completed",
                label);
    expect_line(lines, 11, "x2w-d3d12-dred node 0 marker 2 \"cs-xlat 00000000000000a3\"", label);
    expect_line(lines, 12, "x2w-d3d12-dred queue \"queue-m\": 1 nodes, 0 completed, 1 partial, 0 not started, 0 unknown",
                label);
    expect_line(lines, 13,
                "x2w-d3d12-dred breadcrumbs: 1 nodes, 1 unfinished shown, 0 unfinished skipped, 0 recent shown, "
                "0 skipped, 0 lines skipped", label);

    // A journal shorter than the node's SetMarker ops: the marker before the first op not completed is not in it.
    chain.markers = {"cs-xlat 00000000000000a1"};
    lines = chain.report();
    label = "short marker journal";
    expect(lines.size() == 14, "short marker journal: 14 lines");
    expect_line(lines, 8, "x2w-d3d12-dred node 0 markers: journal 1, SetMarker ops 3, completed SetMarker ops 2", label);
    expect_line(lines, 9, "x2w-d3d12-dred node 0 marker 0 \"cs-xlat 00000000000000a1\"", label);
    expect_line(lines, 10, "x2w-d3d12-dred node 0 marker 1 before first not completed: not in the journal", label);
    expect_line(lines, 11, "x2w-d3d12-dred queue \"queue-m\": 1 nodes, 0 completed, 1 partial, 0 not started, 0 unknown",
                label);

    // No journal for the node's list.
    chain.known = nullptr;
    lines = chain.report();
    label = "absent marker journal";
    expect(lines.size() == 12, "absent marker journal: 12 lines");
    expect_line(lines, 8, "x2w-d3d12-dred node 0 markers: no CPU journal", label);
    expect_line(lines, 9, "x2w-d3d12-dred queue \"queue-m\": 1 nodes, 0 completed, 1 partial, 0 not started, 0 unknown",
                label);

    // The node finished: the queue summary, the node and its last 4 ops, the two summaries, no marker line.
    chain.known = reinterpret_cast<const ID3D12GraphicsCommandList*>(std::uintptr_t{0x4000});
    chain.completed = 7;
    lines = chain.report();
    expect(lines.size() == 8, "finished node: no marker lines");
    expect_line(lines, 5, "x2w-d3d12-dred node 0 op 6 Dispatch", "finished node");
    chain.completed = 4;

    // The pure function: a cap of 2 ends 4 past the picked rank; unknown completed picks none.
    std::vector<D3D12_AUTO_BREADCRUMB_OP> markers_only(8, D3D12_AUTO_BREADCRUMB_OP_SETMARKER);
    const std::vector<std::string> eight = {"m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7"};
    const UINT two = 2;
    lines = x2w_startup::dred_marker_lines(3, markers_only.data(), 8, &two, &eight, 2);
    label = "marker cap";
    expect(lines.size() == 5, "marker cap: 5 lines");
    expect_line(lines, 0, "x2w-d3d12-dred node 3 markers: journal 8, SetMarker ops 8, completed SetMarker ops 2", label);
    expect_line(lines, 1, "x2w-d3d12-dred node 3 markers 0 to 3 not shown", label);
    expect_line(lines, 2, "x2w-d3d12-dred node 3 marker 4 \"m4\"", label);
    expect_line(lines, 3, "x2w-d3d12-dred node 3 marker 5 \"m5\"", label);
    expect_line(lines, 4, "x2w-d3d12-dred node 3 markers 6 to 7 not shown", label);
    lines = x2w_startup::dred_marker_lines(3, markers_only.data(), 8, nullptr, &eight, 64);
    label = "marker unknown completed";
    expect(lines.size() == 9, "marker unknown completed: 9 lines");
    expect_line(lines, 0, "x2w-d3d12-dred node 3 markers: journal 8, SetMarker ops 8, completed SetMarker ops unknown",
                label);
    expect_line(lines, 8, "x2w-d3d12-dred node 3 marker 7 \"m7\"", label);
    lines = x2w_startup::dred_marker_lines(3, markers_only.data(), 8, &two, nullptr, 64);
    expect(lines.size() == 1, "marker no journal: 1 line");
    expect_line(lines, 0, "x2w-d3d12-dred node 3 markers: no CPU journal", "marker no journal");
}

void check_marker_text()
{
    std::printf("case marker text\n");
    wchar_t text[x2w_startup::dred_marker_chars];
    const unsigned size = x2w_startup::dred_marker_text("cs-xlat", 0x0123456789abcdefull, text);
    expect(std::wcscmp(text, L"cs-xlat 0123456789abcdef") == 0, "marker text: word and 16 hex digits");
    expect(size == 25 * sizeof(wchar_t), "marker text: size with the terminator");
    x2w_startup::dred_marker_text("a-word-longer-than-twelve", 0, text);
    expect(std::wcscmp(text, L"a-word-longe 0000000000000000") == 0, "marker text: word cut at 12 characters");
}

void check_none()
{
    std::printf("case none\n");
    std::vector<std::string> lines;
    auto sink = [&lines](const char* line) { lines.push_back(line); };
    const D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 empty{};
    x2w_startup::dred_report(nullptr, nullptr, sink);
    x2w_startup::dred_report(&empty, nullptr, sink);
    const char* label = "none";
    expect(lines.size() == 4, "none: 4 lines");
    expect_line(lines, 0, "x2w-d3d12-dred breadcrumbs: none", label);
    expect_line(lines, 1, "x2w-d3d12-dred page fault: none", label);
    expect_line(lines, 2, "x2w-d3d12-dred breadcrumbs: none", label);

    D3D12_AUTO_BREADCRUMB_NODE1 node{};
    node.pCommandListDebugNameA = "l";
    node.pCommandQueueDebugNameA = "q";
    node.BreadcrumbCount = 5;
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 unknown{};
    unknown.pHeadAutoBreadcrumbNode = &node;
    lines.clear();
    x2w_startup::dred_report(&unknown, nullptr, sink);
    expect_line(lines, 0, "x2w-d3d12-dred node 0 list=\"l\" queue=\"q\" count=5 completed=unknown", "unknown completed");
    expect_line(lines, 1, "x2w-d3d12-dred queue \"q\": 1 nodes, 0 completed, 0 partial, 0 not started, 1 unknown",
                "unknown completed");
    expect(lines.size() == 4, "unknown completed: no op lines");
}

void check_stop_seconds()
{
    std::printf("case stop seconds\n");
    using x2w_startup::parse_stop_seconds;
    expect(parse_stop_seconds(nullptr) == -1, "stop seconds: null");
    expect(parse_stop_seconds("") == -1, "stop seconds: empty");
    expect(parse_stop_seconds("abc") == -1, "stop seconds: not a number");
    expect(parse_stop_seconds("-1") == -1, "stop seconds: negative");
    expect(parse_stop_seconds("5s") == -1, "stop seconds: trailing text");
    expect(parse_stop_seconds("0") == 0, "stop seconds: 0");
    expect(parse_stop_seconds("5") == 5, "stop seconds: 5");
    expect(parse_stop_seconds("99999") == 3600, "stop seconds: capped at 3600");
}

// The device code's gate: with the switch off, nothing reaches the sink.
std::size_t gated_lines()
{
    const Sample sample;
    std::vector<std::string> lines;
    SetLastError(1234);
    const bool on = x2w_startup::dred_requested();
    expect(GetLastError() == 1234, "dred_requested keeps GetLastError");
    if (on)
        x2w_startup::dred_report(&sample.breadcrumbs, &sample.fault, [&lines](const char* line) { lines.push_back(line); });
    std::size_t prefixed = 0;
    for (const auto& line : lines)
        if (line.compare(0, 15, "x2w-d3d12-dred ") == 0) ++prefixed;
    return prefixed;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && std::strcmp(argv[1], "--phase") == 0) {
        if (std::strcmp(argv[2], "switch-on") == 0)
            expect(gated_lines() == 24, "the switch on writes x2w-d3d12-dred lines");
        else if (std::strcmp(argv[2], "switch-off") == 0)
            expect(gated_lines() == 0, "the switch off writes no x2w-d3d12-dred line");
        else
            expect(false, "unknown phase");
    } else {
        check_full_report();
        check_line_cap();
        check_node_cap();
        check_late_partial();
        check_partial_cap();
        check_marker_journal();
        check_marker_text();
        check_none();
        check_stop_seconds();
    }
    std::printf("%d cases, %d failures\n", cases, failures);
    return failures ? 1 : 0;
}
