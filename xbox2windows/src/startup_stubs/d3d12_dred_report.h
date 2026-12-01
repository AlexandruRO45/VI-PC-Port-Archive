#pragma once

// X2W_D3D12_DRED=1 (docs/startup-runtime.md): the device removed extended data (auto-breadcrumbs and the
// page fault allocations) as "x2w-d3d12-dred" lines. Plain functions over the d3d12.h DRED structures and a
// line sink, so tests/startup_d3d12_dred_check.cpp checks the lines, the caps and the skipped counts without
// a device.
//
// Each breadcrumb node prints its position in the DRED chain, its command list and queue (debug name, else
// pointer), BreadcrumbCount and the completed count (*pLastBreadcrumbValue, the number of ops the GPU completed:
// ops below it have completed, op `completed` is the first that did not). The chain runs from older to newer
// submissions. First every unfinished node (completed < count, or no completed value) in chain order, at most
// `unfinished` of them; then, per queue in order of first appearance, one summary line (nodes, completed, partial,
// not started, unknown) and the `recent` newest nodes of that queue not printed yet. A partly completed node
// (0 < completed < count) prints its ops from the start up to completed + 4, the last `partial_ops` of them; any
// other node prints the ops from completed - 4 to completed + 4. The first op that did not complete is marked, and
// a breadcrumb context string (a SetMarker or BeginEvent text) is printed after the op it belongs to. At most
// `lines` detail lines are printed in all; the summary lines are always printed and give the skipped counts.
//
// With a marker journal (the stand-in's CPU copy of the SetMarker texts it recorded on each desktop list since that
// list's last Reset), each unfinished node also prints its list's markers by rank and names the one recorded just
// before the first op that did not complete (dred_marker_lines), so the key is known without breadcrumb contexts.

#include <d3d12.h>

#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace x2w_startup {

struct DredLimits {
    unsigned unfinished = 256;  // unfinished breadcrumb nodes, in chain order
    unsigned recent = 8;        // newest breadcrumb nodes per queue
    unsigned partial_ops = 64;  // ops of a partly completed node
    unsigned queues = 64;       // queues with their own summary; nodes of later queues share an "other" one
    unsigned nodes = 64;        // allocation nodes per page fault list (existing, recently freed)
    unsigned lines = 2000;      // detail lines in all
    unsigned markers = 64;      // journal markers per unfinished node
};

// The stand-in's CPU copy of its SetMarker texts per desktop list, in recording order, kept per submission. find
// copies into `out` the recording of the submission of `list` that `back` later submissions of the same list follow
// (0: its last), as `back` newer nodes of that list follow the node in the chain, and returns true, or returns false
// when it has none. With no find, the report prints no marker lines.
struct DredMarkerJournal {
    bool (*find)(const void* context, const ID3D12GraphicsCommandList* list, unsigned back,
                 std::vector<std::string>& out) = nullptr;
    const void* context = nullptr;
};

// The marker lines of an unfinished node `index` with `count` ops (null ops: unknown) and `completed` ops done (null:
// unknown). k is the number of SetMarker ops below `completed`; the marker of rank k - 1 is the last one recorded
// before the first op that did not complete. Lines: one count line ("journal <n>, SetMarker ops <n>, completed
// SetMarker ops <k>"), then `x2w-d3d12-dred node <index> marker <i> "<text>"` for at most `cap` journal markers
// ending 4 past that rank (all markers when no rank is known), that one marked " <- before first not completed",
// and a "not in the journal" line when the journal is shorter than that rank. A null journal gives one
// "no CPU journal" line. Texts print as printable ASCII, at most 120 characters.
inline std::vector<std::string> dred_marker_lines(unsigned index, const D3D12_AUTO_BREADCRUMB_OP* ops, UINT count,
                                                  const UINT* completed, const std::vector<std::string>* journal,
                                                  unsigned cap = 64)
{
    std::vector<std::string> lines;
    char text[256];
    if (!journal) {
        std::snprintf(text, sizeof(text), "x2w-d3d12-dred node %u markers: no CPU journal", index);
        lines.push_back(text);
        return lines;
    }
    unsigned markers = 0, done = 0;
    const UINT done_ops = completed ? (*completed < count ? *completed : count) : 0;
    for (UINT op = 0; ops && op < count; ++op) {
        if (ops[op] != D3D12_AUTO_BREADCRUMB_OP_SETMARKER) continue;
        ++markers;
        if (op < done_ops) ++done;
    }
    const bool known = ops && completed;
    char total[16] = "unknown", below[16] = "unknown";
    if (ops) std::snprintf(total, sizeof(total), "%u", markers);
    if (known) std::snprintf(below, sizeof(below), "%u", done);
    std::snprintf(text, sizeof(text), "x2w-d3d12-dred node %u markers: journal %zu, SetMarker ops %s, completed "
                  "SetMarker ops %s", index, journal->size(), total, below);
    lines.push_back(text);
    const bool picked = known && done > 0;
    const std::size_t before = picked ? done - 1 : 0;
    const std::size_t size = journal->size();
    std::size_t end = size;
    if (picked && before + 5 < size) end = before + 5;
    const std::size_t first = end > cap ? end - cap : 0;
    if (first) {
        std::snprintf(text, sizeof(text), "x2w-d3d12-dred node %u markers 0 to %zu not shown", index, first - 1);
        lines.push_back(text);
    }
    for (std::size_t i = first; i < end; ++i) {
        char quoted[124];
        std::size_t used = 0;
        for (const char c : (*journal)[i]) {
            if (used == 120) break;
            quoted[used++] = c >= 0x20 && c < 0x7f ? c : '?';
        }
        quoted[used] = 0;
        std::snprintf(text, sizeof(text), "x2w-d3d12-dred node %u marker %zu \"%s\"%s", index, i, quoted,
                      picked && i == before ? " <- before first not completed" : "");
        lines.push_back(text);
    }
    if (end < size) {
        std::snprintf(text, sizeof(text), "x2w-d3d12-dred node %u markers %zu to %zu not shown", index, end, size - 1);
        lines.push_back(text);
    }
    if (picked && before >= size) {
        std::snprintf(text, sizeof(text), "x2w-d3d12-dred node %u marker %zu before first not completed: not in the "
                      "journal", index, before);
        lines.push_back(text);
    }
    return lines;
}

// X2W_D3D12_DRED=1, read once by the caller. Keeps GetLastError (an absent variable sets it).
inline bool dred_requested()
{
    const DWORD saved = GetLastError();
    char value[4]{};
    const bool on = GetEnvironmentVariableA("X2W_D3D12_DRED", value, sizeof(value)) && value[0] == '1';
    SetLastError(saved);
    return on;
}

// X2W_STOP_AFTER_DEVICE_REMOVED=<seconds>: -1 (unset, empty or not a number) keeps running; else 0..3600.
inline long parse_stop_seconds(const char* value)
{
    if (!value || *value < '0' || *value > '9') return -1;
    char* end = nullptr;
    const long seconds = std::strtol(value, &end, 10);
    if (*end) return -1;
    return seconds > 3600 ? 3600 : seconds;
}

// The D3D12_AUTO_BREADCRUMB_OP names; 45 and 46 are written as numbers for SDKs that lack the constants.
inline const char* dred_op_name(D3D12_AUTO_BREADCRUMB_OP op)
{
    switch (static_cast<int>(op)) {
    case D3D12_AUTO_BREADCRUMB_OP_SETMARKER: return "SetMarker";
    case D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT: return "BeginEvent";
    case D3D12_AUTO_BREADCRUMB_OP_ENDEVENT: return "EndEvent";
    case D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED: return "DrawInstanced";
    case D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED: return "DrawIndexedInstanced";
    case D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT: return "ExecuteIndirect";
    case D3D12_AUTO_BREADCRUMB_OP_DISPATCH: return "Dispatch";
    case D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION: return "CopyBufferRegion";
    case D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION: return "CopyTextureRegion";
    case D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE: return "CopyResource";
    case D3D12_AUTO_BREADCRUMB_OP_COPYTILES: return "CopyTiles";
    case D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE: return "ResolveSubresource";
    case D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW: return "ClearRenderTargetView";
    case D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW: return "ClearUnorderedAccessView";
    case D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW: return "ClearDepthStencilView";
    case D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER: return "ResourceBarrier";
    case D3D12_AUTO_BREADCRUMB_OP_EXECUTEBUNDLE: return "ExecuteBundle";
    case D3D12_AUTO_BREADCRUMB_OP_PRESENT: return "Present";
    case D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA: return "ResolveQueryData";
    case D3D12_AUTO_BREADCRUMB_OP_BEGINSUBMISSION: return "BeginSubmission";
    case D3D12_AUTO_BREADCRUMB_OP_ENDSUBMISSION: return "EndSubmission";
    case D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE: return "WriteBufferImmediate";
    case D3D12_AUTO_BREADCRUMB_OP_BUILDRAYTRACINGACCELERATIONSTRUCTURE: return "BuildRaytracingAccelerationStructure";
    case D3D12_AUTO_BREADCRUMB_OP_DISPATCHRAYS: return "DispatchRays";
    case D3D12_AUTO_BREADCRUMB_OP_SETPIPELINESTATE1: return "SetPipelineState1";
    case D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH: return "DispatchMesh";
    case 45: return "Barrier";           // D3D12_AUTO_BREADCRUMB_OP_BARRIER
    case 46: return "BeginCommandList";  // D3D12_AUTO_BREADCRUMB_OP_BEGIN_COMMAND_LIST
    default: return nullptr;
    }
}

// The queue and list type word of the debug names the stand-in sets with X2W_D3D12_DRED=1.
inline const char* dred_list_type_word(D3D12_COMMAND_LIST_TYPE type)
{
    switch (type) {
    case D3D12_COMMAND_LIST_TYPE_DIRECT: return "direct";
    case D3D12_COMMAND_LIST_TYPE_BUNDLE: return "bundle";
    case D3D12_COMMAND_LIST_TYPE_COMPUTE: return "compute";
    case D3D12_COMMAND_LIST_TYPE_COPY: return "copy";
    default: return "other";
    }
}

// The SetMarker text the stand-in records before a dispatch, ExecuteIndirect or mesh dispatch with
// X2W_D3D12_DRED=1: "<word> <key as 16 hex digits>" (the word at most 12 characters), as the wide string
// SetMarker metadata 0 carries. Returns its size in bytes with the terminator.
constexpr std::size_t dred_marker_chars = 32;
inline unsigned dred_marker_text(const char* word, unsigned long long key, wchar_t (&out)[dred_marker_chars])
{
    char narrow[dred_marker_chars];
    int n = std::snprintf(narrow, sizeof(narrow), "%.12s %016llx", word ? word : "", key);
    if (n < 0) {
        n = 0;
        narrow[0] = 0;
    }
    if (n >= static_cast<int>(sizeof(narrow))) n = static_cast<int>(sizeof(narrow)) - 1;
    for (int i = 0; i <= n; ++i) out[i] = static_cast<wchar_t>(static_cast<unsigned char>(narrow[i]));
    return static_cast<unsigned>((n + 1) * sizeof(wchar_t));
}

inline const char* dred_allocation_name(D3D12_DRED_ALLOCATION_TYPE type)
{
    switch (type) {
    case D3D12_DRED_ALLOCATION_TYPE_COMMAND_QUEUE: return "CommandQueue";
    case D3D12_DRED_ALLOCATION_TYPE_COMMAND_ALLOCATOR: return "CommandAllocator";
    case D3D12_DRED_ALLOCATION_TYPE_PIPELINE_STATE: return "PipelineState";
    case D3D12_DRED_ALLOCATION_TYPE_COMMAND_LIST: return "CommandList";
    case D3D12_DRED_ALLOCATION_TYPE_FENCE: return "Fence";
    case D3D12_DRED_ALLOCATION_TYPE_DESCRIPTOR_HEAP: return "DescriptorHeap";
    case D3D12_DRED_ALLOCATION_TYPE_HEAP: return "Heap";
    case D3D12_DRED_ALLOCATION_TYPE_QUERY_HEAP: return "QueryHeap";
    case D3D12_DRED_ALLOCATION_TYPE_COMMAND_SIGNATURE: return "CommandSignature";
    case D3D12_DRED_ALLOCATION_TYPE_RESOURCE: return "Resource";
    case D3D12_DRED_ALLOCATION_TYPE_STATE_OBJECT: return "StateObject";
    default: return nullptr;
    }
}

// A quoted debug name (narrow first, wide as printable ASCII, at most 120 characters), else the pointer.
inline void dred_name(const char* narrow, const wchar_t* wide, const void* object, char* out, std::size_t size)
{
    if (narrow && *narrow) {
        std::snprintf(out, size, "\"%.120s\"", narrow);
        return;
    }
    if (wide && *wide && size >= 4) {
        std::size_t used = 0;
        out[used++] = '"';
        for (; *wide && used + 2 < size && used < 121; ++wide)
            out[used++] = *wide >= 0x20 && *wide < 0x7f ? static_cast<char>(*wide) : '?';
        out[used++] = '"';
        out[used] = 0;
        return;
    }
    std::snprintf(out, size, "%p", object);
}

// Counts the detail lines against the cap; summary lines bypass it.
template<class Sink>
class DredWriter {
public:
    DredWriter(Sink& sink, unsigned limit) : sink_(sink), limit_(limit) {}
    unsigned skipped() const { return skipped_; }
    unsigned emitted() const { return emitted_; }
    void line(const char* format, ...)
    {
        if (detail_ >= limit_) {
            ++skipped_;
            return;
        }
        ++detail_;
        va_list args;
        va_start(args, format);
        emit(format, args);
        va_end(args);
    }
    void summary(const char* format, ...)
    {
        va_list args;
        va_start(args, format);
        emit(format, args);
        va_end(args);
    }

private:
    void emit(const char* format, va_list args)
    {
        char text[512];
        if (std::vsnprintf(text, sizeof(text), format, args) < 0) return;
        ++emitted_;
        const char* const line = text;
        sink_(line);
    }
    Sink& sink_;
    unsigned limit_, detail_ = 0, skipped_ = 0, emitted_ = 0;
};

// Nodes past the cap are only counted (a corrupt list stops counting after 1 << 20).
template<class Node>
unsigned dred_count_rest(const Node* node)
{
    unsigned count = 0;
    for (; node && count < (1u << 20); node = node->pNext) ++count;
    return count;
}

enum class DredNodeState { completed, partial, not_started, unknown };

inline DredNodeState dred_node_state(const D3D12_AUTO_BREADCRUMB_NODE1& node)
{
    if (!node.pLastBreadcrumbValue) return DredNodeState::unknown;
    const UINT completed = *node.pLastBreadcrumbValue;
    if (completed >= node.BreadcrumbCount) return DredNodeState::completed;
    return completed ? DredNodeState::partial : DredNodeState::not_started;
}

// One node: its line, then its ops (see the top of the file). `index` is its position in the chain.
template<class Sink>
void dred_report_ops(unsigned index, const D3D12_AUTO_BREADCRUMB_NODE1* node, DredWriter<Sink>& out,
                     const DredLimits& limits)
{
    char list[128], queue[128];
    dred_name(node->pCommandListDebugNameA, node->pCommandListDebugNameW, node->pCommandList, list, sizeof(list));
    dred_name(node->pCommandQueueDebugNameA, node->pCommandQueueDebugNameW, node->pCommandQueue, queue, sizeof(queue));
    if (!node->pLastBreadcrumbValue) {
        out.line("x2w-d3d12-dred node %u list=%s queue=%s count=%u completed=unknown", index, list, queue,
                 node->BreadcrumbCount);
        return;
    }
    const unsigned long long completed = *node->pLastBreadcrumbValue;
    out.line("x2w-d3d12-dred node %u list=%s queue=%s count=%u completed=%llu", index, list, queue,
             node->BreadcrumbCount, completed);
    if (!node->pCommandHistory) return;
    const unsigned long long end = completed + 5 < node->BreadcrumbCount ? completed + 5 : node->BreadcrumbCount;
    unsigned long long first = completed > 4 ? completed - 4 : 0;
    if (dred_node_state(*node) == DredNodeState::partial) {
        first = end > limits.partial_ops ? end - limits.partial_ops : 0;
        if (first) out.line("x2w-d3d12-dred node %u ops 0 to %llu not shown", index, first - 1);
    }
    for (unsigned long long op = first; op < end; ++op) {
        const D3D12_AUTO_BREADCRUMB_OP value = node->pCommandHistory[op];
        const char* name = dred_op_name(value);
        char number[16];
        if (!name) {
            std::snprintf(number, sizeof(number), "op%d", static_cast<int>(value));
            name = number;
        }
        char context[128] = "";
        for (UINT c = 0; node->pBreadcrumbContexts && c < node->BreadcrumbContextsCount; ++c) {
            const D3D12_DRED_BREADCRUMB_CONTEXT& entry = node->pBreadcrumbContexts[c];
            if (entry.BreadcrumbIndex != op || !entry.pContextString || !*entry.pContextString) continue;
            context[0] = ' ';
            dred_name(nullptr, entry.pContextString, nullptr, context + 1, sizeof(context) - 1);
            break;
        }
        out.line("x2w-d3d12-dred node %u op %llu %s%s%s", index, op, name, context,
                 op == completed ? " <- first not completed" : "");
    }
}

// The node and its ops, then, for an unfinished node and a journal, the marker lines of its list.
template<class Sink>
void dred_report_node(unsigned index, const D3D12_AUTO_BREADCRUMB_NODE1* node, DredWriter<Sink>& out,
                      const DredLimits& limits, const DredMarkerJournal& journal, unsigned back)
{
    dred_report_ops(index, node, out, limits);
    if (!journal.find || dred_node_state(*node) == DredNodeState::completed) return;
    std::vector<std::string> markers;
    const bool found = journal.find(journal.context, node->pCommandList, back, markers);
    for (const std::string& line : dred_marker_lines(index, node->pCommandHistory, node->BreadcrumbCount,
                                                     node->pLastBreadcrumbValue, found ? &markers : nullptr,
                                                     limits.markers))
        out.line("%s", line.c_str());
}

// The node selection described at the top of the file. Nodes past 1 << 20 in the chain (a corrupt list) are only
// counted as skipped.
template<class Sink>
void dred_report_breadcrumbs(const D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1* output, DredWriter<Sink>& out,
                             const DredLimits& limits, const DredMarkerJournal& journal)
{
    if (!output || !output->pHeadAutoBreadcrumbNode) {
        out.summary("x2w-d3d12-dred breadcrumbs: none");
        return;
    }
    const unsigned skipped_before = out.skipped();
    struct Queue {
        const ID3D12CommandQueue* queue;
        const D3D12_AUTO_BREADCRUMB_NODE1* first;  // gives the queue's name
        unsigned counts[4];                        // by DredNodeState
        std::vector<unsigned> recent;              // chain positions, newest first
    };
    std::vector<const D3D12_AUTO_BREADCRUMB_NODE1*> nodes;
    std::vector<unsigned> queue_of;  // index into queues, or limits.queues for "other"
    std::vector<Queue> queues;
    Queue other{};
    const D3D12_AUTO_BREADCRUMB_NODE1* node = output->pHeadAutoBreadcrumbNode;
    for (; node && nodes.size() < (1u << 20); node = node->pNext) {
        std::size_t q = 0;
        while (q < queues.size() && queues[q].queue != node->pCommandQueue) ++q;
        if (q == queues.size() && queues.size() < limits.queues)
            queues.push_back(Queue{node->pCommandQueue, node, {}, {}});
        Queue& owner = q < queues.size() ? queues[q] : other;
        if (!owner.first) owner.first = node;
        ++owner.counts[static_cast<int>(dred_node_state(*node))];
        nodes.push_back(node);
        queue_of.push_back(q < queues.size() ? static_cast<unsigned>(q) : limits.queues);
    }
    const unsigned beyond = dred_count_rest(node);
    // Per node, the newer nodes of the same list in the chain: its submission counted back from the list's last.
    std::vector<unsigned> later(nodes.size());
    {
        std::unordered_map<const void*, unsigned> seen;
        for (std::size_t i = nodes.size(); i-- > 0;) later[i] = seen[nodes[i]->pCommandList]++;
    }

    std::vector<bool> printed(nodes.size());
    unsigned unfinished_shown = 0, unfinished_skipped = 0, recent_shown = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (dred_node_state(*nodes[i]) == DredNodeState::completed) continue;
        if (unfinished_shown == limits.unfinished) {
            ++unfinished_skipped;
            continue;
        }
        ++unfinished_shown;
        printed[i] = true;
        dred_report_node(static_cast<unsigned>(i), nodes[i], out, limits, journal, later[i]);
    }
    for (std::size_t i = nodes.size(); i-- > 0;) {
        Queue& owner = queue_of[i] < queues.size() ? queues[queue_of[i]] : other;
        if (owner.recent.size() < limits.recent) owner.recent.push_back(static_cast<unsigned>(i));
    }
    std::vector<const Queue*> order;
    for (const Queue& queue : queues) order.push_back(&queue);
    if (other.first) order.push_back(&other);
    for (const Queue* queue : order) {
        char name[128];
        if (queue == &other)
            std::snprintf(name, sizeof(name), "other");
        else
            dred_name(queue->first->pCommandQueueDebugNameA, queue->first->pCommandQueueDebugNameW, queue->queue, name,
                      sizeof(name));
        const unsigned* c = queue->counts;
        out.summary("x2w-d3d12-dred queue %s: %u nodes, %u completed, %u partial, %u not started, %u unknown", name,
                    c[0] + c[1] + c[2] + c[3], c[0], c[1], c[2], c[3]);
        for (std::size_t r = queue->recent.size(); r-- > 0;) {  // oldest of the newest first
            const unsigned i = queue->recent[r];
            if (printed[i]) continue;
            printed[i] = true;
            ++recent_shown;
            dred_report_node(i, nodes[i], out, limits, journal, later[i]);
        }
    }
    const unsigned total = static_cast<unsigned>(nodes.size()) + beyond;
    out.summary("x2w-d3d12-dred breadcrumbs: %u nodes, %u unfinished shown, %u unfinished skipped, %u recent shown, "
                "%u skipped, %u lines skipped",
                total, unfinished_shown, unfinished_skipped, recent_shown, total - unfinished_shown - recent_shown,
                out.skipped() - skipped_before);
}

template<class Sink>
void dred_report_allocations(const char* kind, const D3D12_DRED_ALLOCATION_NODE1* node, DredWriter<Sink>& out,
                             const DredLimits& limits, unsigned& shown, unsigned& rest)
{
    shown = rest = 0;
    for (; node; node = node->pNext) {
        if (shown == limits.nodes) {
            rest = dred_count_rest(node);
            return;
        }
        ++shown;
        char name[128];
        dred_name(node->ObjectNameA, node->ObjectNameW, node->pObject, name, sizeof(name));
        const char* type = dred_allocation_name(node->AllocationType);
        char number[16];
        if (!type) {
            std::snprintf(number, sizeof(number), "type%d", static_cast<int>(node->AllocationType));
            type = number;
        }
        out.line("x2w-d3d12-dred %s allocation %s type=%s", kind, name, type);
    }
}

template<class Sink>
void dred_report_page_fault(const D3D12_DRED_PAGE_FAULT_OUTPUT1* output, DredWriter<Sink>& out,
                            const DredLimits& limits)
{
    if (!output) {
        out.summary("x2w-d3d12-dred page fault: none");
        return;
    }
    const unsigned skipped_before = out.skipped();
    out.line("x2w-d3d12-dred page fault va=0x%016llx", static_cast<unsigned long long>(output->PageFaultVA));
    unsigned existing = 0, existing_rest = 0, freed = 0, freed_rest = 0;
    dred_report_allocations("existing", output->pHeadExistingAllocationNode, out, limits, existing, existing_rest);
    dred_report_allocations("freed", output->pHeadRecentFreedAllocationNode, out, limits, freed, freed_rest);
    out.summary("x2w-d3d12-dred allocations: existing %u shown, %u skipped, freed %u shown, %u skipped, %u lines skipped",
                existing, existing_rest, freed, freed_rest, out.skipped() - skipped_before);
}

// Returns the number of lines passed to sink(const char*). A null output prints its "none" line.
template<class Sink>
unsigned dred_report(const D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1* breadcrumbs, const D3D12_DRED_PAGE_FAULT_OUTPUT1* fault,
                     Sink&& sink, const DredLimits& limits = DredLimits{},
                     const DredMarkerJournal& journal = DredMarkerJournal{})
{
    DredWriter<Sink> out(sink, limits.lines);
    dred_report_breadcrumbs(breadcrumbs, out, limits, journal);
    dred_report_page_fault(fault, out, limits);
    return out.emitted();
}

}  // namespace x2w_startup
