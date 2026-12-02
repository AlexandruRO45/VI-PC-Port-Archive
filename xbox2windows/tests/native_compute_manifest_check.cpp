// The runtime manifest of a compute program that reads the directly indexed sampler heap (#3076): the heap binding is no
// view register, it becomes one `smpidx <bytes>` line after the static samplers, wherever it sits in the binding list.
// A heap binding the runtime cannot bind keeps the one reason "sampler heap" and publishes nothing.
#include "direct_compute_cache.h"
#include "native_compute_output.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace x2w;
using K = ComputeViewKind;

static int failures = 0;

static ComputeViewBinding view(K kind, unsigned reg, unsigned root, unsigned offset, unsigned bytes = 0) {
    ComputeViewBinding b{};
    b.kind = kind;
    b.root_parameter = root;
    b.byte_offset = offset;
    b.shader_register = reg;
    b.required_bytes = bytes;
    return b;
}

static ComputeViewBinding heap_binding(unsigned bytes) {
    return view(K::heap_sampler, 0, compute_sampler_heap, 0, bytes);
}

// The shape of the sampler heap fixtures: a 2D texture at table byte 0, an output buffer at byte 32, one thread group.
static NativeComputeShader program(std::vector<ComputeViewBinding> bindings) {
    NativeComputeShader p{};
    p.group = {32, 1, 1};
    p.bindings = std::move(bindings);
    return p;
}

static ComputeViewBinding texture() {
    auto b = view(K::texture_srv, 0, 0, 0);
    b.image_dimension = 1;
    return b;
}
static ComputeViewBinding output() { return view(K::raw_buffer_uav, 0, 0, 32); }

static std::string revision_line() { return "native " + std::to_string(native_compute_output_revision) + "\n"; }

static void expect_text(const char *what, const NativeComputeShader &p, const std::string &wanted) {
    std::string reason = "unset";
    const auto manifest = format_compute_runtime_manifest(p, &reason);
    const bool ok = manifest && *manifest == wanted && reason == "unset";
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok)
        std::printf("     wanted: %s\n     got:    %s\n", wanted.c_str(), manifest ? manifest->c_str() : reason.c_str());
    failures += !ok;
}

static void expect_refused(const char *what, const NativeComputeShader &p, const char *reason_wanted) {
    std::string reason = "unset";
    const auto manifest = format_compute_runtime_manifest(p, &reason);
    const bool ok = !manifest && reason == reason_wanted;
    std::printf("%s %s -> \"%s\"\n", ok ? "ok  " : "FAIL", what, reason_wanted);
    if (!ok)
        std::printf("     got: %s\n", manifest ? manifest->c_str() : reason.c_str());
    failures += !ok;
}

int main() {
    const std::string head = "x2w-manifest 2\nstage cs\ngroup 32 1 1\nud 0\n";
    const std::string views = "srv 0 tex2d table 0 0\nuav 0 table 0 32\n";
    const std::string tail = revision_line();

    // The span is the binding's required bytes: 16 * (highest entry + 1).
    expect_text("one heap sampler, entry 67 (1088 bytes)", program({texture(), output(), heap_binding(1088)}),
                head + views + "smpidx 1088\n" + tail);
    expect_text("entries 67 and 68 (1104 bytes)", program({texture(), output(), heap_binding(1104)}),
                head + views + "smpidx 1104\n" + tail);
    // Control: without the binding there is no line (a program that reads no heap is unchanged).
    expect_text("no heap sampler binding, no smpidx line", program({texture(), output()}), head + views + tail);
    // Control: another span gives another number (the line is not a constant).
    expect_text("the lowest span, entry 0 (16 bytes)", program({texture(), output(), heap_binding(16)}),
                head + views + "smpidx 16\n" + tail);
    expect_text("the highest span, entry 2046 (32752 bytes)", program({texture(), output(), heap_binding(16 * 2047)}),
                head + views + "smpidx 32752\n" + tail);

    // The heap binding has shader register 0 and no table: it must not tie with t0 or u0 whatever its place is.
    const std::string wanted = head + views + "smpidx 1088\n" + tail;
    expect_text("heap binding first", program({heap_binding(1088), texture(), output()}), wanted);
    expect_text("heap binding between the views", program({texture(), heap_binding(1088), output()}), wanted);
    expect_text("heap binding last", program({texture(), output(), heap_binding(1088)}), wanted);

    // Static samplers come first, in the order the runtime numbers them, then the heap line.
    {
        auto p = program({heap_binding(1088), texture(), output()});
        p.samplers.push_back({{0x92, 0, 0, 0}, false});
        p.samplers.push_back({{0x92, 0xfff000, 0, 0}, true});
        expect_text("static samplers then smpidx", p,
                    head + views + "smp 0 00000092 00000000 00000000 00000000\n"
                                   "smpl 1 00000092 00fff000 00000000 00000000\n"
                                   "smpidx 1088\n" + tail);
    }

    // A stride source indexes the SRVs after the heap binding left the list: SRV 0 stays the raw vector SRV, whatever
    // the place of the heap binding.
    {
        for (int place = 0; place < 3; ++place) {
            std::vector<ComputeViewBinding> bindings{view(K::raw_vector_srv, 0, 0, 0), output()};
            bindings.insert(bindings.begin() + place, heap_binding(1088));
            auto p = program(std::move(bindings));
            p.constants.push_back({0, 0, 2});
            p.stride_sources = {{0, false}};
            expect_text(place == 0 ? "stride source, heap binding first"
                        : place == 1 ? "stride source, heap binding between" : "stride source, heap binding last", p,
                        "x2w-manifest 2\nstage cs\ngroup 32 1 1\nud 3\nudsrc 0 rootconst 0 0\nudsrc 1 rootconst 0 1\n"
                        "udsrc 2 stride 0\nsrv 0 buf table 0 0\nuav 0 table 0 32\nsmpidx 1088\n" + tail);
        }
    }

    // A heap binding the runtime cannot bind is refused with the reason of every sampler heap before this change.
    expect_refused("two heap sampler bindings", program({texture(), output(), heap_binding(1088), heap_binding(1104)}),
                   "sampler heap");
    {
        auto b = heap_binding(1088);
        b.root_parameter = 0;  // a table parameter, not the sampler heap
        expect_refused("heap sampler with a table root parameter", program({texture(), output(), b}), "sampler heap");
        b.root_parameter = compute_resource_heap;
        expect_refused("heap sampler with the resource heap root", program({texture(), output(), b}), "sampler heap");
    }
    expect_refused("span 0", program({texture(), output(), heap_binding(0)}), "sampler heap");
    expect_refused("span 8 (not whole 16-byte entries)", program({texture(), output(), heap_binding(8)}), "sampler heap");
    expect_refused("span 1090", program({texture(), output(), heap_binding(1090)}), "sampler heap");
    expect_refused("span one entry over the entries below the fallback (32768)",
                   program({texture(), output(), heap_binding(16 * 2047 + 16)}), "sampler heap");
    expect_refused("span 65536", program({texture(), output(), heap_binding(65536)}), "sampler heap");
    {
        auto b = heap_binding(1088);
        b.shader_register = 1;
        expect_refused("heap sampler at register 1", program({texture(), output(), b}), "sampler heap");
        b = heap_binding(1088);
        b.array_count = 2;
        expect_refused("heap sampler with an array count", program({texture(), output(), b}), "sampler heap");
    }
    // A view kind with the sampler heap root parameter is not a sampler heap binding: still refused.
    expect_refused("a texture SRV on the sampler heap root", program({view(K::texture_srv, 0, compute_sampler_heap, 0), output()}),
                   "sampler heap");
    // The resource heap stays refused next to a valid sampler heap binding.
    expect_refused("resource heap view next to a sampler heap binding",
                   program({texture(), output(), heap_binding(1088), view(K::heap_buffer_srv, 1, compute_resource_heap, 0)}),
                   "resource heap view");

    std::printf("%d failures\n", failures);
    return failures ? 1 : 0;
}
