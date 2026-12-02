#include "direct_compute_cache.h"
#include "native_shader_revision.h"
#include "shader_dxil_compiler.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

using namespace x2w;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point since) {
    return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}
static void check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}
static std::vector<fs::path> requests(const fs::path &input) {
    std::vector<fs::path> markers;
    for (auto &it : fs::directory_iterator(input))
        if (it.path().extension() == ".c67") markers.push_back(it.path());
    std::sort(markers.begin(), markers.end());
    return markers;
}
// --build REQUESTS CACHE LIMIT [JOBS]: the writer with a configurable part limit.
static int build(const fs::path &input, const fs::path &cache, const char *limit, unsigned jobs) {
    auto counts = build_compute_frontend_pack(input, cache, 0, std::stoull(limit), jobs);
    for (const auto &error : counts.errors) std::cerr << "unprepared " << error << '\n';
    std::cout << "prepared=" << counts.prepared << " unsupported=" << counts.unsupported
              << " errors=" << counts.errors.size() << " internal=" << counts.internal << '\n';
    return counts.errors.empty() && counts.internal == 0 ? 0 : 1;
}
static int refusal_code(const fs::path &marker) {
    try {
        translate_compute(read_compute_request(marker), 0, true);
    } catch (const UnsupportedComputeShader &error) {
        if (error.code) {
            std::cout << error.code << '\n';
            return 0;
        }
    }
    return 1;
}
// --same REQUESTS PACK_A PACK_B: every request gets the same lookup result from both packs.
static int same(const fs::path &input, const fs::path &a_file, const fs::path &b_file) {
    const auto a = ComputeFrontendPack::load(a_file, 0), b = ComputeFrontendPack::load(b_file, 0);
    check(a.size() == b.size(), "record counts differ");
    size_t found = 0;
    for (const auto &marker : requests(input)) {
        auto r = read_compute_request(marker);
        NativeComputeShader pa, pb;
        std::string da, db;
        const auto ra = a.lookup(r, 0, pa, da), rb = b.lookup(r, 0, pb, db);
        check(ra == rb && da == db && pa.dxil_ir == pb.dxil_ir && pa.group == pb.group &&
              pa.instruction_count == pb.instruction_count &&
              format_compute_runtime_manifest(pa) == format_compute_runtime_manifest(pb), "lookup results differ");
        found += ra != ComputePackResult::miss;
    }
    check(found == a.size(), "a record has no request");
    std::cout << "same=" << found << '\n';
    return 0;
}
// --old PACK OUT: the single-part PACK rewritten in the prepared-1 layout ([count][records]) under the
// prepared-1 version id of this build, as an unchanged revision would have published it before parts.
static int old_layout(const fs::path &file, const fs::path &out) {
    std::ifstream in(file, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    check(bytes.size() > 128 + 72 && bytes.compare(128, 4, std::string("\1\0\0\0", 4)) == 0, "not a single-part pack");
    std::string version = X2W_NATIVE_SHADER_REVISION "/slot67/cs_6_6/prepared-1";
    version.append(4, '\0');
    const auto payload = bytes.substr(132, 4) + bytes.substr(128 + 72);
    std::ofstream o(out, std::ios::binary);
    o << shader_digest(version) << shader_digest(payload) << payload;
    return o ? 0 : 1;
}
int main(int argc, char **argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "--build" && (argc == 5 || argc == 6))
            return build(argv[2], argv[3], argv[4], argc == 6 ? static_cast<unsigned>(std::stoul(argv[5])) : 1);
        if (mode == "--refusal-code" && argc == 3) return refusal_code(argv[2]);
        if (mode == "--same" && argc == 5) return same(argv[2], argv[3], argv[4]);
        if (mode == "--old" && argc == 4) return old_layout(argv[2], argv[3]);
        if (argc < 3 || argc > 4) return 2;
        const fs::path input = argv[1], file = argv[2];
        const auto markers = requests(input);
        auto start = Clock::now();
        auto pack = ComputeFrontendPack::load(file, 0);
        const auto load_ms = elapsed(start);
        std::ofstream report;
        if (argc == 4) {
            report.open(argv[3]);
            report.exceptions(std::ios::failbit | std::ios::badbit);
            report << "key\tstatus\tcold_ms\tlookup_ms\tir_sha256_or_diagnostic\tmanifest_sha256\n";
        }
        size_t success = 0, refused = 0, other = 0;
        double live_total = 0, warm_total = 0;
        bool tested_success = false, tested_refused = false;
        for (const auto &marker : markers) {
            auto r = read_compute_request(marker);
            NativeComputeShader warm, cold;
            std::string warm_error, cold_error;
            start = Clock::now();
            const auto hit = pack.lookup(r, 0, warm, warm_error);
            const double warm_ms = elapsed(start);
            start = Clock::now();
            ComputePackResult expected = ComputePackResult::prepared;
            try { cold = translate_compute(r, 0, true); }
            catch (const UnsupportedComputeShader &e) { expected = ComputePackResult::unsupported; cold_error = e.what(); }
            catch (const std::runtime_error &e) { expected = ComputePackResult::miss; cold_error = e.what(); }
            const double live_ms = elapsed(start);
            live_total += live_ms;
            warm_total += warm_ms;
            check(hit == expected, "result class differs from direct frontend");
            const char *status;
            std::string identity, manifest_digest;
            if (hit == ComputePackResult::prepared) {
                auto manifest = format_compute_runtime_manifest(cold);
                check(warm.dxil_ir == cold.dxil_ir && warm.group == cold.group &&
                      warm.instruction_count == cold.instruction_count && format_compute_runtime_manifest(warm) == manifest,
                      "IR, layout or manifest differs");
                status = "prepared";
                identity = shader_digest(cold.dxil_ir);
                if (manifest) manifest_digest = shader_digest(*manifest);
                ++success;
            } else if (hit == ComputePackResult::unsupported) {
                check(warm_error == cold_error, "refusal differs");
                status = "unsupported";
                identity = cold_error;
                ++refused;
            } else {
                status = "other";
                identity = cold_error;
                ++other;
            }
            if ((hit == ComputePackResult::prepared && !tested_success) ||
                (hit == ComputePackResult::unsupported && !tested_refused)) {
                for (auto *part : {&r.code, &r.data, &r.root, &r.description, &r.sa, &r.sb}) {
                    part->push_back(0);
                    check(pack.lookup(r, 0, warm, warm_error) == ComputePackResult::miss, "stale input accepted");
                    part->pop_back();
                }
                check(pack.lookup(r, 4, warm, warm_error) == ComputePackResult::miss, "stale entry accepted");
                if (hit == ComputePackResult::prepared) tested_success = true;
                else tested_refused = true;
            }
            if (report.is_open())
                report << marker.stem().string() << '\t' << status << '\t' << live_ms << '\t' << warm_ms << '\t'
                       << identity << '\t' << manifest_digest << '\n';
        }
        check(tested_success && tested_refused && pack.size() == success + refused, "missing test coverage");
        std::cout << "prepared=" << success << " unsupported=" << refused << " other=" << other
                  << " load_ms=" << load_ms << " cold_ms=" << live_total << " lookup_ms=" << warm_total << '\n';
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
