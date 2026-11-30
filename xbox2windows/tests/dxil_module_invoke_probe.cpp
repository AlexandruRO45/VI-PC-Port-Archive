// Host probe for DxilModule::invoke() declaration merging (src/dxil_module.h).
// Built by tests/dxil_module_invoke_check.py with the host C++ compiler.
// Prints one "ok" line per case and exits 0 only when every case passes.
#include "dxil_module.h"

#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace x2w;

DxilModule::Text raw_load(DxilModule &ir, bool readonly) {
    return ir.invoke("%dx.types.ResRet.i32", "rawBufferLoad.i32", 139,
                     {{"%dx.types.Handle", "%h"}, {"i32", "%a"}, {"i32", "undef"}, {"i8", "15"}, {"i32", "4"}},
                     readonly ? "nounwind readonly" : "nounwind");
}

DxilModule::Text buffer_load(DxilModule &ir, bool readonly) {
    return ir.invoke("%dx.types.ResRet.i32", "bufferLoad.i32", 68,
                     {{"%dx.types.Handle", "%h"}, {"i32", "%a"}, {"i32", "undef"}},
                     readonly ? "nounwind readonly" : "nounwind");
}

std::string declaration(const std::string &module, const std::string &name, unsigned &count) {
    const std::string needle = "@dx.op." + name + "(";
    std::string found;
    count = 0;
    size_t at = 0;
    while ((at = module.find("declare ", at)) != std::string::npos) {
        size_t end = module.find('\n', at);
        std::string line = module.substr(at, end - at);
        if (line.find(needle) != std::string::npos) {
            ++count;
            found = line;
        }
        at = end == std::string::npos ? module.size() : end + 1;
    }
    return found;
}

bool ends_with(const std::string &s, const std::string &suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool single_plain(const std::string &module, const std::string &name) {
    unsigned count = 0;
    std::string decl = declaration(module, name, count);
    return count == 1 && ends_with(decl, ") nounwind") && decl.find("readonly") == std::string::npos;
}

bool single_readonly(const std::string &module, const std::string &name) {
    unsigned count = 0;
    std::string decl = declaration(module, name, count);
    return count == 1 && ends_with(decl, ") nounwind readonly");
}

template <typename F> bool throws_inconsistent(F &&f) {
    try {
        f();
    } catch (const std::logic_error &e) {
        return std::string(e.what()) == "inconsistent DXIL declaration";
    } catch (...) {
        return false;
    }
    return false;
}

int failures = 0;
void check(const std::string &name, bool ok) {
    std::cout << name << (ok ? " ok\n" : " FAIL\n");
    if (!ok)
        ++failures;
}
} // namespace

int main() {
    {
        DxilModule ir;
        raw_load(ir, true);
        raw_load(ir, false);
        check("srv-then-uav rawBufferLoad", single_plain(ir.finish_compute(1, 1, 1), "rawBufferLoad.i32"));
    }
    {
        DxilModule ir;
        raw_load(ir, false);
        raw_load(ir, true);
        check("uav-then-srv rawBufferLoad", single_plain(ir.finish_compute(1, 1, 1), "rawBufferLoad.i32"));
    }
    {
        DxilModule ir;
        buffer_load(ir, true);
        buffer_load(ir, false);
        check("srv-then-uav bufferLoad", single_plain(ir.finish_compute(1, 1, 1), "bufferLoad.i32"));
    }
    {
        DxilModule ir;
        raw_load(ir, true);
        check("readonly-only stays readonly", single_readonly(ir.finish_compute(1, 1, 1), "rawBufferLoad.i32"));
    }
    {
        DxilModule ir;
        raw_load(ir, false);
        check("plain-only stays plain", single_plain(ir.finish_compute(1, 1, 1), "rawBufferLoad.i32"));
    }
    check("mismatch signature throws", throws_inconsistent([] {
              DxilModule ir;
              raw_load(ir, true);
              ir.invoke("%dx.types.ResRet.i32", "rawBufferLoad.i32", 139,
                        {{"%dx.types.Handle", "%h"}, {"i32", "%a"}, {"i32", "undef"}, {"i32", "15"}, {"i32", "4"}},
                        "nounwind readonly");
          }));
    check("mismatch attr readnone throws", throws_inconsistent([] {
              DxilModule ir;
              ir.invoke("%dx.types.ResRet.i32", "rawBufferLoad.i32", 139,
                        {{"%dx.types.Handle", "%h"}, {"i32", "%a"}, {"i32", "undef"}, {"i8", "15"}, {"i32", "4"}},
                        "nounwind readnone");
              raw_load(ir, false);
          }));
    check("mismatch return type throws", throws_inconsistent([] {
              DxilModule ir;
              ir.invoke("%dx.types.ResRet.f32", "rawBufferLoad.i32", 139,
                        {{"%dx.types.Handle", "%h"}, {"i32", "%a"}, {"i32", "undef"}, {"i8", "15"}, {"i32", "4"}},
                        "nounwind readonly");
              raw_load(ir, true);
          }));
    check("mismatch signature plain-then-readonly throws", throws_inconsistent([] {
              DxilModule ir;
              raw_load(ir, false);
              ir.invoke("%dx.types.ResRet.i32", "rawBufferLoad.i32", 139,
                        {{"%dx.types.Handle", "%h"}, {"i32", "%a"}, {"i32", "undef"}, {"i32", "15"}, {"i32", "4"}},
                        "nounwind readonly");
          }));
    check("same name different opcode shares declaration", [] {
        // Same name but a different opcode still shares the declaration: the opcode is a call
        // argument, not part of the declaration, so no throw is expected.
        DxilModule ir;
        raw_load(ir, true);
        ir.invoke("%dx.types.ResRet.i32", "rawBufferLoad.i32", 140,
                  {{"%dx.types.Handle", "%h"}, {"i32", "%a"}, {"i32", "undef"}, {"i8", "15"}, {"i32", "4"}},
                  "nounwind readonly");
        return single_readonly(ir.finish_compute(1, 1, 1), "rawBufferLoad.i32");
    }());
    return failures ? 1 : 0;
}
