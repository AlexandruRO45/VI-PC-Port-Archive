"""X2W_DXIL_MODULE_INVOKE: DxilModule::invoke() declaration merging (src/dxil_module.h).

Builds tests/dxil_module_invoke_probe.cpp against the header with the host C++ compiler ($CXX, else c++,
g++ or clang++) in a temporary directory, and checks:

  1. srv-then-uav: a readonly rawBufferLoad declaration followed by a plain one yields a single
     "nounwind" declaration (the SRV + UAV mix that Windows verification of PR #3515 hit: the direct
     compute path loads a root SRV readonly and a root UAV plain in the same module, and the old
     invoke() threw "inconsistent DXIL declaration" on the second load);
  2. uav-then-srv: the reverse order yields the same single "nounwind" declaration;
  3. bufferLoad: the same mixing for the non-raw intrinsic;
  4. readonly-only and plain-only modules keep their declaration unchanged;
  5. a different signature, a readnone attribute or a different return type still throws
     "inconsistent DXIL declaration", in both orders;
  6. the same intrinsic name with a different opcode shares its declaration (the opcode is a call
     argument, not part of the declaration).

Each enumerated mutation of the widening logic is then applied to a copy of the header in a temporary
directory, the probe is rebuilt against it, and the probe must fail. Without a host C++ compiler the
check exits 77; that is a skip, not a pass.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "dxil_module.h"
PROBE = ROOT / "tests" / "dxil_module_invoke_probe.cpp"

EXPECTED = (
    "srv-then-uav rawBufferLoad ok",
    "uav-then-srv rawBufferLoad ok",
    "srv-then-uav bufferLoad ok",
    "readonly-only stays readonly ok",
    "plain-only stays plain ok",
    "mismatch signature throws ok",
    "mismatch attr readnone throws ok",
    "mismatch return type throws ok",
    "mismatch signature plain-then-readonly throws ok",
    "same name different opcode shares declaration ok",
)

# (name, unique anchor, replacement) — each must make the probe fail.
MUTATIONS = (
    ("drop downgrade: readonly then plain throws",
     'if (ends_with(it->second, readonly_decl) && decl + readonly_attr == it->second)\n                it->second = decl;',
     'if (ends_with(it->second, readonly_decl) && decl + readonly_attr == it->second)\n                throw std::logic_error("inconsistent DXIL declaration");'),
    ("upgrade on keep: plain then readonly ends readonly",
     'else if (ends_with(it->second, plain_attr) && it->second + readonly_attr == decl)\n                ; // keep the existing non-readonly declaration',
     'else if (ends_with(it->second, plain_attr) && it->second + readonly_attr == decl)\n                it->second = decl;'),
    ("widen unconditionally: mismatched signature accepted",
     'if (ends_with(it->second, readonly_decl) && decl + readonly_attr == it->second)',
     'if (true)'),
    ("wrong readonly suffix: legit mixing throws",
     'readonly_decl = " nounwind readonly"',
     'readonly_decl = " nounwind readnone"'),
    ("inverted ends_with: legit mixing throws",
     's.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0',
     's.compare(s.size() - suffix.size(), suffix.size(), suffix) != 0'),
    ("drop downgrade equality: mismatched readonly signature accepted",
     'if (ends_with(it->second, readonly_decl) && decl + readonly_attr == it->second)',
     'if (ends_with(it->second, readonly_decl))'),
    ("drop keep equality: mismatched plain-then-readonly signature accepted",
     'else if (ends_with(it->second, plain_attr) && it->second + readonly_attr == decl)',
     'else if (ends_with(it->second, plain_attr))'),
    ("drop plain branch: plain then readonly throws",
     'else if (ends_with(it->second, plain_attr) && it->second + readonly_attr == decl)\n                ; // keep the existing non-readonly declaration\n            else',
     'else'),
)


def compiler():
    for name in [os.environ.get("CXX"), "c++", "g++", "clang++"]:
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def build(cxx, include_dir, out):
    cmd = [cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-I", str(include_dir), str(PROBE), "-o",
           str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit("probe build failed (%d): %s\n%s" % (done.returncode, " ".join(cmd), done.stderr[-2000:]))


def run(probe):
    done = subprocess.run([str(probe)], capture_output=True, text=True)
    return done.returncode, done.stdout


def main():
    cxx = compiler()
    if not cxx:
        print("skip: no host C++ compiler (CXX, c++, g++, clang++)")
        return 77
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        probe = tmp / "probe"
        build(cxx, ROOT / "src", probe)
        code, out = run(probe)
        lines = [line for line in out.splitlines() if line]
        if code != 0 or lines != list(EXPECTED):
            failures.append("probe on the real header: exit %d, output %r" % (code, out))
        else:
            print("invoke: %d cases ok (srv-then-uav and uav-then-srv merge to one nounwind declaration, "
                  "mismatches still throw)" % len(EXPECTED))

        header_text = HEADER.read_text()
        for name, anchor, replacement in MUTATIONS:
            if header_text.count(anchor) != 1:
                failures.append("mutation anchor not found once: %s" % name)
                continue
            mutated_dir = tmp / "mutated"
            mutated_dir.mkdir(exist_ok=True)
            (mutated_dir / "dxil_module.h").write_text(header_text.replace(anchor, replacement))
            mutant_probe = tmp / "mutant_probe"
            build(cxx, mutated_dir, mutant_probe)
            code, out = run(mutant_probe)
            if code == 0 and " FAIL" not in out:
                failures.append("mutation survived: %s" % name)
            else:
                print("mutation killed: %s" % name)
    if failures:
        raise SystemExit("dxil_module_invoke failures:\n" + "\n".join(failures))
    print("mutation audit: %d/%d killed" % (len(MUTATIONS), len(MUTATIONS)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
