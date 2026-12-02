"""python symprof.py runs/prof.txt target/diag/victory.exe [thread-name-filter]
Symbolizes VICTORY_PROFILE output (module+rva frames) via dbghelp and prints, for the hottest threads,
top self-frames and top inclusive functions."""
import sys, re, ctypes, collections
from ctypes import wintypes as W

prof, exe = sys.argv[1], sys.argv[2]
filt = sys.argv[3] if len(sys.argv) > 3 else ""
dbg = ctypes.WinDLL("dbghelp")
dbg.SymInitialize.argtypes = [W.HANDLE, W.LPCSTR, W.BOOL]
dbg.SymInitialize.argtypes = [W.HANDLE, W.LPCSTR, W.BOOL]
dbg.SymLoadModuleEx.restype = ctypes.c_uint64
dbg.SymLoadModuleEx.argtypes = [W.HANDLE, W.HANDLE, W.LPCSTR, W.LPCSTR, ctypes.c_uint64, W.DWORD, ctypes.c_void_p, W.DWORD]
dbg.SymFromAddr.argtypes = [W.HANDLE, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
dbg.SymSetOptions(0x2 | 0x4)  # UNDNAME | DEFERRED | NO_PROMPT... (undecorate)
h = ctypes.c_void_p(0x1234)
dbg.SymInitialize(h, None, False)
BASE = 0x10000000
base = dbg.SymLoadModuleEx(h, None, exe.encode(), None, BASE, 0x4000000, None, 0)

class SYM(ctypes.Structure):
    _fields_ = [("SizeOfStruct", W.ULONG), ("TypeIndex", W.ULONG), ("Reserved", ctypes.c_uint64 * 2), ("Index", W.ULONG),
                ("Size", W.ULONG), ("ModBase", ctypes.c_uint64), ("Flags", W.ULONG), ("Value", ctypes.c_uint64),
                ("Address", ctypes.c_uint64), ("Register", W.ULONG), ("Scope", W.ULONG), ("Tag", W.ULONG),
                ("NameLen", W.ULONG), ("MaxNameLen", W.ULONG), ("Name", ctypes.c_char * 512)]

cache = {}
def sym(frame):
    if frame in cache:
        return cache[frame]
    m = re.match(r"(.+)\+(?:0x)?([0-9a-fA-F]+)$", frame)
    out = frame
    if m and ("victory" in m.group(1).lower()):
        rva = int(m.group(2), 16)
        s = SYM(); s.SizeOfStruct = ctypes.sizeof(SYM) - 512 + 0; s.SizeOfStruct = 88; s.MaxNameLen = 512
        d = ctypes.c_uint64(0)
        if dbg.SymFromAddr(h, base + rva, ctypes.byref(d), ctypes.byref(s)):
            out = s.Name.decode(errors="replace")
    cache[frame] = out
    return out

threads = {}; stacks = []
for line in open(prof, encoding="utf-8", errors="replace"):
    p = line.rstrip("\n").split(" ", 5)
    if p[0] == "thread":
        threads[p[1]] = (p[3], p[4], p[5] if len(p) > 5 else "")
    elif p[0] == "stack":
        tid, phase, n = p[1], p[2], int(p[3])
        stacks.append((tid, n, p[4].split(";") if len(p) > 4 else []))
by = collections.defaultdict(list)
for tid, n, fr in stacks:
    by[tid].append((n, fr))
order = sorted(by, key=lambda t: -float(threads.get(t, (0,))[0] or 0))[:6]
for tid in order:
    cpu, samples, name = threads.get(tid, ("?", "?", "?"))
    if filt and filt not in name:
        continue
    total = sum(n for n, _ in by[tid])
    print(f"\n=== thread {tid} '{name}' cpu {cpu} ms, {total} samples")
    selfc = collections.Counter(); incl = collections.Counter()
    for n, fr in by[tid]:
        fr = [f for f in fr if f]
        if not fr: continue
        selfc[sym(fr[0])] += n
        for f in set(sym(x) for x in fr):
            incl[f] += n
    print(" -- top self")
    for f, n in selfc.most_common(14):
        print(f"  {100*n/total:5.1f}% {f[:110]}")
    print(" -- top inclusive")
    for f, n in incl.most_common(22):
        print(f"  {100*n/total:5.1f}% {f[:110]}")
