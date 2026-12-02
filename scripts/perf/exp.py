"""Experiment runner: python exp.py NAME [KEY=VAL ...] [--secs 200]
Derives EXP-NAME.cmd from the benchmark .cmd (FOXHOUND_BENCH_CMD) with env overrides, runs hidden, kills, parses crash-bt.log."""
import sys, os, re, subprocess, time, statistics, shutil
GAME = os.environ["FOXHOUND_GAME_DIR"]  # the title's folder: victory.exe and the benchmark .cmd are in it
BENCH = os.environ.get("FOXHOUND_BENCH_CMD", os.path.join(GAME, "PLAY-KEYS.cmd"))  # `set` lines and one `victory.exe run ...` line
RUNS = os.environ.get("FOXHOUND_RUNS", os.path.join(os.getcwd(), "runs"))
os.makedirs(RUNS, exist_ok=True)

def kill():
    for n in ("victory.exe", "victory-diag.exe", "victory-new.exe", "victory-base.exe", "game_scarlett_master.exe"):
        subprocess.run(["taskkill", "/F", "/IM", n], capture_output=True)
    subprocess.run(["powershell", "-NoProfile", "-Command",
        "Get-Process | ? {$_.Name -like 'victory_gpu*'} | Stop-Process -Force"], capture_output=True)

def parse(path):
    pat = re.compile(r"([\d.]+) fps, ([\d.]+) ms/frame \(([\d.]+) preparing: copies ([\d.]+) ms.*?; ([\d.]+) on the GPU; ([\d.]+) copying back.*?\), (\d+) draws/frame")
    rows = []
    for l in open(path, encoding="utf-8", errors="replace"):
        m = pat.search(l)
        if m and int(m.group(7)) > 1500:
            rows.append(tuple(float(x) for x in m.groups()))
    return rows

def main():
    a = sys.argv[1:]
    secs = 200
    exe = "victory.exe"
    high = "--high" in a
    if high: a.remove("--high")
    if "--exe" in a:
        i = a.index("--exe"); exe = a[i+1]; del a[i:i+2]
    if "--secs" in a:
        i = a.index("--secs"); secs = int(a[i+1]); del a[i:i+2]
    if a and a[0] == "--parse":
        rows = parse(a[1])
    else:
        name, ov = a[0], a[1:]
        base = open(BENCH, "rb").read().decode("utf-8", "replace").split("\r\n")
        last = max(i for i, l in enumerate(base) if l.startswith("victory.exe"))
        base[last] = base[last].replace("victory.exe", ("start \"\" /b /wait /high " if high else "") + exe, 1)
        lines = base[:last] + [f"set {o}" for o in ov] + base[last:]
        cmd = os.path.join(GAME, f"EXP-{name}.cmd")
        open(cmd, "wb").write("\r\n".join(lines).encode("utf-8"))
        # never kill a game the user is playing: wait until no instance runs (up to 30 min)
        t0 = time.time()
        while subprocess.run(["tasklist"], capture_output=True).stdout.lower().count(b"victory") and time.time() - t0 < 1800:
            time.sleep(10)
        kill(); time.sleep(2)
        subprocess.Popen(["cmd", "/c", cmd], cwd=GAME, creationflags=0x08000000)
        time.sleep(secs); kill(); time.sleep(3)
        dst = os.path.join(RUNS, name + ".log")
        shutil.copy(os.path.join(GAME, "crash-bt.log"), dst)
        if os.path.exists(cmd): os.remove(cmd)
        rows = parse(dst)
    if not rows:
        print("no gameplay rows"); return
    f = [r[0] for r in rows]; d = [r[6] for r in rows]
    print(f"n={len(f)} median={statistics.median(f):.1f} min={min(f):.1f} max={max(f):.1f} "
          f"avg_draws={statistics.mean(d):.0f} prep={statistics.median(r[2] for r in rows):.1f} "
          f"copies={statistics.median(r[3] for r in rows):.1f} gpu={statistics.median(r[4] for r in rows):.1f} "
          f"back={statistics.median(r[5] for r in rows):.1f}")
    print("fps series:", " ".join(f"{x:.0f}" for x in f))
main()
