"""python ab.py TAG exe  name:KEY=VAL,KEY=VAL ...  -> runs each hidden, appends one summary line per run to runs/TAG_summary.txt"""
import os, subprocess, sys
tag, exe = sys.argv[1], sys.argv[2]
for spec in sys.argv[3:]:
    name, _, kv = spec.partition(":")
    args = [a for a in kv.split(";") if a]
    r = subprocess.run(["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp.py"), f"{tag}_{name}", "--exe", exe, *args, "--secs", "200"], capture_output=True, text=True)
    open(os.path.join(os.environ.get("FOXHOUND_RUNS", "runs"), f"{tag}_summary.txt"), "a").write(f"{name} {r.stdout.splitlines()[0] if r.stdout else r.stderr[-200:]}\n")
