"""Check failure diagnostics for hardware adapter selectors in a GPU test executable."""
import argparse
import os
import subprocess
import sys


def check(args, env, allow_missing_factory=False, *, exit_code=4, output="stderr"):
    missing = "x2w-no-such-hardware-adapter"
    for selector, message in (("x" * 128, "XBOX2WINDOWS_ADAPTER is longer than 127 characters"),
                              (missing, f"No D3D12 hardware adapter matches XBOX2WINDOWS_ADAPTER={missing}")):
        run = subprocess.run(args, env=dict(env, XBOX2WINDOWS_ADAPTER=selector), capture_output=True, text=True)
        if allow_missing_factory and selector == missing and run.returncode == 77:
            return 77
        if run.returncode != exit_code or message not in getattr(run, output):
            raise RuntimeError(f"expected exit {exit_code} and {message!r} on {output}, "
                               f"got exit {run.returncode}\n{run.stdout}{run.stderr}")
    print("overlong and unmatched hardware adapter filters rejected")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exit-code", type=int, default=4)
    parser.add_argument("--output", choices=("stdout", "stderr"), default="stderr")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.exit(check(args.command, os.environ, exit_code=args.exit_code, output=args.output))
