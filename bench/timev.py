"""Minimal `/usr/bin/time -v` stand-in: timev.py <out> cmd... (stdout/stderr pass through)."""
import resource, subprocess, sys, time

out, cmd = sys.argv[1], sys.argv[2:]
t = time.monotonic()
rc = subprocess.call(cmd)
wall = time.monotonic() - t
kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
with open(out, "w") as f:
    f.write(f"Maximum resident set size (kbytes): {kb}\nElapsed (wall clock) time: {wall:.3f}\n")
sys.exit(rc)
