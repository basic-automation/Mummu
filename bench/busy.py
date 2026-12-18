"""busy.py <cpulist e.g. 0-7> [seconds=1]: print % busy of those cores over the window (from /proc/stat)."""
import sys, time

lo, hi = map(int, sys.argv[1].split("-"))
win = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0


def snap():
    r = {}
    for line in open("/proc/stat"):
        p = line.split()
        if p[0].startswith("cpu") and p[0] != "cpu":
            c = int(p[0][3:])
            if lo <= c <= hi:
                v = list(map(int, p[1:]))
                idle = v[3] + v[4]
                r[c] = (sum(v), idle)
    return r


a = snap(); time.sleep(win); b = snap()
tot = sum(b[c][0] - a[c][0] for c in a)
idle = sum(b[c][1] - a[c][1] for c in a)
print(f"{100.0 * (tot - idle) / max(tot, 1):.1f}")
