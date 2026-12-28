#!/bin/bash
# look.sh : one look at the job running on the Mac, added to history.log. Changes nothing there.
D=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select/mac-check
{ echo "##### $(date '+%F %T')"; timeout 100 ssh -o BatchMode=yes -o ConnectTimeout=10 "${MAC_SSH:?set MAC_SSH to user@host of the Mac}" '/usr/bin/python3 - ' <<'P' || echo "THE MAC DID NOT ANSWER"
import os, subprocess, time
M = os.path.expanduser("~/mummu-test"); J = M + "/jobs"; now = time.time()
def read(p):
    try: return open(p, errors="replace").read()
    except OSError: return ""
def secs(t):
    d, _, t = t.rpartition("-"); s = 0.0
    for x in t.split(":"): s = s * 60 + float(x)
    return s + 86400 * int(d or 0)
def group(g):
    ps = subprocess.run(["ps", "-ww", "-axo", "pid=,pgid=,stat=,time=,command="], capture_output=True, text=True).stdout.splitlines()
    return [x.split(None, 4) for x in ps if x.split(None, 2)[1] == g]
waiting = 0
for j in sorted(os.listdir(J)):
    d = f"{J}/{j}/"
    if not os.path.exists(d + "turn") or os.path.exists(d + "exit"): continue
    state = read(d + "state")
    if state not in ("runs", "paused"): waiting += 1; continue
    g, lane = read(d + "pid"), read(d + "lane"); a = group(g); time.sleep(20); b = group(g); total = lambda r: sum(secs(x[3]) for x in r)
    newest, where = 0, ""
    for top in (f"{M}/work/{lane}", f"{M}/targets", f"{M}/tmp"):
        for r, ds, fs in os.walk(top):
            for f in fs:
                try: t = os.lstat(os.path.join(r, f)).st_mtime
                except OSError: continue
                if t > newest: newest, where = t, os.path.join(r, f)
    log = d + "log"; size = os.path.getsize(log)
    print(f"JOB {j} | {state} | this turn {(now - float(read(d + 'began'))) / 60:.0f} min | processor {total(b):.0f} s in all, {(total(b) - total(a)) / 20:.2f} cores now | log {size} bytes, quiet for {(now - os.path.getmtime(log)) / 60:.0f} min | newest file {(now - newest) / 60:.0f} min old: {where[len(M):]}")
    for x in b: print("  ", x[0], x[2], x[3], x[4][:140].replace("\n", " "))
    print("  command:", read(d + "cmd")[:900].replace("\n", "\n    ")); print("  end of log:", "\n    ".join(read(log).splitlines()[-8:])[:1500])
print("waiting:", waiting)
P
} | tee -a $D/history.log
