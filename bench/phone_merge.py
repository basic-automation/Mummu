#!/usr/bin/env python3
"""Merge bench/phone.sh raw outputs into one results JSON (medians/min/max)."""
import json, re, sys, glob, os, statistics as st
raw, out = sys.argv[1], sys.argv[2]
def temps(p):
    d = {}
    if os.path.exists(p):
        for l in open(p):
            m = re.search(r"mValue=([-\d.]+).*mName=([\w-]+)", l)
            if m: d[m.group(2)] = round(float(m.group(1)), 1)
            m = re.search(r"mWakefulness=(\w+)", l)
            if m: d["screen"] = m.group(1)
    return d
def rt(txt, key):
    m = re.search(key + r": ([\d.]+)", txt); return float(m.group(1)) if m else None
runs = []
for f in sorted(glob.glob(f"{raw}/*.out")):
    tag = os.path.basename(f)[:-4]; model, cs, kind, *rep = tag.rsplit(".", 3) if tag.count(".") >= 3 else (None,)*3
    txt = open(f, errors="replace").read()
    r = {"tag": tag, "model": model, "cores": cs, "kind": kind, "rep": rep[0] if rep else None,
         "pre": temps(f[:-4] + ".pre"), "post": temps(f[:-4] + ".post"),
         "max_rss_mib": (rt(txt, r"Max RSS \(KiB\)") or 0) / 1024, "real_s": rt(txt, r"Real time \(s\)")}
    if kind == "mummu":
        m = re.search(r"COMPETE_JSON (\{.*\})", txt)
        if m: r["m"] = json.loads(m.group(1))
    elif kind in ("llama", "llload"):
        m = re.search(r"(\[\s*\{.*\}\s*\])", txt, re.S)
        if m:
            for t in json.loads(m.group(1)):
                n = f"pp{t['n_prompt']}" if t["n_gen"] == 0 else f"tg{t['n_gen']}"
                r.setdefault("m", {})[n + "_tps"] = t["avg_ts"]
                r["m"]["threads"] = t.get("n_threads")
    elif kind == "llppl":
        m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", txt)
        if m: r["m"] = {"ppl": float(m.group(1)), "ppl_err": float(m.group(2))}
    runs.append(r)
def agg(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return {"median": st.median(v), "min": min(v), "max": max(v), "n": len(v)} if v else None
summary = {}
for model in sorted({r["model"] for r in runs if r["model"]}):
    for cs in ("f0", "ff"):
        rs = [r for r in runs if r["model"] == model and r["cores"] == cs]
        if not rs: continue
        mu = [r for r in rs if r["kind"] == "mummu" and r["rep"] != "0" and "m" in r]
        ll = [r for r in rs if r["kind"] == "llama" and "m" in r]
        lload = [r for r in rs if r["kind"] == "llload"]
        m0 = next((r for r in rs if r["kind"] == "mummu" and r["rep"] == "0"), None)
        s = {"threads_mask": cs, "mummu": {}, "llama": {}}
        for k in ("tg128_tps", "tg128_forward_tps", "pp128_tps", "pp512_tps", "pp4096_tps", "ttft128_ms", "ttft512_ms", "load_s", "tune_s"):
            s["mummu"][k] = agg([r["m"].get(k) for r in mu])
        s["mummu"]["peak_rss_mib"] = agg([r["m"].get("peak_rss_mib") for r in mu])
        for k in ("tg128_tps", "pp128_tps", "pp512_tps", "pp4096_tps"):
            s["llama"][k] = agg([r["m"].get(k) for r in ll])
        s["llama"]["peak_rss_mib"] = agg([r["max_rss_mib"] for r in ll])
        s["llama"]["load_wall_s"] = agg([r["real_s"] for r in lload])
        # TTFT for llama ~ prompt/pp rate (+ one decode step)
        s["llama"]["ttft128_ms_est"] = agg([1e3 * (128 / r["m"]["pp128_tps"] + 1 / r["m"]["tg128_tps"]) for r in ll if "pp128_tps" in r["m"]])
        s["llama"]["ttft512_ms_est"] = agg([1e3 * (512 / r["m"]["pp512_tps"] + 1 / r["m"]["tg128_tps"]) for r in ll if "pp512_tps" in r["m"]])
        if m0 and "m" in m0:
            s["mummu_first_run"] = {k: m0["m"].get(k) for k in ("load_s", "tune_s", "tune_ok", "ppl", "tg128_tps", "pp512_tps", "peak_rss_mib")}
        lp = next((r for r in rs if r["kind"] == "llppl" and "m" in r), None)
        if lp: s["llama_ppl"] = lp["m"]
        s["temps_pre_BIG"] = agg([r["pre"].get("BIG") for r in rs]); s["temps_post_BIG"] = agg([r["post"].get("BIG") for r in rs])
        s["temps_post_skin"] = agg([r["post"].get("VIRTUAL-SKIN-LEGACY") for r in rs])
        s["screen"] = sorted({r["pre"].get("screen") for r in rs if r["pre"].get("screen")})
        summary[f"{model}|{cs}"] = s
json.dump({"summary": summary, "runs": runs}, open(out, "w"), indent=1)
print(json.dumps(summary, indent=1))
