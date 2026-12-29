"""Merge bench/compete.sh raw runs into one JSON matrix + COMPETE.md.

Rows MERGE into an existing output JSON: a run that covers only some
models or devices (e.g. `compete.sh --cuda x.gguf`) replaces just those
model/device cells and keeps every other cell (with its own sha/date)."""
import json, os, re, statistics, sys

raw, out, md, sha, date, strata, *models = sys.argv[1:]


def jload(p, default):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return default


def time_v(p):
    r = {}
    try:
        for line in open(p):
            if "Maximum resident set size" in line:
                r["peak_rss_mib"] = int(line.split(":")[-1]) / 1024
            if "Elapsed (wall clock)" in line:
                v = line.rsplit(" ", 1)[-1].strip().split(":")
                r["wall_s"] = sum(float(x) * 60 ** i for i, x in enumerate(reversed(v)))
    except FileNotFoundError:
        pass
    return r


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(xs) if xs else None


def llama_row(p):
    rows = jload(p, [])
    r = {}
    for x in rows:
        if x.get("n_gen", 0) == 128 and x.get("n_prompt", 0) == 0:
            r["tg128_tps"] = x["avg_ts"]
        elif x.get("n_gen", 0) == 0:
            r[f"pp{x['n_prompt']}_tps"] = x["avg_ts"]
    return r


METHOD = ("CPU: exclusive cpu-bench lock, taskset -c 0-7 (CCD0, V-cache) with 8 threads for both engines "
          "(llama-bench -t 8); builds pinned to cores 8-15. Cores 0-7 busy % sampled over 1 s before and after "
          "each rep; a rep counts only if the before-sample is <= 15 %. Reps interleave Mummu/llama.cpp; "
          "medians (min-max) over valid reps. GPU: alternated, not isolated.")
# Quality first among equals (the rule of 11 Dec 2026): text by answers
# (questions_pct), search by ranking (rank_top1_pct, rank_mrr); ppl is
# closeness to a reference and stays only as a diagnostic, last.
METRICS = ["tg128_tps", "pp128_tps", "pp512_tps", "pp4096_tps", "ttft128_ms", "ttft512_ms",
           "tg128_forward_tps", "load_s", "cold_load_s", "tune_s", "peak_rss_mib", "vram_mib",
           "questions_pct", "rank_top1_pct", "rank_mrr", "ppl"]
QUALITY = ("questions_pct", "rank_top1_pct", "rank_mrr", "ppl")
prev = jload(out, None)
if prev is None:
    # A new date starts a new JSON: seed it from the newest earlier matrix so models
    # and devices this run did not cover keep their rows (with their own sha/date).
    d = os.path.dirname(out)
    olds = sorted(f for f in os.listdir(d) if re.fullmatch(r"compete-\d{4}-\d{2}-\d{2}\.json", f)
                  and os.path.join(d, f) != out)
    prev = jload(os.path.join(d, olds[-1]), {}) if olds else {}
result = {"sha": sha, "date": date, "method": METHOD, "strata": json.loads(strata) if strata != "null" else None,
          "strata_note": "Strata endpoint not running at bench time; not started (read-only rule)" if strata == "null" else "",
          "models": prev.get("models", {})}
for m in models:
    b = os.path.basename(m.removesuffix(".gguf"))  # text .gguf, or a search-model directory (--rank)
    entry = {}
    for eng in ("mummu", "llama"):
        for dev in ("cpu", "cuda"):
            runs, loads = [], []
            for r in range(1, 10):
                pj = f"{raw}/{b}.{eng}.{dev}.{r}.json"
                if not os.path.exists(pj):
                    continue
                if eng == "mummu":
                    row = jload(pj, {})
                    if isinstance(row.get("ppl"), dict):
                        row["ppl_detail"] = row["ppl"]
                        row["ppl"] = row["ppl"]["ppl"]
                    if isinstance(row.get("questions"), dict):
                        row["questions_detail"] = row["questions"]
                        row["questions_pct"] = row["questions"]["pct"]
                else:
                    row = llama_row(pj)
                    try:
                        row["loadavg"] = open(f"{raw}/{b}.{eng}.{dev}.{r}.load").read().strip()
                    except FileNotFoundError:
                        pass
                    try:
                        lw = float(open(f"{raw}/{b}.{eng}.{dev}.{r}.loadwall").read())
                        row["load_s"] = lw
                    except Exception:
                        pass
                    # TTFT ~ prefill time of the prompt + one decode step.
                    if row.get("pp128_tps") and row.get("tg128_tps"):
                        row["ttft128_ms"] = 1e3 * (128 / row["pp128_tps"] + 1 / row["tg128_tps"])
                    if row.get("pp512_tps") and row.get("tg128_tps"):
                        row["ttft512_ms"] = 1e3 * (512 / row["pp512_tps"] + 1 / row["tg128_tps"])
                for k in ("busy0", "busy1"):
                    try:
                        row[f"bench_ccd_{k}_pct"] = float(open(f"{raw}/{b}.{eng}.{dev}.{r}.{k}").read())
                    except Exception:
                        pass
                if dev == "cpu":
                    if eng == "mummu":
                        try:
                            row["loadavg"] = open(f"{raw}/{b}.{eng}.{dev}.{r}.load").read().strip()
                        except Exception:
                            pass
                    row["valid"] = row.get("bench_ccd_busy0_pct", 100.0) <= 15.0
                tv = time_v(f"{raw}/{b}.{eng}.{dev}.{r}.time")
                if eng == "llama" or not row.get("peak_rss_mib"):
                    row["peak_rss_mib"] = tv.get("peak_rss_mib")
                runs.append(row)
            if not runs:
                continue
            # Round 1 ran on an evicted page cache (cold); warm load = median of the rest.
            # (llama's round-1 load probe runs after its own bench, so it is warm too.)
            cold = runs[0].get("load_s") if eng == "mummu" else None
            ok = [x for x in runs if x.get("valid", True)]
            medians = {k: med([x.get(k) for x in ok]) for k in METRICS if k != "cold_load_s"}
            mins = {k: (min(v) if (v := [x[k] for x in ok if isinstance(x.get(k), (int, float))]) else None) for k in METRICS}
            maxs = {k: (max(v) if (v := [x[k] for x in ok if isinstance(x.get(k), (int, float))]) else None) for k in METRICS}
            if eng == "mummu" and len(ok) > 1:
                medians["load_s"] = med([x.get("load_s") for x in ok[1:]])
            medians["cold_load_s"] = cold
            for k in QUALITY:
                if any(isinstance(x.get(k), (int, float)) for x in runs):
                    medians[k] = med([x.get(k) for x in runs])  # quality: timing validity irrelevant
            entry[f"{eng}-{dev}"] = {"median": medians, "min": mins, "max": maxs, "runs": runs,
                                     "valid_reps": len(ok), "reps": len(runs), "sha": sha, "date": date}
    rf = f"{raw}/{b}.rank.json"
    if os.path.exists(rf):
        rank = jload(rf, {})
        whole = rank.get("whole") or {}
        if isinstance(whole.get("top1_pct"), (int, float)):
            cell = entry.setdefault("mummu-cpu", {"median": {}, "min": {}, "max": {}, "runs": [],
                                                   "valid_reps": 0, "reps": 0, "sha": sha, "date": date})
            cell["median"]["rank_top1_pct"] = whole["top1_pct"]
            cell["median"]["rank_mrr"] = whole.get("mrr")
            cell["rank_detail"] = rank
    pf = f"{raw}/{b}.llama.ppl.out"
    if os.path.exists(pf):
        mm = re.findall(r"Final estimate: PPL = ([0-9.]+)", open(pf).read())
        if mm:
            entry.setdefault("llama-cpu", {"median": {}}).setdefault("median", {})["ppl"] = float(mm[-1])
    for k, v in entry.items():
        old = result["models"].setdefault(b, {}).get(k)
        if k == "llama-cpu" and set(v) == {"median"} and old:
            old["median"]["ppl"] = v["median"]["ppl"]  # ppl-only update keeps the timed row
        elif k == "llama-cpu" and old and "ppl" in old.get("median", {}) and "ppl" not in v.get("median", {}):
            v["median"]["ppl"] = old["median"]["ppl"]; result["models"][b][k] = v
        else:
            result["models"][b][k] = v

json.dump(result, open(out, "w"), indent=1)

HIGHER = {"tg128_tps", "pp128_tps", "pp512_tps", "pp4096_tps"}
lines = [f"# Competitor matrix ({date}, mummu {sha})", "",
         "Generated by `bench/compete.sh` -> `bench/compete-<date>.json`. " + METHOD + " Cells show median "
         "with (min-max) when more than one valid rep. Mummu is auto-tuned exactly as real use "
         "(`auto::tune_graph`). llama.cpp TTFT is derived (pp time + one tg step); llama.cpp load is the wall "
         "time of a 1-token `llama-bench` run (includes process start). Lower is better except tok/s and "
         "the quality rows. Quality is scored by what a person gets (11 Dec 2026): questions_pct is right "
         "answers on the question sets (text), rank_top1_pct / rank_mrr are ranking of the right option "
         "among held-out questions' options and distractors (search, `--rank` models). PPL (wikitext-2 "
         "test first 40 kB, ctx 512, 4 chunks, second half scored; llama.cpp column CPU only) is closeness "
         "to a reference, a diagnostic only.", ""]
if result["strata"] is None:
    lines += ["Strata: endpoint not running at bench time; not started (read-only rule). No Strata column.", ""]
for b, e in result["models"].items():
    cols = [c for c in ("mummu-cpu", "llama-cpu", "mummu-cuda", "llama-cuda") if c in e]
    lines += [f"## {b}", "", "| metric | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k in METRICS:
        def f(v):
            return "-" if v is None else (f"{v:.2f}" if v < 100 else f"{v:.0f}")
        def cell(c):
            v = e[c]["median"].get(k)
            lo, hi = e[c].get("min", {}).get(k), e[c].get("max", {}).get(k)
            if v is None or lo is None or hi is None or lo == hi or k in QUALITY + ("cold_load_s",):
                return f(v)
            return f"{f(v)} ({f(lo)}-{f(hi)})"
        lines.append(f"| {k} | " + " | ".join(cell(c) for c in cols) + " |")
    lines.append("| valid/reps | " + " | ".join(f"{e[c].get('valid_reps', '?')}/{e[c].get('reps', '?')}" for c in cols) + " |")
    lines.append("| CCD0 busy % before (runs) | " + " | ".join(",".join(str(r.get("bench_ccd_busy0_pct", "")) for r in e[c].get("runs", [])) for c in cols) + " |")
    lines.append("| sha / date | " + " | ".join(f"{e[c].get('sha', '?')} {e[c].get('date', '')}" for c in cols) + " |")
    lines.append("| loadavg (runs) | " + " | ".join(",".join(str(r.get("loadavg", "")) for r in e[c].get("runs", [])) for c in cols) + " |")
    lines.append("")
# Hand-written notes below the marker survive regeneration.
MARK = "<!-- end generated: notes below are kept by compete_merge.py -->"
notes = ""
try:
    oldmd = open(md).read()
    if MARK in oldmd:
        notes = oldmd.split(MARK, 1)[1]
except FileNotFoundError:
    pass
open(md, "w").write("\n".join(lines) + "\n" + MARK + notes)
