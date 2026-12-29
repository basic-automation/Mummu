"""Stub-session test for compete_merge.py: the nightly table shows questions
for text and ranking for search, perplexity only as a diagnostic.

Run: python3 bench/compete_merge_test.py
"""
import json, os, subprocess, sys, tempfile

here = os.path.dirname(os.path.abspath(__file__))
with tempfile.TemporaryDirectory() as raw, tempfile.TemporaryDirectory() as outdir:
    # One text model, round 1 with questions + ppl diagnostic.
    row = {"tg128_tps": 30.0, "load_s": 0.1, "bench_ccd_busy0_pct": 1.0,
           "questions": {"file": "q.json", "right": 41, "n": 50, "pct": 82.0,
                         "sets": {"arc": {"right": 41, "n": 50}}, "seconds": 12.0},
           "ppl": {"file": "wt", "ppl": 10.0, "nll": 2.3, "scored": 1000}}
    json.dump(row, open(f"{raw}/texty.mummu.cpu.1.json", "w"))
    # One search model judged by ranking.
    json.dump({"model": "searchy", "kind": "Embedder", "candidates": 24,
               "whole": {"top1_pct": 75.0, "mrr": 0.81, "n": 200}, "converted": None},
              open(f"{raw}/searchy.rank.json", "w"))
    out, md = f"{outdir}/compete-2026-12-29.json", f"{outdir}/COMPETE.md"
    subprocess.run([sys.executable, f"{here}/compete_merge.py", raw, out, md,
                    "abc1234", "2026-12-29", "null", "texty.gguf", "searchy"],
                   check=True, capture_output=True, text=True)
    table = open(md).read()
    result = json.load(open(out))

    assert "| questions_pct | 82.00 |" in table, table
    assert "| rank_top1_pct | 75.00 |" in table, table
    assert "| rank_mrr | 0.81 |" in table, table
    assert "| ppl | 10.00 |" in table, table
    # Quality rows come before the perplexity diagnostic.
    assert table.index("questions_pct") < table.index("| ppl |"), table
    assert "diagnostic only" in table and "what a person gets" in table, table
    # Details survive into the JSON matrix.
    assert result["models"]["texty"]["mummu-cpu"]["runs"][0]["questions_detail"]["right"] == 41
    assert result["models"]["searchy"]["mummu-cpu"]["rank_detail"]["whole"]["n"] == 200
print("compete_merge_test: ok")
