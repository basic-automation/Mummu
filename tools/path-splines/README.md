# Path Splines prototype (PyTorch)

The method is described in [`docs/path-splines.md`](../../docs/path-splines.md). These are the research scripts behind
it, as they ran; they are not part of the library.

- `paths.py`: Path Splines itself (paths through the layers, neurons as points, removal by refitting the neighbours'
  entering and leaving angles, kept only within x% of the original curve). `paths.py test` runs the planted check.
- `moe.py`: loads a converted Gemma 3 mixture-of-experts GGUF, collects neuron patterns, makes selections and asks the
  ARC and MMLU questions (`questions2.pt`); `broad.gemma.npy` is the token sample the patterns are taken on.
- `ft.py`: training after removal (back-propagation against the unpruned model). `diag.py`: next-token agreement.
- `angle.py`: the first angle experiment, on per-neuron curves.
- `gemma.py`, `qwen.py`, `span.py`, `loosen.py`: helpers copied from the expert-redundancy research (span.py is the
  older per-neuron method, kept as a reference).
- `*.sh`: the job scripts given to the Mac queue (`gate/mac-run`); `paths.sh <model>` runs Path Splines end to end.
- `answers/`, `log/`: answers and logs of the runs so far.
- `old-per-neuron/`: scripts of the earlier per-neuron work on dense Qwen (reference only).
- `mac-check/`: the half-hourly check for stuck Mac jobs; set `MAC_SSH` to the Mac's `user@host`.

Run with the GGUF Python package on the path (`GGUF_PY` pointing at llama.cpp's `gguf-py`) and PyTorch.
