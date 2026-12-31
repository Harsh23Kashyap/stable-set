# Stable Set

[Inspection desk](https://harsh23kashyap.github.io/stable-set/) · [Results](RESULTS.md) · [Protocol](PROTOCOL.md)

**Does agreement between two approximate searches justify stopping?** In this small attention-search diagnostic, the stopping rule used about twice High search’s native distance work. Only 77/3,072 cases stopped early; 64 of those sets differed from exhaustive native Flat retrieval. A tiny average error improvement does not make this an efficiency win.

The study extends the practical approximate-oracle question in *Attention via Black-Box Vector Search* (Zharkov, Singal, Padaki and Andoni, [arXiv2610.10135v2](https://arxiv.org/abs/2610.10135v2)). The paper already evaluates approximate FAISS search. This project adds a prospectively specified stability stopping rule, charges every deciding search and includes a single matched-width control. It does not reproduce the authors’ benchmark or extend their theorem.

## Use the application

Inspect actual returned sets, replay the search stages, compare all ten recorded controls and choose a saved operating point under error/work limits. Export the exact case, native call records and local review notes. The site replays saved outputs; it performs no live model inference. A per-case recommendation is not a validated deployment threshold.

```sh
python3 -m http.server 4581 --directory website
```

Open http://localhost:4581. The static site has no third-party runtime scripts, fonts, analytics or network API calls. Case data loads on demand; the largest context bundle is below 471 KB. Notes and theme preference stay in browser storage.

## Validate saved science

Python 3.12 and NumPy 2.2.6 suffice for independent reconstruction of saved outcomes. Run the checker in a temporary copy so it cannot rewrite a sealed report:

```sh
python3 -m venv .venv
.venv/bin/pip install numpy==2.2.6
check_dir=$(mktemp -d)
cp -R analysis inputs results "$check_dir/"
(cd "$check_dir" && /absolute/path/to/stable-set/.venv/bin/python analysis/check_study.py)
.venv/bin/python verify_release.py
node --check website/app.js
```

The independent checker reconstructs all 30,720 vectors from native activations and saved labels, causal partitions, thresholds, routing and work composition. It does not independently profile hardware counters. `verify_release.py` checks every scientific seal, all 3,072 application projections, mathematical key ranks and 12,288 native call records.

For a fresh native search run, install `requirements.txt`, then run `analysis/fresh_run.py` in a new copy where `results/fresh` does not exist. Never import Torch and FAISS into the same process on the recorded Mac environment; the failed combined import is preserved. The completed original fresh run was byte-identical across records, calls, contexts, builds and completion marker; see `REPRODUCTION.json`. Platform-specific native index differences would need separate reporting.

The saved activation extraction is already included. `analysis/prepare_inputs.py` is the sealed original extraction script and expects the recorded sibling `raaz-dwivedi` public-book source layout; it is not a standalone downloader. Model weights are intentionally excluded. `sources/model-acquisition.json` pins all eight public checkpoint files at Qwen revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. The portable wrapper has also completed a fresh CPU extraction with every native array element matching. See `INPUT_REPRODUCTION.md` for provenance and setup. Do not present a saved-activation replay as fresh model inference.

## Evidence map

- `PROTOCOL.md`: original registration and prospective numeric-conditioning amendment.
- `inputs/`: native activation arrays, frozen uniforms and cohort. All 32 native-to-manual parity checks had exactly 0 difference.
- `results/first/`: completed unscaled run whose independent precision check failed; retained unchanged.
- `results/unit-radius/`: amended, independently checked run and registered eight-document bootstrap.
- `failures/`: environment and initial checker failure records.
- `EVIDENCE_SEAL.json`: original scientific byte seals. Website work does not rewrite these files.
- `PAPER_READ_COVERAGE.json`, `READING_NOTES.md`: full paper reading and bounded implementation scope.
- `UI_REVIEW.md`: tested presentation paths and remaining manual audit gaps.

Eight public-book passages, one small checkpoint, short contexts and one HNSW setup limit generalization. No downstream task gain, safety certificate or measured speedup is claimed. Priority-sampling error and approximate-search error remain distinct; the paper’s unbiased sums do not automatically make the normalized ratio unbiased.
