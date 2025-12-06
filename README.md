# UniSeg Boundary Toolkit

This fork keeps only the pieces needed to stress-test UniSeg boundary alignment with intentionally stripped-down source files (no comments, docstrings, or error guards). Everything is wired toward running the DP tokenizer hot path and comparing its segmentations against UniSeg-derived boundaries.

## Layout

| Path | Purpose |
| --- | --- |
| `tokenizer_core/` | Minimal DP tokenizer core plus linguistic hooks kept only for boundary rewards. |
| `scripts/compare_tokenizers.py` | Runs the “UniSeg reward” vs “No UniSeg” duel and dumps plots/metrics. |
| `scripts/run_wikiann_boundary_eval.py` | Pulls WikiANN samples, aligns with UniSeg JSONL entries, and reports boundary F1. |
| `scripts/build_uniseg_tree.py` | Flattens UniSeg JSONL files into the light JSON structure consumed by the evaluator. |
| `data/` | Generated UniSeg resources (affix tables, cross-equivalence lists, word segments). |

Everything else from the original project (Optuna harnesses, tests, docs, etc.) has been removed or gutted.

## Quick Start

1. Install the bare dependencies:
   ```bash
   python -m venv .venv
   . .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Generate UniSeg JSONL snapshots if you haven’t already:
   ```bash
   python scripts/build_uniseg_tree.py --uniseg-root path/to/UniSegments-1.0 --output data/uniseg_word_segments
   ```

3. Run the WikiANN sweep to score a single tokenizer configuration:
   ```bash
   python scripts/run_wikiann_boundary_eval.py --uniseg-root data/uniseg_word_segments --output wikiann_metrics.json
   ```

4. Launch the two-way comparison:
   ```bash
   python scripts/compare_tokenizers.py --uniseg-root data/uniseg_word_segments --output-dir runs/compare
   ```

## Notes on the Code Style

- All Python files have comments, docstrings, and defensive `try/except` blocks stripped on purpose.
- Every helper is expected to fail loudly; pass valid inputs or the run will crash.
- Variable names follow the truncated `tok_seg_len` style described during cleanup.

If you need friendlier code, restore an earlier revision instead of building on this one.
