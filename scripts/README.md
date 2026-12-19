# Scripts

Run everything from the repository root.

## Pipeline

| Step | Script |
|---|---|
| 1. Clean and cap the LWDCD2020 wheat images | `normalize_lwdcd.py`, `merge_lwdcd.py` |
| 2. De-duplicate and build leak-free 70/15/15 splits | `leakproof_bootstrap.py` |
| 3. Build the rice-vs-wheat router split | `fix_crop_split.py` (deletes and rebuilds `data/split/crop`) |
| 4. Generate early/mid/late pseudo-labels | `generate_hsv_stage_labels.py` |
| 5. Train | `train_efficientnet.py`, `restart_phase2.py` for extra fine-tuning |
| 6. Evaluate on the test split | `eval_per_class.py` |
| 7. Inspect | `gradcam_demo.py`, `make_gallery.py` |

`training_orchestrator.py` runs the training phases in order; `training_dashboard.py` is a Streamlit front end for it.
`demo_preflight.py` checks a folder of demo images against the running server.

`export_knowledge_base.py` writes the Android app's copy of the treatment knowledge base from
the Python one. Run it after any change to `knowledge/knowledge_base.py`; `--check` fails if the
checked-in copy is stale, which the test suite enforces.

## Other folders

- `smoke/`: manual checks that need trained weights in `models/` and images in `data/`.
- `archive/`: superseded experiments and one-off helpers. Not needed to run the app or reproduce the results.
