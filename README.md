# CropGuard AI — Disease, Stage and Treatment Prediction for Rice & Wheat

PES University Capstone (PW26_COP_02) · Soumil Jain (PES1UG23CS587) · Soham U (PES1UG23CS584)
Guide: Mr. C. O. Prakash

One leaf photo in → **crop**, **disease**, **severity stage** (early / mid / late), **live weather risk** and a **stage-specific treatment plan** out. No dropdowns, no manual input.

## How it works (the pipeline)

```
photo ─► Crop router ─► Disease model ─► Stage step ─► Weather ─► Recommendation
         (rice/wheat)   (rice: 5 cls,    (rice: HSV     (Open-     (21 disease × stage
                         wheat: 4 cls)    lesion ratio;  Meteo)     plans + weather risk)
                                          wheat: CNN)
```

1. **Crop router**: an EfficientNet-B0 that decides whether the leaf is rice or wheat.
2. **Disease model**: an EfficientNet-B0 for each crop (two-phase transfer learning from ImageNet).
3. **Stage**: the lesion-area ratio is the share of leaf pixels that aren't healthy green (HSV colour rule). Rice maps the ratio to early, mid or late with fixed cut points (0.14 / 0.32). Wheat uses a small CNN trained on stage labels derived from that same ratio.
4. **Weather**: Open-Meteo, with approximate location from the IP address. The last good reading is cached for offline demos.
5. **Recommendation**: rule-based engine (`recommend/engine.py`) plus a knowledge base (`knowledge/knowledge_base.py`). Diseases with no useful in-season spray (Tungro, Loose Smut, Crown & Root Rot) get vector control or seed treatment instead of a spray.

## Results (held-out test splits, leak-free)

| Model | Test accuracy | Macro-F1 | Test images |
|---|---|---|---|
| Rice disease (5 classes) | 95.65% | 95.47% | 965 |
| Wheat disease (4 classes) | 91.04%* | 91.07% | 1,864 |
| Crop router (rice vs wheat) | 98.13%† | – | 534 |
| Wheat stage (early/mid/late) | 64.9% agreement with pseudo-labels (validation; chance 33.3%) | – | 1,615 |

\* For the epoch-39 raw weights. The best-validation checkpoint that the app serves scores 90.67%.
† This sample isn't fully independent of the disease test sets.

**Data hygiene:** every image is MD5-fingerprinted and de-duplicated globally before the 70/15/15 split (seed 42). Hash manifests prove there's zero overlap between train, val and test (`scripts/leakproof_bootstrap.py`).

**Honest limitations:**
- Stage labels are computed from colour (pseudo-labels), not marked by experts.
- A rice stage CNN only reached chance level, so rice uses the transparent HSV rule instead.
- **Treatment doses aren't verified.** They have no cited sources ([audit](docs/SOURCING_AUDIT.md)), and a later check against India's registered-pesticide list found errors. The antibiotic advice and the crown rot advice are fixed, but at least one overstated dose and some unregistered products remain. Don't apply these doses in the field; follow the product label and a local agricultural officer.

## How to run

```bash
pip install -r requirements.txt
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000/static/demo.html
```
Before a demo, run `python -m weather.client --prime` on good Wi-Fi.

`python run.py` (or `run.bat` / `run.sh`) starts the same app in a desktop window.

Trained `.pt` weights and the datasets aren't stored in this repo because of their size. Put the weights in `models/`.

**Tests** need no weights or network:

```bash
python -m pytest
```

## Android app

`android/` is an offline Android version: the same models exported to ONNX and run on the phone, with internet used only for weather. See [android/README.md](android/README.md).

## Repository layout

```
api/         FastAPI server and web pages
inference.py Model loading and prediction
knowledge/   Treatment knowledge base
recommend/   Recommendation engine
weather/     Live weather client with offline cache
scripts/     Data, training and evaluation pipeline
tests/       Unit tests
android/     Offline Android app
docs/        Sourcing audit and archived notes
```

## Code map: where to look when explaining

| File | What it is |
|---|---|
| `api/main.py` | FastAPI server; `POST /analyze` runs the whole pipeline (start here) |
| `inference.py` | Loads models, predicts crop / disease, **HSV stage rule** (`estimate_rice_severity`) |
| `recommend/engine.py` | Weather risk rules and treatment selection |
| `knowledge/knowledge_base.py` | Every disease × stage treatment plan (single source of truth) |
| `weather/client.py` | Live weather and offline cache |
| `scripts/train_efficientnet.py` | Training: transfer learning, two phases, MixUp/CutMix, class weights, EMA |
| `scripts/leakproof_bootstrap.py` | Dedup and leak-free 70/15/15 split |
| `scripts/generate_hsv_stage_labels.py` | Early/mid/late pseudo-labels from lesion ratio terciles |
| `scripts/eval_per_class.py` | Test-set accuracy, per-class F1, confusion matrix |
| `scripts/gradcam_demo.py` | Grad-CAM heatmaps (where the model "looks") |
| `api/static/demo.html` | Live demo page |
| `tests/test_recommend.py` | Unit tests for the recommendation engine |

Every code file starts with a plain-English header block, and the main functions have a comment above them. The pipeline order is in [scripts/README.md](scripts/README.md); superseded experiments are in `scripts/archive/`.

## Acknowledgments
Rice data: Sethy et al. (Mendeley); wheat data: multiple public sources plus LWDCD2020. Weather: Open-Meteo, ip-api.com. Models: PyTorch / torchvision (ImageNet-pretrained EfficientNet-B0).
