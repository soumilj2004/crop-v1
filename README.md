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

### The advice layer, in order

`/analyze` returns everything it always returned, plus one additive `advisory` key holding these five steps:

| Step | What it does |
|---|---|
| Confidence gate | Below 60% confidence it refuses to recommend applying anything and asks for a better photograph; between 60% and 80% it shows the plan but asks the farmer to confirm the symptoms first |
| Stage plan | The plan for this disease **and** stage, with each product's registered dose (per hectare, per acre, per 15 L knapsack tank), its resistance group, its pre-harvest interval and a citation |
| Infection risk | Per-disease, over 3 past + 3 forecast days of hourly weather (`recommend/risk_models.py`) |
| Urgency | What the risk and the plan add up to: act now, prepare, monitor, scout, or nothing to spray |
| Spray window | The next hours where wind is 3-15 km/h, Delta T is 2-8 and no rain is due (`recommend/spray_window.py`) |

Every response also carries its source list, a step-by-step decision trace, and a `"heuristic": true` marker on the parts that are engineering choices rather than published figures.

**Infection risk is measured over days, not instants.** A fungus needs the leaf to stay *wet* for a certain number of hours at a temperature it likes, and how many hours depends on how warm it is: rice blast needs about 12 hours of dew at 16 C but only about 8 at 27 C. The old rule - "humidity above 80% and 22-32 C right now" - could not represent that. When only a single current reading is available the risk is capped at moderate and labelled a snapshot, because one reading cannot show how long the leaf was wet.

**Every dose was checked against the Government of India's registration list** (CIB&RC, *Major Uses of Pesticides*). The check found more than missing citations: a dose at about double the registered maximum, products recommended for crop/disease pairs they are not registered for, products not registered in India at all, antibiotics under a prohibition order, and one disease whose weather advice was biologically backwards. See [docs/RECOMMENDER_V2.md](docs/RECOMMENDER_V2.md). Products that failed the check are listed in the code as "do not use" with the reason, and a test fails the build if any of them reappears.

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
- **The treatment advice is not field-validated.** Every dose is now the Indian registration for that crop and disease, with a citation, and the weather thresholds come from published research ([what the check found](docs/RECOMMENDER_V2.md)). But no risk model here has been validated against real disease-incidence records in India, the classifiers' confidence scores are not calibrated, and leaf wetness is estimated from humidity and rain rather than measured. Treat it as decision support: read the product label, and confirm with a local agricultural officer before applying anything.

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
| `recommend/engine.py` | The five advice steps: confidence gate, plan, risk, urgency, spray window |
| `recommend/risk_models.py` | Per-disease infection risk from hours of leaf wetness over several days |
| `recommend/spray_window.py` | When it is sensible to spray: wind, Delta T, rain |
| `knowledge/knowledge_base.py` | Every disease × stage treatment plan (single source of truth) |
| `knowledge/sources.py` | The bibliography every dose and threshold points at |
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
