# CropGuard AI — Android app (offline)

Rice and wheat leaf disease, severity stage and stage-specific treatment, computed on the phone.

- Add the model files first. They aren't in git because of their size (about 61 MB). Put `crop.onnx`, `rice.onnx`, `wheat.onnx` and `wheat_stage.onnx` in `app/src/main/assets/models/`.
- Then open this folder in Android Studio and press Run.
- To publish, follow `PLAY_STORE_GUIDE.md`.
- Listing text, privacy policy and store images are in `store/`.

How it works:

1. `ml/OnnxModels.kt` runs the exported models: crop router, rice and wheat disease, and wheat stage.
2. `ml/PilImage.kt` reproduces Pillow's resize, so inputs match training.
3. `ml/RiceSeverity.kt` is the lesion-area stage rule for rice.
4. `knowledge/Recommendation.kt` is the treatment knowledge base plus the weather-risk rules.
5. `data/repository/WeatherRepository.kt` fetches weather from Open-Meteo and keeps a cached fallback.

**Don't publish yet:** the treatment doses in `app/src/main/assets/knowledge_base.json` come from the same unverified knowledge base as the server, and some are known to be wrong. See the limitations in the main README.
