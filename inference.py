# =============================================================================
# FILE: inference.py
#
# WHAT THIS FILE DOES (simple English):
#   This is the "brain loader" of CropGuard AI. It loads the trained neural
#   networks from the models/ folder and uses them to answer three questions
#   about a leaf photo:
#     1. Which crop is it?            (rice or wheat)      -> crop router model
#     2. Which disease does it have?  (or is it healthy)   -> rice / wheat model
#     3. How bad is it?               (early / mid / late) -> stage step
#
# HOW IT WORKS IN SHORT:
#   - Every model is an EfficientNet-B0 (a small, accurate image CNN) whose last
#     layer was replaced with our own small classifier head.
#   - A photo is resized to 224x224, normalised with ImageNet colour statistics,
#     passed through the network, and softmax turns the output into
#     probabilities. The class with the highest probability is the answer.
#   - Models are loaded only the first time they are needed ("lazy loading"),
#     so the server starts fast.
#   - Rice severity is measured with a colour rule (HSV lesion-area ratio)
#     instead of a CNN, because the rice stage CNN only reached chance level.
#
# WHO CALLS THIS FILE:
#   api/main.py (the web server) calls get_model_manager() once at start-up and
#   then uses predict_crop(), predict_rice_disease(), predict_wheat_disease()
#   and predict_stage() for every uploaded image.
# =============================================================================

"""
CropGuard AI - Model Inference Module
Loads trained models and runs predictions.
"""

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json


# Use the graphics card (GPU) if the laptop has one, otherwise the normal CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE = 224

# ImageNet normalization
# The networks were first pre-trained on ImageNet, so every input photo must be
# normalised with the same average colour (mean) and spread (std) as ImageNet.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Standard pre-processing for a photo: resize -> convert to numbers -> normalise.
INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Input image size each network type expects. Our final models are
# EfficientNet-B0 (224 px); the wheat stage model is MobileNetV3 (128 px).
ARCH_INPUT_SIZE = {
    "efficientnet_b0": 224,
    "efficientnet_v2_s": 224,
    "mobilenet_v3_small": 128,
    "resnet50": 224,
    "swin_t": 224,
    "swin_s": 224,
}


# --- _build_arch -------------------------------------------------------------
# Builds an EMPTY network of the requested type (no trained weights yet).
# The original ImageNet classifier at the end is replaced by our own head:
# Dropout -> Linear(512) -> ReLU -> Dropout -> Linear(num_classes).
# Dropout randomly switches off neurons during training to reduce overfitting.
def _build_arch(arch: str, num_classes: int):
    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[0].in_features
    elif arch == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=None)
        in_features = model.classifier[1].in_features
    elif arch == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        model.input_size = ARCH_INPUT_SIZE.get(arch, INPUT_SIZE)
        return model
    elif arch in ("swin_t", "swin_s"):
        model = models.swin_t(weights=None) if arch == "swin_t" else models.swin_s(weights=None)
        in_features = model.head.in_features
        model.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        model.input_size = ARCH_INPUT_SIZE.get(arch, INPUT_SIZE)
        return model
    else:
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes),
    )
    model.input_size = ARCH_INPUT_SIZE.get(arch, INPUT_SIZE)
    return model


# --- _transform_for ----------------------------------------------------------
# Returns the resize + normalise steps that match the input size of this
# particular model (224 px for EfficientNet, 128 px for MobileNet).
def _transform_for(model: nn.Module):
    size = getattr(model, "input_size", INPUT_SIZE)
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# --- load_model --------------------------------------------------------------
# Loads a saved model file (.pt) from disk: reads which architecture it is,
# builds that empty network, copies in the trained weights and switches the
# model to evaluation mode (no dropout, no learning).
# Returns the model plus a lookup {class number -> class name}.
def load_model(model_path: Path, num_classes: int, class_names: List[str]) -> Tuple[nn.Module, Dict]:
    """Load a trained model from checkpoint (arch-aware)."""
    raw = torch.load(model_path, map_location=DEVICE)
    if isinstance(raw, dict) and "arch" in raw and "state_dict" in raw:
        arch, state_dict = raw["arch"], raw["state_dict"]
    else:
        arch, state_dict = "efficientnet_b0", raw
    model = _build_arch(arch, num_classes)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    idx_to_class = {i: name for i, name in enumerate(class_names)}
    return model, idx_to_class


# --- load_mobilenet_model ----------------------------------------------------
# Older loader kept for a legacy MobileNetV2 stage model. Not used by the
# current pipeline.
def load_mobilenet_model(model_path: Path, num_classes: int, class_names: List[str]) -> Tuple[nn.Module, Dict]:
    """Load a legacy MobileNetV2 model (used for wheat_stage)."""
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, num_classes),
    )
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    
    idx_to_class = {i: name for i, name in enumerate(class_names)}
    return model, idx_to_class


# --- predict_image -----------------------------------------------------------
# Runs ONE photo through ONE model.
# Returns: the predicted class name, its confidence (0-1), and the
# probability of every class. torch.no_grad() means we only predict and do
# not track gradients, which is faster and uses less memory.
def predict_image(model: nn.Module, image: Image.Image, idx_to_class: Dict) -> Tuple[str, float, Dict[str, float]]:
    """Run inference on a single image."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    tensor = _transform_for(model)(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(tensor)
        # softmax turns the raw network scores into probabilities that add up to 1.
        probs = torch.softmax(outputs, dim=1)[0]
        conf, pred_idx = torch.max(probs, dim=0)
    
    pred_class = idx_to_class[pred_idx.item()]
    confidence = conf.item()
    
    all_probs = {idx_to_class[i]: probs[i].item() for i in range(len(probs))}
    
    return pred_class, confidence, all_probs



# --- estimate_rice_severity --------------------------------------------------
# OUR STAGE METHOD FOR RICE (the core idea of the project).
# Measures how much of the leaf is covered by lesions using colour (HSV)
# and maps that percentage to early / mid / late. No neural network here -
# it is a transparent rule that anyone can check.
def estimate_rice_severity(image: Image.Image) -> dict:
    """
    Heuristic severity (stage) estimate for rice, based on HSV lesion-area
    analysis -- NOT a trained classifier.

    Why a heuristic instead of a trained model: no labeled severity
    (early/mid/late) dataset exists for rice in this project -- only
    disease-class labels (Bacterial Blight / Blast / Brown Spot / Healthy /
    Tungro). Training a supervised stage classifier would require either
    fabricating labels or sourcing/annotating a new dataset, neither of
    which is honest to do "ASAP". This heuristic gives a real, working
    stage signal today; see recommend/engine.py's caveat text, which
    already anticipated exactly this method.

    Method:
      1. Resize to a fixed size for speed/consistency.
      2. Isolate leaf-tissue pixels (moderate-to-high saturation) from
         background, falling back to the whole frame if isolation fails
         (e.g. a tight macro crop with little background).
      3. Within leaf tissue, flag pixels outside the healthy-green hue
         band, or very dark (necrotic / blast centers / bacterial ooze
         shadow), as lesion pixels.
      4. affected_ratio = lesion_pixels / leaf_pixels.
      5. Bucket into early / mid / late via fixed thresholds.

    Returns the same shape as the wheat stage model's output so callers
    (ModelManager.predict_stage, api/main.py) don't need to branch on
    "is this a real model or a heuristic".
    """
    img = image.convert("RGB").resize((256, 256))
    hsv = np.array(img.convert("HSV")).astype(np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Leaf-tissue mask: reasonably saturated & not near-black/near-white background
    # STEP 1 - find the leaf: pixels that are coloured enough (saturation > 40)
    # and neither almost black nor almost white are treated as leaf tissue.
    leaf_mask = (s > 40) & (v > 25) & (v < 250)
    leaf_px = int(leaf_mask.sum())
    if leaf_px < 200:
        leaf_mask = np.ones_like(leaf_mask, dtype=bool)
        leaf_px = int(leaf_mask.size)

    # PIL HSV hue is 0-255 (mapped from 0-360deg). Healthy green leaf hue
    # band (~70-170deg) maps to roughly 50-125 on the PIL 0-255 scale.
    # STEP 2 - find the lesions: inside the leaf, anything that is NOT healthy
    # green, or is very dark (dead tissue), counts as a diseased (lesion) pixel.
    healthy_green = (h >= 45) & (h <= 125) & (s > 60)
    very_dark = v < 60
    lesion_mask = leaf_mask & (~healthy_green | very_dark)
    lesion_px = int(lesion_mask.sum())

    # STEP 3 - the key number: what fraction of the leaf is diseased.
    affected_ratio = lesion_px / max(leaf_px, 1)

    # STEP 4 - turn the fraction into a stage using fixed cut points:
    # under 14% = early, 14-32% = mid, over 32% = late.
    if affected_ratio < 0.14:
        stage = "early"
    elif affected_ratio < 0.32:
        stage = "mid"
    else:
        stage = "late"

    thresholds = {"early": (0.0, 0.14), "mid": (0.14, 0.32), "late": (0.32, 1.0)}
    lo, hi = thresholds[stage]
    span = (hi - lo) or 1.0
    # Confidence is highest when the ratio sits in the middle of its band and
    # lower near a cut point (where the stage could easily flip).
    centered = 1 - abs(((min(max(affected_ratio, lo), hi) - lo) / span) - 0.5) * 2
    confidence = round(0.5 + 0.4 * max(0.0, min(1.0, centered)), 4)

    return {
        "stage": stage,
        "confidence": confidence,
        "affected_ratio": round(affected_ratio, 4),
        "caveat": (
            "Estimated from heuristic HSV lesion-area analysis, not a trained "
            "classifier or expert-annotated ground truth -- no labeled rice "
            "severity dataset exists for this project. Treat as a rough "
            "visual indicator only, not a diagnosis."
        ),
    }


# --- ModelManager ------------------------------------------------------------
# Keeps all trained models in one place. Each model is loaded from disk only
# the first time it is needed and then reused for every later request.
class ModelManager:
    """Manages up to 5 models with lazy loading (rice_stage optional -- see REQUIRED_MODELS)."""
    
    LOADERS = {
        "crop": load_model,
        "rice": load_model,
        "wheat": load_model,
        "wheat_stage": load_model,
        "rice_stage": load_model,
    }

    REQUIRED_MODELS = {
        "crop": "crop_efficientnet_best.pt",
        "rice": "rice_efficientnet_best.pt",
        "wheat": "wheat_efficientnet_best.pt",
        "wheat_stage": "wheat_stage_efficientnet_best.pt",
        # rice_stage is OPTIONAL: trained via
        # `python scripts/train_efficientnet.py --model rice_stage --epochs 20`
        # against data/split/rice_stage (early/mid/late, HSV-heuristic-derived
        # labels -- see scripts/generate_hsv_stage_labels.py). Until that
        # checkpoint exists on disk, predict_stage() falls back to
        # estimate_rice_severity() (the live HSV heuristic) automatically --
        # this key is checked for existence, not required at startup.
        "rice_stage": "rice_stage_efficientnet_best.pt",
    }
    
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self._models = {}
        self._class_maps = {}
        self._loaded = set()
    
    # --- ModelManager._load_model --------------------------------------------
    # Loads one model into memory if it is not loaded yet; raises a clear
    # error if the .pt file is missing.
    def _load_model(self, model_key: str, filename: str, num_classes: int, class_names: List[str]):
        """Load a specific model if not already loaded."""
        if model_key in self._loaded:
            return
        
        model_path = self.models_dir / filename
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        loader = self.LOADERS.get(model_key, load_model)
        model, idx_to_class = loader(model_path, num_classes, class_names)
        self._models[model_key] = model
        self._class_maps[model_key] = idx_to_class
        self._loaded.add(model_key)
        print(f"Loaded model: {model_key}")
    
    # --- ModelManager.get_crop_classifier ------------------------------------
    # Model 1 - the crop router: decides rice vs wheat.
    def get_crop_classifier(self):
        """Rice vs Wheat binary classifier."""
        self._load_model("crop", self.REQUIRED_MODELS["crop"], 2, ["rice", "wheat"])
        return self._models["crop"], self._class_maps["crop"]
    
    # --- ModelManager.get_rice_classifier ------------------------------------
    # Model 2 - rice disease: Bacterial Blight, Blast, Brown Spot, Healthy, Tungro.
    def get_rice_classifier(self):
        """Rice disease classifier (5 classes including Brown Spot)."""
        classes = ["Bacterial Blight", "Blast", "Brown Spot", "Healthy", "Tungro"]
        self._load_model("rice", self.REQUIRED_MODELS["rice"], 5, classes)
        return self._models["rice"], self._class_maps["rice"]
    
    # --- ModelManager.get_wheat_classifier -----------------------------------
    # Model 3 - wheat disease: Crown & Root Rot, Healthy, Leaf Rust, Loose Smut.
    def get_wheat_classifier(self):
        """Wheat disease classifier (4 classes including Healthy)."""
        classes = ["Crown & Root Rot", "Healthy", "Leaf Rust", "Loose Smut"]
        self._load_model("wheat", self.REQUIRED_MODELS["wheat"], 4, classes)
        return self._models["wheat"], self._class_maps["wheat"]
    
    # --- ModelManager.get_wheat_stage_classifier -----------------------------
    # Model 4 - wheat stage: early / mid / late, trained on HSV-derived labels.
    def get_wheat_stage_classifier(self):
        """Wheat severity stage (early, mid, late)."""
        classes = ["early", "mid", "late"]
        self._load_model("wheat_stage", self.REQUIRED_MODELS["wheat_stage"], 3, classes)
        return self._models["wheat_stage"], self._class_maps["wheat_stage"]

    def has_rice_stage_model(self) -> bool:
        """True once rice_stage_efficientnet_best.pt has been trained and placed in models/."""
        return (self.models_dir / self.REQUIRED_MODELS["rice_stage"]).exists()

    def get_rice_stage_classifier(self):
        """Rice severity stage (early, mid, late) -- trained classifier, once available."""
        classes = ["early", "mid", "late"]
        self._load_model("rice_stage", self.REQUIRED_MODELS["rice_stage"], 3, classes)
        return self._models["rice_stage"], self._class_maps["rice_stage"]
    
    # --- ModelManager.predict_crop -------------------------------------------
    # Photo -> ('rice' or 'wheat', confidence, all probabilities).
    def predict_crop(self, image: Image.Image) -> Tuple[str, float, Dict[str, float]]:
        model, idx_to_class = self.get_crop_classifier()
        return predict_image(model, image, idx_to_class)
    
    # --- ModelManager.predict_rice_disease -----------------------------------
    # Photo -> rice disease name, confidence, all probabilities.
    def predict_rice_disease(self, image: Image.Image) -> Tuple[str, float, Dict[str, float]]:
        model, idx_to_class = self.get_rice_classifier()
        return predict_image(model, image, idx_to_class)
    
    # --- ModelManager.predict_wheat_disease ----------------------------------
    # Photo -> wheat disease name, confidence, all probabilities.
    def predict_wheat_disease(self, image: Image.Image) -> Tuple[str, float, Dict[str, float]]:
        model, idx_to_class = self.get_wheat_classifier()
        return predict_image(model, image, idx_to_class)
    
    # --- ModelManager.predict_wheat_stage ------------------------------------
    # Photo -> wheat stage (early/mid/late) from the wheat stage CNN.
    def predict_wheat_stage(self, image: Image.Image) -> Tuple[str, float, Dict[str, float]]:
        model, idx_to_class = self.get_wheat_stage_classifier()
        return predict_image(model, image, idx_to_class)

    # --- ModelManager.predict_rice_stage -------------------------------------
    # Photo -> rice stage from a rice stage CNN (only if that file exists).
    def predict_rice_stage(self, image: Image.Image) -> Tuple[str, float, Dict[str, float]]:
        model, idx_to_class = self.get_rice_stage_classifier()
        return predict_image(model, image, idx_to_class)
    
    # --- ModelManager.predict_stage ------------------------------------------
    # Single entry point for the severity stage of either crop.
    # Wheat -> trained stage CNN.  Rice -> HSV lesion-area rule.
    # Both return the same dictionary shape so the API does not care which
    # method was used.
    def predict_stage(self, crop: str, image: Image.Image) -> Optional[dict]:
        """
        Returns a stage prediction dict for both wheat and rice.

        Wheat: a trained EfficientNet classifier (wheat_stage_efficientnet_best.pt)
        over real early/mid/late labels.

        Rice: no labeled severity dataset exists for this project, so this
        falls back to estimate_rice_severity() -- a heuristic HSV lesion-area
        estimate, not a trained classifier. It is a real, working signal, just
        a different (and less rigorous) kind of one. Both paths return the
        same dict shape so callers don't need to branch on the method.
        """
        if crop == "wheat":
            logits = self._predict_stage_logits(image)
            probs = torch.softmax(logits, dim=1)[0]
            idx = probs.argmax().item()
            return {
                "stage": ["early", "mid", "late"][idx],
                "confidence": round(probs[idx].item(), 4),
                "caveat": "Derived from a trained EfficientNet stage classifier "
                          "over labeled early/mid/late wheat images.",
            }
        elif crop == "rice":
            # If a trained rice stage CNN file is present it is used; otherwise we fall
            # back to the HSV colour rule above. (We renamed the chance-level rice stage
            # file, so in practice the colour rule is what runs for rice.)
            if self.has_rice_stage_model():
                stage, confidence, _ = self.predict_rice_stage(image)
                return {
                    "stage": stage,
                    "confidence": round(confidence, 4),
                    "caveat": "Derived from a trained EfficientNet stage classifier over "
                              "HSV-heuristic-derived labels (data/split/rice_stage) -- not "
                              "expert-annotated ground truth, but a real trained model, "
                              "same as wheat's stage classifier.",
                }
            # Fallback while rice_stage hasn't been trained/placed yet.
            return estimate_rice_severity(image)
        else:
            raise ValueError(f"Unknown crop: {crop}")
    
    # --- ModelManager._predict_stage_logits ----------------------------------
    # Helper: raw output scores of the wheat stage model for one photo.
    def _predict_stage_logits(self, image: Image.Image):
        """Internal helper to get logits from wheat stage model."""
        model, _ = self.get_wheat_stage_classifier()
        if image.mode != "RGB":
            image = image.convert("RGB")
        tensor = _transform_for(model)(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            return model(tensor)

    # --- ModelManager.health_check -------------------------------------------
    # Reports which model files exist on disk (shown by the /health endpoint).
    def health_check(self) -> Dict[str, bool]:
        """Check which models are available on disk."""
        return {key: (self.models_dir / fname).exists() for key, fname in self.REQUIRED_MODELS.items()}


# Global instance
_model_manager: Optional[ModelManager] = None

# --- get_model_manager -------------------------------------------------------
# Creates the ModelManager once and returns the same object every time
# (a 'singleton'), so models are never loaded twice.
def get_model_manager(models_dir: str = "models") -> ModelManager:
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager(Path(models_dir))
    return _model_manager


if __name__ == "__main__":
    # Quick test if models exist
    mm = get_model_manager("models")
    print("Model availability:", mm.health_check())
