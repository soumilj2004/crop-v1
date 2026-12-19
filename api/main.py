# =============================================================================
# FILE: api/main.py
#
# WHAT THIS FILE DOES (simple English):
#   This is the web server (backend) of CropGuard AI, built with FastAPI.
#   The browser page sends a leaf photo here, and this file runs the full
#   pipeline and sends back the answer as JSON.
#
# THE MAIN ENDPOINT - POST /analyze  (one photo in, full diagnosis out):
#   1. Crop router decides rice or wheat.
#   2. The matching disease model names the disease (or Healthy).
#   3. If diseased, the stage step estimates early / mid / late.
#   4. Live weather is fetched for the current location.
#   5. The recommendation engine picks the treatment plan for that
#      disease + stage and rates the weather risk.
#
# OTHER ENDPOINTS:
#   /health      which models are available
#   /predict     disease only, when the crop is already known
#   /recommend   treatment from typed-in values (no photo)
#
# Every response carries an additive "advisory" key: the confidence gate, the
# multi-day infection risk, the urgency, the next spray window, the products
# with their registered doses and waiting periods, what must NOT be used, the
# source list and a step-by-step decision trace.
#   /weather     current weather only
#   /model-info  validation accuracy read from the training history files
#   /diseases    list of diseases supported for a crop
#   /static/...  serves the HTML pages (demo.html etc.)
#
# HOW TO RUN:
#   (from the repository root)
#   python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
#   then open http://127.0.0.1:8000/static/demo.html
# =============================================================================

"""
CropGuard AI - FastAPI Backend
Endpoints: /health, /predict, /recommend, /analyze
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from pathlib import Path
import io
import json
from PIL import Image

from inference import get_model_manager, ModelManager
from recommend.engine import get_engine, RecommendationResult, WeatherData
from weather.client import fetch_live_weather, fetch_hourly_series, WeatherClient

# Create the web application object. Every @app.get / @app.post below adds a URL.
app = FastAPI(title="CropGuard AI", version="1.0.0")

# Mount static files (frontend)
frontend_dir = Path(__file__).parent / "static"
frontend_dir.mkdir(exist_ok=True)
# Everything in api/static/ (the HTML pages) is served under /static/.
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

# Global model manager
model_manager: Optional[ModelManager] = None
MODELS_DIR = Path(__file__).parent.parent / "models"


# --- startup_event -----------------------------------------------------------
# Runs once when the server starts: creates the model manager.
@app.on_event("startup")
async def startup_event():
    global model_manager
    model_manager = get_model_manager("models")
    print("Models loaded:", model_manager.health_check())


# --- health_check ------------------------------------------------------------
# GET /health - quick check that the server is up and which models exist.
@app.get("/health")
async def health_check():
    """Liveness + model availability check."""
    if model_manager is None:
        return {"status": "initializing", "models": {}}
    return {
        "status": "ok",
        "models": model_manager.health_check(),
        "device": "cpu"  # simplified for now
    }


# --- PredictRequest ----------------------------------------------------------
# Data shapes (Pydantic models) describe exactly what JSON goes in and out,
# and FastAPI validates it automatically.
class PredictRequest(BaseModel):
    crop: str  # "rice" or "wheat"


class PredictResponse(BaseModel):
    crop: str
    disease: str
    confidence: float
    all_probabilities: Dict[str, float]


# --- predict -----------------------------------------------------------------
# POST /predict - disease prediction when the user already says which crop it is.
@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), crop: str = Form(...)):
    """Predict disease for a known crop."""
    if crop not in ["rice", "wheat"]:
        raise HTTPException(status_code=400, detail="Crop must be 'rice' or 'wheat'")
    
    if model_manager is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    # Read image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    
    if crop == "rice":
        disease, confidence, probs = model_manager.predict_rice_disease(image)
    else:
        disease, confidence, probs = model_manager.predict_wheat_disease(image)
    
    return PredictResponse(
        crop=crop,
        disease=disease,
        confidence=confidence,
        all_probabilities=probs
    )


class RecommendRequest(BaseModel):
    crop: str
    disease: str
    stage: Optional[str] = None
    confidence: float
    temperature_c: Optional[float] = None
    humidity_pct: Optional[float] = None
    rainfall_mm: Optional[float] = None
    wind_kph: Optional[float] = None


class RecommendResponse(BaseModel):
    crop: str
    disease: str
    pathogen: str
    stage: Optional[str]
    confidence: float
    risk_level: str
    risk_reason: str
    treatment: Dict[str, Any]
    weather: Optional[Dict[str, Any]]
    caveats: List[str]
    advisory: Optional[Dict[str, Any]] = None


# --- recommend ---------------------------------------------------------------
# POST /recommend - treatment advice from disease + stage + weather typed in
# by hand (no photo, no model). Useful for testing the knowledge base.
@app.post("/recommend", response_model=RecommendResponse)
async def recommend(req: RecommendRequest):
    """Generate recommendation from disease+stage+weather (no image)."""
    weather = None
    if req.temperature_c is not None:
        weather = WeatherData(
            temperature_c=req.temperature_c,
            humidity_pct=req.humidity_pct,
            rainfall_mm=req.rainfall_mm,
            wind_kph=req.wind_kph or 0
        )
    
    result = get_engine().get_recommendation(
        crop=req.crop,
        disease_class=req.disease,
        stage=req.stage,
        confidence=req.confidence,
        weather=weather
    )
    
    return RecommendResponse(
        crop=result.crop,
        disease=result.disease_name,
        pathogen=result.pathogen,
        stage=result.stage.value if result.stage else None,
        confidence=result.confidence,
        risk_level=result.risk_level.value,
        risk_reason=result.risk_reason,
        treatment={
            "action": result.treatment.action,
            "chemical": result.treatment.chemical,
            "dosage": result.treatment.dosage,
            "timing": result.treatment.timing,
            "cultural": result.treatment.cultural
        },
        weather={
            "temperature_c": weather.temperature_c if weather else None,
            "humidity_pct": weather.humidity_pct if weather else None,
            "rainfall_mm": weather.rainfall_mm if weather else None,
            "wind_kph": weather.wind_kph if weather else None,
            "source": weather.source if weather else "none"
        } if weather else None,
        caveats=result.caveats,
        advisory=result.advisory
    )


# --- AnalyzeResponse ---------------------------------------------------------
# Everything /analyze sends back to the browser: crop, disease, stage,
# weather, risk level, treatment plan and caveats.
class AnalyzeResponse(BaseModel):
    # Crop detection
    detected_crop: str
    crop_confidence: float
    crop_probs: Dict[str, float]
    # Disease detection
    disease: str
    disease_confidence: float
    disease_probs: Dict[str, float]
    # Pathogen info
    pathogen: Optional[str] = None
    typical_symptoms: List[str] = []
    # Stage (if diseased)
    stage: Optional[str]
    stage_confidence: Optional[float]
    stage_probs: Optional[Dict[str, float]]
    # Weather
    weather: Optional[Dict[str, Any]]
    # Recommendation
    risk_level: str
    risk_reason: str
    treatment: Dict[str, Any]
    caveats: List[str]
    # Everything added in version 2 lives in this one additive key, so every
    # field above keeps the meaning it always had.
    advisory: Optional[Dict[str, Any]] = None


# --- analyze -----------------------------------------------------------------
# POST /analyze - THE MAIN PIPELINE. One photo in, full diagnosis out.
# See the numbered steps inside.
@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)):
    """
    Full automated pipeline: image -> crop -> disease -> stage -> weather -> recommendation.
    Zero user input required beyond the image.
    """
    if model_manager is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    # Read image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    
    # 1. Detect crop
    # STEP 1 - which crop is this?
    crop, crop_conf, crop_probs = model_manager.predict_crop(image)
    
    # 2. Detect disease (crop-specific)
    if crop == "rice":
        disease, disease_conf, disease_probs = model_manager.predict_rice_disease(image)
    else:
        disease, disease_conf, disease_probs = model_manager.predict_wheat_disease(image)
    
    # 3. Check if healthy
    is_healthy = disease == "Healthy"
    
    # 4. Predict stage (if diseased)
    stage = None
    stage_conf = None
    stage_probs = None
    
    if not is_healthy:
        # STEP 3 - severity stage (only for diseased leaves; a healthy leaf has no stage).
        stage_result = model_manager.predict_stage(crop, image)
        if stage_result:
            stage = stage_result["stage"]
            stage_conf = stage_result["confidence"]
            # stage_probs not computed here to keep it simple; could add if needed
    
    # 5. Fetch live weather
    # STEP 4 - live weather (falls back to the last saved reading if offline),
    # plus the hourly series the infection-risk models need. Without the series
    # the engine falls back to the single reading and labels it a snapshot.
    weather_data = fetch_live_weather()
    hourly_series = fetch_hourly_series()
    
    # 6. Generate recommendation
    result = get_engine().get_recommendation(
        crop=crop,
        disease_class=disease,
        stage=stage,
        confidence=disease_conf,
        weather=weather_data,
        hourly=hourly_series
    )
    
    return AnalyzeResponse(
        detected_crop=crop,
        crop_confidence=crop_conf,
        crop_probs=crop_probs,
        disease=disease,
        disease_confidence=disease_conf,
        disease_probs=disease_probs,
        pathogen=result.pathogen,
        typical_symptoms=result.typical_symptoms,
        stage=stage,
        stage_confidence=stage_conf,
        stage_probs=stage_probs,
        weather={
            "temperature_c": weather_data.temperature_c,
            "humidity_pct": weather_data.humidity_pct,
            "rainfall_mm": weather_data.rainfall_mm,
            "wind_kph": weather_data.wind_kph,
            "source": weather_data.source
        } if weather_data else None,
        risk_level=result.risk_level.value,
        risk_reason=result.risk_reason,
        treatment={
            "action": result.treatment.action,
            "chemical": result.treatment.chemical,
            "dosage": result.treatment.dosage,
            "timing": result.treatment.timing,
            "cultural": result.treatment.cultural
        },
        caveats=result.caveats,
        advisory=result.advisory
    )


# --- serve_frontend ----------------------------------------------------------
# GET / - serves the main HTML page.
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the frontend HTML."""
    index_file = frontend_dir / "index.html"
    if index_file.exists():
        return HTMLResponse(content=index_file.read_text(), status_code=200)
    return HTMLResponse(content="<h1>CropGuard AI</h1><p>Frontend not built yet</p>", status_code=200)


# --- weather_now -------------------------------------------------------------
# GET /weather - current weather only (used by the demo pages).
@app.get("/weather")
async def weather_now():
    """Live weather for the caller's approximate location (read-only).

    Additive endpoint: nothing else depends on it. Used by the concept-preview page
    so that page can show real conditions and a real risk assessment.
    """
    w = fetch_live_weather()
    if not w:
        return {"available": False}
    return {
        "available": True,
        "temperature_c": w.temperature_c,
        "humidity_pct": w.humidity_pct,
        "rainfall_mm": w.rainfall_mm,
        "wind_kph": w.wind_kph,
        "source": w.source,
    }


# --- model_info --------------------------------------------------------------
# GET /model-info - best validation accuracy of each model, read live from
# the *_history.json files saved during training.
@app.get("/model-info")
async def model_info():
    """Live accuracy numbers from history files — never stale."""
    info = {}
    for name in ["crop", "rice", "wheat"]:
        history_path = MODELS_DIR / f"{name}_efficientnet_history.json"
        if history_path.exists():
            with open(history_path) as f:
                h = json.load(f)
            info[name] = {"val_accuracy": max(h.get("val_acc", [0.0]))}
    return info


# --- list_diseases -----------------------------------------------------------
# GET /diseases?crop=rice - list of disease classes for that crop.
@app.get("/diseases")
async def list_diseases(crop: str):
    """List supported diseases for a crop."""
    if crop == "rice":
        return {
            "crop": "rice",
            "diseases": ["Bacterial Blight", "Blast", "Brown Spot", "Healthy", "Tungro"]
        }
    elif crop == "wheat":
        return {
            "crop": "wheat",
            "diseases": ["Crown & Root Rot", "Healthy", "Leaf Rust", "Loose Smut"]
        }
    else:
        raise HTTPException(status_code=400, detail="Crop must be 'rice' or 'wheat'")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
