package com.cropguardai.data.repository

import android.content.Context
import android.graphics.Bitmap
import com.cropguardai.data.api.AnalyzeResponseDto
import com.cropguardai.knowledge.RecommendationEngine
import com.cropguardai.ml.ModelBundle
import com.cropguardai.ml.RgbImage
import com.cropguardai.ml.RiceSeverity
import com.cropguardai.ml.StageEstimate
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * On-device version of the FastAPI /analyze pipeline:
 * crop router -> disease model -> severity stage -> weather -> stage-aware recommendation.
 * The photo never leaves the phone.
 */
class CropRepository(context: Context) {
    private val appContext = context.applicationContext
    private val weatherRepository = WeatherRepository(appContext)

    suspend fun analyze(bitmap: Bitmap, coordinates: Pair<Double, Double>?): AnalyzeResponseDto {
        val inference = withContext(Dispatchers.Default) {
            val models = ModelBundle.get(appContext)
            val image = RgbImage.fromBitmap(bitmap)
            val crop = models.crop.predict(image)
            val disease = if (crop.label == "rice") models.rice.predict(image) else models.wheat.predict(image)
            val stage: StageEstimate? = when {
                disease.label == "Healthy" -> null
                crop.label == "wheat" -> models.wheatStage.predict(image).let {
                    StageEstimate(it.label, it.confidence, "cnn",
                        "Derived from a trained stage classifier over early/mid/late labels computed from lesion area. " +
                            "Indicative only, not an expert severity grade.")
                }
                else -> RiceSeverity.estimate(image)
            }
            Triple(crop, disease, stage)
        }
        val (crop, disease, stage) = inference
        val weather = weatherRepository.fetch(coordinates)
        // The disease confidence drives the confidence gate: below 60% the engine refuses to
        // recommend applying anything, and between 60% and 80% it asks for symptom confirmation.
        val rec = RecommendationEngine.get(appContext)
            .recommend(crop.label, disease.label, stage?.stage, weather, disease.confidence)

        return AnalyzeResponseDto(
            detectedCrop = crop.label,
            cropConfidence = crop.confidence,
            cropProbs = crop.probs,
            disease = disease.label,
            diseaseConfidence = disease.confidence,
            diseaseProbs = disease.probs,
            pathogen = rec.pathogen,
            typicalSymptoms = rec.symptoms,
            stage = stage?.stage,
            stageConfidence = stage?.confidence,
            stageProbs = null,
            stageMethod = stage?.method,
            stageCaveat = stage?.caveat,
            weather = weather,
            riskLevel = rec.riskLevel,
            riskReason = rec.riskReason,
            treatment = rec.treatment,
            caveats = rec.caveats + listOfNotNull(stage?.caveat),
            gateDecision = rec.gate.decision,
            gateMessage = rec.gate.message,
            mayApplyTreatment = rec.gate.mayApplyTreatment,
            products = rec.products,
            doNotUse = rec.doNotUse,
            scoutingThreshold = rec.scoutingThreshold,
            sources = rec.sources
        )
    }
}
