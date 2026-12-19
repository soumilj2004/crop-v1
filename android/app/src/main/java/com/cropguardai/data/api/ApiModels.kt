package com.cropguardai.data.api

import com.google.gson.annotations.SerializedName

data class WeatherDto(
    @SerializedName("temperature_c") val temperatureC: Double?,
    @SerializedName("humidity_pct") val humidityPct: Double?,
    @SerializedName("rainfall_mm") val rainfallMm: Double?,
    @SerializedName("wind_kph") val windKph: Double?,
    val source: String?
)

data class TreatmentDto(
    val action: String?,
    val chemical: String?,
    val dosage: String?,
    val timing: String?,
    val cultural: List<String>?
)

data class AnalyzeResponseDto(
    @SerializedName("detected_crop") val detectedCrop: String,
    @SerializedName("crop_confidence") val cropConfidence: Double,
    @SerializedName("crop_probs") val cropProbs: Map<String, Double> = emptyMap(),
    val disease: String,
    @SerializedName("disease_confidence") val diseaseConfidence: Double,
    @SerializedName("disease_probs") val diseaseProbs: Map<String, Double> = emptyMap(),
    val pathogen: String?,
    @SerializedName("typical_symptoms") val typicalSymptoms: List<String> = emptyList(),
    val stage: String?,
    @SerializedName("stage_confidence") val stageConfidence: Double?,
    @SerializedName("stage_probs") val stageProbs: Map<String, Double>?,
    @SerializedName("stage_method") val stageMethod: String?,
    @SerializedName("stage_caveat") val stageCaveat: String?,
    val weather: WeatherDto?,
    @SerializedName("risk_level") val riskLevel: String,
    @SerializedName("risk_reason") val riskReason: String,
    val treatment: TreatmentDto,
    val caveats: List<String> = emptyList()
)
