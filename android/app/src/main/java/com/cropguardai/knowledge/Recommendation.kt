package com.cropguardai.knowledge

import android.content.Context
import com.cropguardai.data.api.TreatmentDto
import com.cropguardai.data.api.WeatherDto
import com.google.gson.Gson
import com.google.gson.annotations.SerializedName

/** Mirrors knowledge/knowledge_base.py; loaded from assets/knowledge_base.json (exported from Python). */
data class KbTreatment(val action: String, val chemical: String, val dosage: String, val timing: String, val cultural: List<String>)
data class KbDisease(
    @SerializedName("display_name") val displayName: String,
    val pathogen: String?,
    val type: String,
    val symptoms: List<String>,
    val treatments: Map<String, KbTreatment>
)
data class KbFile(
    @SerializedName("class_map") val classMap: Map<String, Map<String, String>>,
    val diseases: Map<String, KbDisease>
)

data class Recommendation(
    val pathogen: String?,
    val symptoms: List<String>,
    val riskLevel: String,
    val riskReason: String,
    val treatment: TreatmentDto,
    val caveats: List<String>
)

/** Port of recommend/engine.py: stage selects the plan, pathogen type + weather set the risk. */
class RecommendationEngine(private val kb: KbFile) {

    companion object {
        @Volatile private var instance: RecommendationEngine? = null
        fun get(context: Context): RecommendationEngine = instance ?: synchronized(this) {
            instance ?: RecommendationEngine(
                context.assets.open("knowledge_base.json").bufferedReader().use { Gson().fromJson(it, KbFile::class.java) }
            ).also { instance = it }
        }
    }

    fun recommend(crop: String, diseaseClass: String, stage: String?, weather: WeatherDto?): Recommendation {
        val key = kb.classMap[crop]?.get(diseaseClass) ?: error("Unknown disease class for $crop: $diseaseClass")
        val info = kb.diseases["$crop|$key"] ?: error("No knowledge-base entry for $crop|$key")
        val healthy = key == "healthy"

        val stageKey: String? = when {
            healthy -> "none"
            stage != null -> stage.lowercase().takeIf { it in setOf("early", "mid", "late") } ?: "mid"
            else -> null
        }
        val treatment = when (stageKey) {
            null -> info.treatments["mid"] ?: info.treatments.getValue("none")
            "none" -> info.treatments.getValue("none")
            else -> info.treatments[stageKey] ?: info.treatments.getValue("mid")
        }

        val (risk, reason) = if (healthy) "low" to "No disease detected" else assessRisk(info.type, weather)

        val caveats = mutableListOf<String>()
        if (stageKey != null && stageKey != "none") caveats += "Severity stage is estimated from image analysis, not expert-annotated ground truth. Treat as indicative only."
        else if (stageKey == null) caveats += "Automatic severity staging was not available for this image -- this is general guidance for the disease."
        if (info.type == "viral") caveats += "No antiviral treatment exists; management is 100% vector control."
        if (info.type == "seedborne_fungal" || info.type == "soilborne_fungal") caveats +=
            "No effective in-season foliar treatment exists. Control is via seed treatment (next season) and cultural practices."

        return Recommendation(
            pathogen = info.pathogen,
            symptoms = info.symptoms,
            riskLevel = risk,
            riskReason = reason,
            treatment = TreatmentDto(treatment.action, treatment.chemical, treatment.dosage, treatment.timing, treatment.cultural),
            caveats = caveats
        )
    }

    private fun assessRisk(type: String, w: WeatherDto?): Pair<String, String> {
        val t = w?.temperatureC; val h = w?.humidityPct; val r = w?.rainfallMm
        if (w == null) return "unknown" to "Weather data unavailable; cannot assess environmental risk"
        if (t == null || h == null || r == null) return "unknown" to "Weather data incomplete; cannot assess environmental risk"
        return when (type) {
            "fungal" -> when {
                h >= 80 && t in 22.0..32.0 -> "high" to "High humidity and warm temperatures favor fungal spore germination and spread"
                h >= 70 && t in 18.0..35.0 -> "moderate" to "Moderate humidity and temperature; some fungal risk"
                else -> "low" to "Conditions less favorable for fungal development"
            }
            "bacterial" -> when {
                h >= 75 && r > 5 -> "high" to "High humidity with rainfall favors bacterial ooze and splash dispersal"
                h >= 65 -> "moderate" to "Elevated humidity; bacterial spread possible"
                else -> "low" to "Dry conditions reduce bacterial spread"
            }
            "viral" -> when {
                t in 25.0..32.0 -> "high" to "Warm temperatures favor leafhopper vector population growth"
                t in 20.0..35.0 -> "moderate" to "Temperatures favor vector activity"
                else -> "low" to "Cooler temperatures reduce vector activity"
            }
            "seedborne_fungal" -> when {
                t in 18.0..24.0 && h >= 60 -> "high" to "Moderate temperatures with humidity favor spore release at flowering"
                else -> "low" to "Conditions less favorable for spore dispersal"
            }
            "soilborne_fungal" -> when {
                r > 15 || h >= 85 -> "high" to "Waterlogged soil and high humidity favor root/crown pathogen development"
                else -> "low" to "Drier conditions reduce soil-borne pathogen pressure"
            }
            else -> "unknown" to "No risk rule defined for this disease type"
        }
    }
}
