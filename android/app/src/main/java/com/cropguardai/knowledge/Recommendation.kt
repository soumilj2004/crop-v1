package com.cropguardai.knowledge

import android.content.Context
import com.cropguardai.data.api.TreatmentDto
import com.cropguardai.data.api.WeatherDto
import com.google.gson.Gson
import com.google.gson.annotations.SerializedName

/**
 * Mirrors knowledge/knowledge_base.py. Loaded from assets/knowledge_base.json, which is generated
 * by scripts/export_knowledge_base.py - never edited by hand - so the phone and the server can
 * never drift apart. A test on the Python side fails the build if the two disagree.
 */
data class KbDose(
    @SerializedName("per_hectare") val perHectare: String?,
    @SerializedName("per_litre_of_water") val perLitreOfWater: String?,
    @SerializedName("per_knapsack_tank_15l") val perKnapsackTank: String?,
    @SerializedName("per_acre") val perAcre: String?,
    @SerializedName("spray_volume_litres_per_hectare") val sprayVolumeLitresPerHectare: Int?
)

data class KbProduct(
    val name: String,
    @SerializedName("registered_for") val registeredFor: String?,
    val dose: KbDose?,
    @SerializedName("pre_harvest_interval_days") val preHarvestIntervalDays: Int?,
    @SerializedName("resistance_group") val resistanceGroup: String?,
    val note: String?,
    val source: String?
)

data class KbDoNotUse(val name: String, val reason: String, val source: String?)

data class KbTreatment(
    val action: String,
    val chemical: String,
    val dosage: String,
    val timing: String,
    val cultural: List<String>,
    @SerializedName("withholds_spray") val withholdsSpray: Boolean = false,
    @SerializedName("pre_harvest_interval_days") val preHarvestIntervalDays: Int? = null,
    val products: List<KbProduct> = emptyList(),
    val sources: List<String> = emptyList()
)

data class KbDisease(
    @SerializedName("display_name") val displayName: String,
    val pathogen: String?,
    val type: String,
    val symptoms: List<String>,
    @SerializedName("spread_conditions") val spreadConditions: String? = null,
    @SerializedName("scouting_threshold") val scoutingThreshold: String? = null,
    @SerializedName("do_not_use") val doNotUse: List<KbDoNotUse> = emptyList(),
    val treatments: Map<String, KbTreatment>
)

data class KbSource(val citation: String, val kind: String?)

data class KbFile(
    @SerializedName("class_map") val classMap: Map<String, Map<String, String>>,
    val diseases: Map<String, KbDisease>,
    val sources: Map<String, KbSource> = emptyMap()
)

/** Step 1 of the advice: is the diagnosis good enough to act on at all? */
data class ConfidenceGate(
    val decision: String,
    val mayApplyTreatment: Boolean,
    val message: String
)

data class Recommendation(
    val pathogen: String?,
    val symptoms: List<String>,
    val riskLevel: String,
    val riskReason: String,
    val treatment: TreatmentDto,
    val caveats: List<String>,
    val gate: ConfidenceGate,
    val products: List<KbProduct> = emptyList(),
    val doNotUse: List<KbDoNotUse> = emptyList(),
    val scoutingThreshold: String? = null,
    val sources: List<String> = emptyList()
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

    companion object Gate {
        // ENGINEERING CHOICE, not a published figure - the same cut-offs as
        // recommend/engine.py on the server.
        const val APPLY_MINIMUM = 0.60
        const val CONFIRM_MINIMUM = 0.80
    }

    /** Step 1: refuse to recommend applying anything off a poor diagnosis. */
    private fun confidenceGate(confidence: Double, healthy: Boolean): ConfidenceGate {
        val percent = (confidence * 100).toInt()
        return when {
            healthy -> ConfidenceGate("no_action_needed", false, "The leaf looks healthy. Nothing to apply.")
            confidence < APPLY_MINIMUM -> ConfidenceGate(
                "too_low_to_act", false,
                "The diagnosis is only $percent% confident, which is too low to recommend applying " +
                    "anything. Take another photograph of a single leaf, filling the frame, in good light. " +
                    "If it stays uncertain, show the leaf to a local agricultural officer before buying " +
                    "any chemical."
            )
            confidence < CONFIRM_MINIMUM -> ConfidenceGate(
                "confirm_symptoms_first", true,
                "The diagnosis is $percent% confident, which is not certain. Check the listed symptoms " +
                    "against your crop first, and only then follow the plan below."
            )
            else -> ConfidenceGate(
                "proceed", true,
                "The diagnosis is $percent% confident. Check the symptoms match, then follow the plan below."
            )
        }
    }

    fun recommend(
        crop: String,
        diseaseClass: String,
        stage: String?,
        weather: WeatherDto?,
        confidence: Double
    ): Recommendation {
        val key = kb.classMap[crop]?.get(diseaseClass) ?: error("Unknown disease class for $crop: $diseaseClass")
        val info = kb.diseases["$crop|$key"] ?: error("No knowledge-base entry for $crop|$key")
        val healthy = key == "healthy"

        val stageKey: String? = when {
            healthy -> "none"
            stage != null -> stage.lowercase().takeIf { it in setOf("early", "mid", "late") } ?: "mid"
            else -> null
        }
        val plan = when (stageKey) {
            null -> info.treatments["mid"] ?: info.treatments.getValue("none")
            "none" -> info.treatments.getValue("none")
            else -> info.treatments[stageKey] ?: info.treatments.getValue("mid")
        }

        val (risk, reason) = if (healthy) "low" to "No disease detected" else assessRisk(info.type, weather)

        val gate = confidenceGate(confidence, healthy)
        // Same rule as recommend/engine.py: no product or dose for an uncertain diagnosis.
        val treatment = if (gate.mayApplyTreatment || healthy) plan else KbTreatment(
            action = "Do not apply anything yet - the diagnosis is too uncertain",
            chemical = "None",
            dosage = "N/A",
            timing = "After the diagnosis is confirmed",
            cultural = listOf(
                "Photograph one leaf again, filling the frame, in good light",
                "If it stays uncertain, show the leaf to a local agricultural officer before buying any chemical"
            )
        )

        val caveats = mutableListOf<String>()
        if (stageKey != null && stageKey != "none") caveats += "Severity stage is estimated from image analysis, not expert-annotated ground truth. Treat as indicative only."
        else if (stageKey == null) caveats += "Automatic severity staging was not available for this image -- this is general guidance for the disease."
        if (info.type == "viral") caveats += "No antiviral treatment exists; management is 100% vector control."
        if (info.type == "seedborne_fungal" || info.type == "soilborne_fungal") caveats +=
            "No effective in-season foliar treatment exists. Control is via seed treatment (next season) and cultural practices."
        if (!gate.mayApplyTreatment && !healthy) caveats += gate.message
        treatment.preHarvestIntervalDays?.let {
            caveats += "Do not spray within $it days of harvest with the product that has the longest waiting period in this plan."
        }
        if (!healthy) caveats +=
            "Doses are the Indian registrations (CIB&RC) for this crop and disease. The product label is the " +
                "legal authority: read it, and confirm with a local agricultural officer before applying anything."

        return Recommendation(
            pathogen = info.pathogen,
            symptoms = info.symptoms,
            riskLevel = risk,
            riskReason = reason,
            treatment = TreatmentDto(treatment.action, treatment.chemical, treatment.dosage, treatment.timing, treatment.cultural),
            caveats = caveats,
            gate = gate,
            products = treatment.products,
            doNotUse = info.doNotUse,
            scoutingThreshold = info.scoutingThreshold,
            sources = treatment.sources.mapNotNull { kb.sources[it]?.citation }
        )
    }

    /**
     * Risk from the ONE current reading the phone has. A single reading cannot show how long the
     * leaf stayed wet, which is what decides infection, so this can never return "high" - the
     * server, which fetches an hourly series, is the one that can. Capped and labelled, the same
     * way recommend/risk_models.py caps its own snapshot fallback.
     */
    private fun assessRisk(type: String, w: WeatherDto?): Pair<String, String> {
        val snapshotNote = " This is a snapshot of the current hour, not a measured wet period, " +
            "so it is capped at moderate."

        // Three diseases that a weather reading cannot rate at all. Returning "unknown" with the
        // reason is deliberate: inventing a level for these is how version 1 gave wrong advice.
        when (type) {
            "viral" -> return "unknown" to
                "Tungro only moves when a green leafhopper carries it, so weather cannot rate the " +
                "risk. Count the insects instead."
            "soilborne_fungal" -> return "unknown" to
                "Crown and root rot is already in the soil and stubble. The yield loss comes from " +
                "moisture and heat stress during grain filling, which today's weather cannot tell " +
                "you, and wet weather actually holds the whiteheads back."
            "seedborne_fungal" -> return "unknown" to
                "Loose smut infects only at flowering, and by the time the smutted heads show, the " +
                "infection happened in the previous crop. There is nothing for current weather to " +
                "predict."
        }

        if (w == null) return "unknown" to "Weather data unavailable; cannot assess environmental risk"
        val t = w.temperatureC
        val h = w.humidityPct
        val r = w.rainfallMm
        if (t == null || h == null || r == null) {
            return "unknown" to
                "The weather reading was incomplete, so the risk cannot be assessed. Nothing was " +
                "assumed in place of the missing value."
        }

        val leafWet = h >= 90.0 || r > 0.0
        return when (type) {
            "fungal" -> {
                val band = t in 20.0..30.0
                when {
                    leafWet && band -> "moderate" to
                        ("Right now the leaf is wet and the temperature is in the band this disease " +
                            "infects in." + snapshotNote)
                    leafWet -> "low" to
                        "The leaf is wet, but the temperature is outside the band this disease infects in."
                    h >= 70.0 && t in 18.0..32.0 -> "moderate" to
                        ("Humidity is raised and the temperature suits this disease, but the leaf is " +
                            "not wet." + snapshotNote)
                    else -> "low" to "Conditions right now are not favourable for this disease."
                }
            }
            "bacterial" -> {
                val band = t in 25.0..34.0
                when {
                    band && (r > 5.0 || h >= 90.0) -> "moderate" to
                        ("It is raining, or the air is nearly saturated, in the 25-34 C band this " +
                            "bacterium spreads in." + snapshotNote)
                    band && h > 70.0 -> "moderate" to
                        ("Humidity is above 70% in the 25-34 C band this bacterium spreads in." +
                            snapshotNote)
                    else -> "low" to "Conditions right now are not favourable for bacterial spread."
                }
            }
            else -> "unknown" to "No risk rule is defined for this disease type."
        }
    }
}
