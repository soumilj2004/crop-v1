package com.cropguardai.ui

/** Pure result-display rules shared by the UI and unit tests. */
object ResultSemantics {
    const val CROP_CONFIDENCE_WARNING_THRESHOLD = 0.70
    const val DISEASE_CONFIDENCE_WARNING_THRESHOLD = 0.60

    fun shouldShowLowConfidenceWarning(cropConfidence: Double, diseaseConfidence: Double): Boolean =
        cropConfidence < CROP_CONFIDENCE_WARNING_THRESHOLD ||
            diseaseConfidence < DISEASE_CONFIDENCE_WARNING_THRESHOLD

    fun isWeatherCached(source: String?): Boolean =
        source?.contains("cached", ignoreCase = true) == true
}
