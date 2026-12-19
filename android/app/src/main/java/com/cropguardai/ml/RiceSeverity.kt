package com.cropguardai.ml

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class StageEstimate(
    val stage: String,
    val confidence: Double,
    val method: String,
    val caveat: String,
    val affectedRatio: Double? = null
)

/**
 * Port of estimate_rice_severity() from inference.py: lesion-area ratio on a 256x256 image in
 * Pillow's HSV space, bucketed into early / mid / late with fixed cut points 0.14 and 0.32.
 */
object RiceSeverity {
    private const val SIZE = 256
    const val CAVEAT = "Estimated from heuristic HSV lesion-area analysis, not a trained classifier or " +
        "expert-annotated ground truth -- no labeled rice severity dataset exists for this project. " +
        "Treat as a rough visual indicator only, not a diagnosis."

    fun estimate(image: RgbImage): StageEstimate {
        val small = PilImage.resize(image, SIZE, SIZE, Resample.BICUBIC)
        val (h, s, v) = PilImage.toHsv(small)
        val n = SIZE * SIZE
        var leafPx = 0
        val leaf = BooleanArray(n) { i -> (s[i] > 40 && v[i] > 25 && v[i] < 250).also { if (it) leafPx++ } }
        if (leafPx < 200) { leaf.fill(true); leafPx = n }
        var lesionPx = 0
        for (i in 0 until n) {
            if (!leaf[i]) continue
            val healthyGreen = h[i] in 45..125 && s[i] > 60
            val veryDark = v[i] < 60
            if (!healthyGreen || veryDark) lesionPx++
        }
        val ratio = lesionPx.toDouble() / max(leafPx, 1)
        val (stage, lo, hi) = when {
            ratio < 0.14 -> Triple("early", 0.0, 0.14)
            ratio < 0.32 -> Triple("mid", 0.14, 0.32)
            else -> Triple("late", 0.32, 1.0)
        }
        val span = if (hi - lo == 0.0) 1.0 else hi - lo
        val centered = 1 - abs(((min(max(ratio, lo), hi) - lo) / span) - 0.5) * 2
        val confidence = Math.round((0.5 + 0.4 * max(0.0, min(1.0, centered))) * 10000) / 10000.0
        return StageEstimate(stage, confidence, "hsv_heuristic", CAVEAT, Math.round(ratio * 10000) / 10000.0)
    }
}
