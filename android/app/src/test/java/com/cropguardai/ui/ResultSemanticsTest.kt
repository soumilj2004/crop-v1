package com.cropguardai.ui

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ResultSemanticsTest {
    @Test fun warningAppearsWhenCropConfidenceIsBelowThreshold() {
        assertTrue(ResultSemantics.shouldShowLowConfidenceWarning(0.69, 0.95))
    }

    @Test fun warningAppearsWhenDiseaseConfidenceIsBelowThreshold() {
        assertTrue(ResultSemantics.shouldShowLowConfidenceWarning(0.95, 0.59))
    }

    @Test fun warningDoesNotAppearAtOrAboveBothThresholds() {
        assertFalse(ResultSemantics.shouldShowLowConfidenceWarning(0.70, 0.60))
    }

    @Test fun cachedSourceIsDetectedCaseInsensitively() {
        assertTrue(ResultSemantics.isWeatherCached("open_meteo (cached 12 min old)"))
        assertTrue(ResultSemantics.isWeatherCached("CACHED"))
    }

    @Test fun liveOrMissingSourceIsNotCached() {
        assertFalse(ResultSemantics.isWeatherCached("open_meteo (gps)"))
        assertFalse(ResultSemantics.isWeatherCached(null))
    }
}
