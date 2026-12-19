package com.cropguardai.data.api

import com.google.gson.Gson
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class AnalyzeResponseDtoTest {
    private val gson = Gson()

    @Test fun parsesBackendSnakeCaseResponse() {
        val json = """
            {
              "detected_crop":"rice",
              "crop_confidence":0.82,
              "crop_probs":{"rice":0.82,"wheat":0.18},
              "disease":"Blast",
              "disease_confidence":0.91,
              "disease_probs":{"Blast":0.91,"Healthy":0.09},
              "pathogen":"Magnaporthe oryzae",
              "typical_symptoms":["diamond-shaped lesions"],
              "stage":"early",
              "stage_confidence":0.74,
              "stage_probs":null,
              "stage_method":"hsv_heuristic",
              "stage_caveat":"Indicative HSV estimate.",
              "weather":{"temperature_c":27.0,"humidity_pct":81.0,"rainfall_mm":2.0,"wind_kph":4.0,"source":"open_meteo (gps)"},
              "risk_level":"moderate",
              "risk_reason":"Warm humid conditions.",
              "treatment":{"action":"Monitor and manage.","chemical":null,"dosage":null,"timing":"As appropriate","cultural":["Remove infected debris"]},
              "caveats":["Use as decision support."]
            }
        """.trimIndent()

        val result = gson.fromJson(json, AnalyzeResponseDto::class.java)
        assertEquals("rice", result.detectedCrop)
        assertEquals(0.82, result.cropConfidence, 0.0001)
        assertEquals("Blast", result.disease)
        assertEquals("hsv_heuristic", result.stageMethod)
        assertEquals("Indicative HSV estimate.", result.stageCaveat)
        assertEquals("open_meteo (gps)", result.weather?.source)
        assertEquals("moderate", result.riskLevel)
        assertEquals("Monitor and manage.", result.treatment.action)
        assertEquals(1, result.caveats.size)
    }

    @Test fun acceptsUnavailableStageAndWeather() {
        val json = """
            {
              "detected_crop":"wheat","crop_confidence":0.9,"crop_probs":{},
              "disease":"Healthy","disease_confidence":0.95,"disease_probs":{},
              "pathogen":null,"typical_symptoms":[],"stage":null,
              "stage_confidence":null,"stage_probs":null,"stage_method":null,
              "stage_caveat":null,"weather":null,"risk_level":"low",
              "risk_reason":"No disease detected.",
              "treatment":{"action":"Continue monitoring","chemical":null,"dosage":null,"timing":null,"cultural":[]},
              "caveats":[]
            }
        """.trimIndent()
        val result = gson.fromJson(json, AnalyzeResponseDto::class.java)
        assertNull(result.stage)
        assertNull(result.weather)
        assertNull(result.stageCaveat)
    }
}
