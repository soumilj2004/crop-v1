package com.cropguardai.data.repository

import android.content.Context
import com.cropguardai.data.api.WeatherDto
import com.google.gson.JsonParser
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Current weather from Open-Meteo (free, no API key). Only rounded coordinates are sent.
 * The last good reading is cached and, if the network fails, returned with a source label
 * that says it is cached -- never presented as live.
 */
class WeatherRepository(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences("cropguard_weather", Context.MODE_PRIVATE)

    suspend fun fetch(coordinates: Pair<Double, Double>?): WeatherDto? = withContext(Dispatchers.IO) {
        if (coordinates == null) return@withContext cached()
        val lat = String.format(Locale.US, "%.2f", coordinates.first)
        val lon = String.format(Locale.US, "%.2f", coordinates.second)
        try {
            val url = URL("https://api.open-meteo.com/v1/forecast?latitude=$lat&longitude=$lon" +
                "&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m&timezone=auto")
            val conn = (url.openConnection() as HttpURLConnection).apply { connectTimeout = 5000; readTimeout = 5000 }
            try {
                if (conn.responseCode != 200) return@withContext cached()
                val body = conn.inputStream.bufferedReader().use { it.readText() }
                val cur = JsonParser.parseString(body).asJsonObject.getAsJsonObject("current")
                val w = WeatherDto(
                    temperatureC = cur.get("temperature_2m")?.takeIf { !it.isJsonNull }?.asDouble,
                    humidityPct = cur.get("relative_humidity_2m")?.takeIf { !it.isJsonNull }?.asDouble,
                    rainfallMm = cur.get("precipitation")?.takeIf { !it.isJsonNull }?.asDouble,
                    windKph = cur.get("wind_speed_10m")?.takeIf { !it.isJsonNull }?.asDouble,
                    source = "open_meteo (live)"
                )
                if (w.temperatureC == null) return@withContext cached()
                prefs.edit()
                    .putFloat("t", w.temperatureC.toFloat()).putFloat("h", (w.humidityPct ?: -1.0).toFloat())
                    .putFloat("r", (w.rainfallMm ?: -1.0).toFloat()).putFloat("wind", (w.windKph ?: -1.0).toFloat())
                    .putLong("at", System.currentTimeMillis()).apply()
                w
            } finally { conn.disconnect() }
        } catch (_: Exception) {
            cached()
        }
    }

    private fun cached(): WeatherDto? {
        val at = prefs.getLong("at", 0L)
        if (at == 0L) return null
        val ageMin = (System.currentTimeMillis() - at) / 60000
        val age = when { ageMin < 60 -> "$ageMin min old"; ageMin < 2880 -> "${ageMin / 60} h old"; else -> "${ageMin / 1440} d old" }
        val stamp = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(Date(at))
        fun v(k: String) = prefs.getFloat(k, -1f).takeIf { it >= 0f || k == "t" }?.toDouble()
        return WeatherDto(v("t"), v("h"), v("r"), v("wind"), "open_meteo (cached $stamp - $age, network unavailable)")
    }
}
