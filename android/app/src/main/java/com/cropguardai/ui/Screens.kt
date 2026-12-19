package com.cropguardai.ui

import android.net.Uri
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Agriculture
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Cloud
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Spa
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Divider
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import coil.compose.AsyncImage
import com.cropguardai.data.api.AnalyzeResponseDto
import java.util.Locale

@Composable
fun HomeScreen(
    selectedImage: Uri?,
    onCapture: () -> Unit,
    onGallery: () -> Unit,
    onAnalyze: () -> Unit,
    onClearImage: () -> Unit
) {
    Column(
        modifier = Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)
            .windowInsetsPadding(WindowInsets.safeDrawing)
            .verticalScroll(rememberScrollState()).padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(18.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Surface(shape = RoundedCornerShape(16.dp), color = MaterialTheme.colorScheme.primaryContainer, modifier = Modifier.size(54.dp)) {
                Box(contentAlignment = Alignment.Center) { Icon(Icons.Default.Spa, null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(30.dp)) }
            }
            Spacer(Modifier.width(12.dp))
            Column {
                Text("CropGuard AI", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                Text("Smarter crop health insights", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }

        ElevatedCard(colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.primaryContainer)) {
            Column(Modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("A clearer picture of crop health", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.onPrimaryContainer)
                Text("Photograph one rice or wheat leaf. CropGuard AI identifies the disease and its stage on your phone, checks local weather and suggests what to do at that stage.", color = MaterialTheme.colorScheme.onPrimaryContainer)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.Agriculture, null, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(8.dp))
                    Text("Supports rice and wheat", fontWeight = FontWeight.SemiBold, color = MaterialTheme.colorScheme.onPrimaryContainer)
                }
            }
        }

        Text("Start an analysis", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
        if (selectedImage != null) {
            Card(shape = RoundedCornerShape(20.dp)) {
                Column(Modifier.padding(12.dp)) {
                    AsyncImage(model = selectedImage, contentDescription = "Selected leaf photograph", modifier = Modifier.fillMaxWidth().height(230.dp).clip(RoundedCornerShape(14.dp)), contentScale = ContentScale.Crop)
                    Row(Modifier.fillMaxWidth().padding(top = 8.dp), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                        Text("Image selected", color = MaterialTheme.colorScheme.primary, fontWeight = FontWeight.SemiBold)
                        TextButton(onClick = onClearImage) { Text("Remove") }
                    }
                }
            }
        } else {
            Surface(color = MaterialTheme.colorScheme.surface, shape = RoundedCornerShape(20.dp), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(Icons.Default.Image, null, tint = MaterialTheme.colorScheme.secondary, modifier = Modifier.size(42.dp))
                    Text("No leaf photo selected", fontWeight = FontWeight.SemiBold)
                    Text("Take a new photograph or choose one from your gallery.", color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
                }
            }
        }

        OutlinedButton(onClick = onCapture, modifier = Modifier.fillMaxWidth().height(54.dp), shape = RoundedCornerShape(14.dp)) {
            Icon(Icons.Default.CameraAlt, null)
            Spacer(Modifier.width(8.dp))
            Text("Capture with camera")
        }
        OutlinedButton(onClick = onGallery, modifier = Modifier.fillMaxWidth().height(54.dp), shape = RoundedCornerShape(14.dp)) {
            Icon(Icons.Default.Image, null)
            Spacer(Modifier.width(8.dp))
            Text("Choose from gallery")
        }
        Button(onClick = onAnalyze, enabled = selectedImage != null, modifier = Modifier.fillMaxWidth().height(56.dp), shape = RoundedCornerShape(14.dp)) {
            Icon(Icons.Default.Spa, null)
            Spacer(Modifier.width(8.dp))
            Text("Analyze leaf")
        }

        InfoCard(title = "For the best result", icon = { Icon(Icons.Default.Info, null, tint = MaterialTheme.colorScheme.primary) }) {
            Text("Photograph a single leaf in close-up, in good lighting. Keep the leaf clearly visible and avoid backgrounds with several leaves or objects.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text("The current model does not reliably reject non-leaf photographs. Predictions on unsuitable images may be incorrect.", color = MaterialTheme.colorScheme.onSurfaceVariant, fontWeight = FontWeight.Medium)
        }
        Text("Your photo is analysed on this phone and is never uploaded. Location is optional: if you allow approximate location, rounded coordinates are sent to Open-Meteo to fetch weather; otherwise the weather risk is shown as unknown.", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(8.dp))
    }
}

@Composable
fun LoadingScreen() {
    Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).windowInsetsPadding(WindowInsets.safeDrawing).padding(28.dp), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(18.dp)) {
            CircularProgressIndicator(strokeWidth = 4.dp, modifier = Modifier.size(58.dp))
            Text("Analyzing your leaf", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
            Text("CropGuard AI is analysing the photograph on your phone and fetching local weather. This takes a few seconds.", color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
fun ErrorScreen(message: String, onRetry: () -> Unit, onChooseAnother: () -> Unit) {
    Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).windowInsetsPadding(WindowInsets.safeDrawing).padding(24.dp), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Icon(Icons.Default.ErrorOutline, null, tint = MaterialTheme.colorScheme.error, modifier = Modifier.size(54.dp))
            Text("Analysis couldn't be completed", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
            Text(message, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Button(onClick = onRetry, modifier = Modifier.fillMaxWidth()) { Icon(Icons.Default.Refresh, null); Text("  Try again") }
            OutlinedButton(onClick = onChooseAnother, modifier = Modifier.fillMaxWidth()) { Text("Choose another photograph") }
        }
    }
}

@Composable
fun ResultScreen(imageUri: Uri?, result: AnalyzeResponseDto, onAnalyzeAnother: () -> Unit) {
    val lowConfidence = ResultSemantics.shouldShowLowConfidenceWarning(
        result.cropConfidence,
        result.diseaseConfidence
    )
    val source = result.weather?.source.orEmpty()
    val cached = ResultSemantics.isWeatherCached(source)
    // The stage-specific caveat is shown in the stage card above; avoid repeating it
    // in the general caveats card while preserving every other backend caveat.
    val allCaveats = result.caveats
        .filter { it.isNotBlank() && it != result.stageCaveat }
        .distinct()

    Column(
        Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)
            .windowInsetsPadding(WindowInsets.safeDrawing)
            .verticalScroll(rememberScrollState()).padding(18.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Default.Spa, null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(30.dp))
            Spacer(Modifier.width(9.dp))
            Column {
                Text("Analysis results", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                Text("Based on the submitted photograph", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        if (imageUri != null) AsyncImage(model = imageUri, contentDescription = "Analyzed leaf", modifier = Modifier.fillMaxWidth().height(190.dp).clip(RoundedCornerShape(18.dp)), contentScale = ContentScale.Crop)

        if (lowConfidence) {
            Card(colors = CardDefaults.cardColors(containerColor = Color(0xFFFFF1D6))) {
                Row(Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.Info, null, tint = Color(0xFF8A5200))
                    Spacer(Modifier.width(10.dp))
                    Text("Low confidence. Please retake a close-up photograph of a single leaf.", color = Color(0xFF6D4300), fontWeight = FontWeight.SemiBold)
                }
            }
        }

        InfoCard("Crop identification", { Icon(Icons.Default.Agriculture, null, tint = MaterialTheme.colorScheme.primary) }) {
            Text(result.detectedCrop.replaceFirstChar { it.uppercase() }, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
            ConfidenceLine("Crop confidence", result.cropConfidence)
        }

        InfoCard("Disease identification", { Icon(Icons.Default.Spa, null, tint = MaterialTheme.colorScheme.primary) }) {
            Text(result.disease, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
            ConfidenceLine("Disease confidence", result.diseaseConfidence)
            if (!result.pathogen.isNullOrBlank()) Text("Pathogen: ${result.pathogen}", color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (result.typicalSymptoms.isNotEmpty()) {
                Divider(Modifier.padding(vertical = 6.dp))
                Text("Typical symptoms", fontWeight = FontWeight.SemiBold)
                result.typicalSymptoms.forEach { BulletText(it) }
            }
        }

        InfoCard("Severity stage", { Icon(Icons.Default.Info, null, tint = MaterialTheme.colorScheme.primary) }) {
            if (result.stage.isNullOrBlank()) {
                Text(
                    if (result.disease.equals("Healthy", ignoreCase = true)) "No disease stage applies"
                    else "Stage estimate unavailable",
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    if (result.disease.equals("Healthy", ignoreCase = true)) "The classifier identified the leaf as healthy, so a disease progression stage is not applicable."
                    else "A stage estimate was not produced for this result.",
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                Text(result.stage.replaceFirstChar { it.uppercase() }, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                result.stageConfidence?.let { ConfidenceLine("Stage confidence", it) }
                val methodText = when (result.stageMethod) {
                    "cnn" -> "Method: trained wheat stage classifier (on-device)"
                    "cnn_pseudo_label" -> "Method: trained rice classifier using HSV-derived training labels"
                    "hsv_heuristic" -> "Method: lesion-area colour analysis (on-device)"
                    else -> "Method: unknown"
                }
                Text(methodText, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
            }
            if (!result.stageCaveat.isNullOrBlank()) {
                Divider(Modifier.padding(vertical = 6.dp))
                Text(result.stageCaveat, color = Color(0xFF76521C), style = MaterialTheme.typography.bodySmall)
            }
        }

        InfoCard("Local weather", { Icon(Icons.Default.Cloud, null, tint = MaterialTheme.colorScheme.primary) }) {
            val weather = result.weather
            if (weather == null) {
                Text("Weather is unavailable. Allow approximate location and connect to the internet to include weather risk.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            } else {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    WeatherValue("Temperature", weather.temperatureC?.let { "${formatNumber(it)} °C" } ?: "—")
                    WeatherValue("Humidity", weather.humidityPct?.let { "${formatNumber(it)}%" } ?: "—")
                }
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    WeatherValue("Rainfall", weather.rainfallMm?.let { "${formatNumber(it)} mm" } ?: "—")
                    WeatherValue("Wind", weather.windKph?.let { "${formatNumber(it)} km/h" } ?: "—")
                }
                Surface(color = if (cached) Color(0xFFFFF1D6) else Color(0xFFE2F3E7), shape = RoundedCornerShape(10.dp)) {
                    Text(
                        if (cached) "Cached weather · not live" else "Live weather reading",
                        Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                        color = if (cached) Color(0xFF76521C) else Color(0xFF276749),
                        fontWeight = FontWeight.SemiBold,
                        style = MaterialTheme.typography.labelMedium
                    )
                }
                if (source.isNotBlank()) Text("Source: $source", color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
            }
        }

        InfoCard("Disease risk", { Icon(Icons.Default.Info, null, tint = riskColor(result.riskLevel)) }) {
            Surface(color = riskColor(result.riskLevel).copy(alpha = 0.12f), shape = RoundedCornerShape(10.dp)) {
                Text(result.riskLevel.uppercase(Locale.getDefault()), Modifier.padding(horizontal = 12.dp, vertical = 7.dp), color = riskColor(result.riskLevel), fontWeight = FontWeight.Bold)
            }
            Text(result.riskReason, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }

        // Step 1 of the advice: is the diagnosis good enough to act on? Shown BEFORE the
        // treatment, because below 60% confidence the honest answer is "take a better photo",
        // not a spray recommendation.
        if (!result.gateMessage.isNullOrBlank()) {
            val blocked = result.mayApplyTreatment == false &&
                !result.disease.equals("Healthy", ignoreCase = true)
            Card(colors = CardDefaults.cardColors(containerColor = if (blocked) Color(0xFFFFE2E2) else Color(0xFFE8F1FB))) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(
                        if (blocked) "Not confident enough to recommend a treatment" else "Before you treat",
                        fontWeight = FontWeight.Bold,
                        color = if (blocked) Color(0xFF8A1F1F) else Color(0xFF1F4E8A)
                    )
                    Text(result.gateMessage, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }

        if (!result.scoutingThreshold.isNullOrBlank()) {
            InfoCard("Count before you spray", { Icon(Icons.Default.Info, null, tint = MaterialTheme.colorScheme.primary) }) {
                Text(result.scoutingThreshold, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }

        InfoCard("Recommended management", { Icon(Icons.Default.CheckCircle, null, tint = MaterialTheme.colorScheme.primary) }) {
            TreatmentField("Recommended action", result.treatment.action)
            TreatmentField("Chemical treatment", result.treatment.chemical)
            TreatmentField("Dosage", result.treatment.dosage)
            TreatmentField("Application timing", result.treatment.timing)
            result.products.orEmpty().forEach { product ->
                Divider(Modifier.padding(vertical = 5.dp))
                Text(product.name, fontWeight = FontWeight.SemiBold)
                product.registeredFor?.takeIf { it.isNotBlank() }?.let {
                    Text("Registered in India for - $it", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                product.dose?.let { dose ->
                    dose.perHectare?.let { BulletText("$it per hectare") }
                    dose.perAcre?.let { BulletText("$it per acre") }
                    dose.perKnapsackTank?.let { BulletText("$it per 15 litre knapsack tank") }
                }
                product.preHarvestIntervalDays?.let {
                    BulletText("Do not spray within $it days of harvest")
                }
                product.resistanceGroup?.takeIf { it.isNotBlank() }?.let {
                    BulletText("Resistance group: $it - alternate between groups rather than repeating one")
                }
                product.note?.takeIf { it.isNotBlank() }?.let {
                    Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            if (!result.treatment.cultural.isNullOrEmpty()) {
                Divider(Modifier.padding(vertical = 5.dp))
                Text("Cultural and preventive practices", fontWeight = FontWeight.SemiBold)
                result.treatment.cultural.forEach { BulletText(it) }
            }
        }

        if (!result.doNotUse.isNullOrEmpty()) {
            InfoCard("Do not use", { Icon(Icons.Default.ErrorOutline, null, tint = MaterialTheme.colorScheme.error) }) {
                result.doNotUse.orEmpty().forEach { entry ->
                    Text(entry.name, fontWeight = FontWeight.SemiBold, color = MaterialTheme.colorScheme.error)
                    Text(entry.reason, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
                    Spacer(Modifier.height(4.dp))
                }
            }
        }

        if (allCaveats.isNotEmpty()) {
            InfoCard("Important caveats", { Icon(Icons.Default.Info, null, tint = Color(0xFF8A6200)) }) {
                allCaveats.forEach { BulletText(it) }
            }
        }
        if (!result.sources.isNullOrEmpty()) {
            InfoCard("Where this advice comes from", { Icon(Icons.Default.Info, null, tint = MaterialTheme.colorScheme.primary) }) {
                result.sources.orEmpty().forEach {
                    Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Spacer(Modifier.height(4.dp))
                }
            }
        }
        Text("CropGuard AI provides image-based decision support, not a substitute for confirmation by an agricultural expert. Verify treatment suitability and product labels locally before application.", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Button(onClick = onAnalyzeAnother, modifier = Modifier.fillMaxWidth().height(54.dp)) { Text("Analyze another leaf") }
        Spacer(Modifier.height(10.dp))
    }
}

@Composable
private fun InfoCard(title: String, icon: @Composable () -> Unit, content: @Composable () -> Unit) {
    ElevatedCard(modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(18.dp), colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.surface)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(9.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                icon()
                Spacer(Modifier.width(8.dp))
                Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
            }
            content()
        }
    }
}

@Composable
private fun ConfidenceLine(label: String, value: Double) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text("${(value * 100).coerceIn(0.0, 100.0).toInt()}%", fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun WeatherValue(label: String, value: String) {
    Column(Modifier.padding(vertical = 5.dp)) {
        Text(label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun TreatmentField(label: String, value: String?) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value?.takeIf { it.isNotBlank() } ?: "Not provided", fontWeight = FontWeight.Medium)
    }
}

@Composable
private fun BulletText(text: String) {
    Row(verticalAlignment = Alignment.Top) {
        Text("•", color = MaterialTheme.colorScheme.primary, fontWeight = FontWeight.Bold)
        Spacer(Modifier.width(8.dp))
        Text(text, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

private fun formatNumber(value: Double): String = String.format(Locale.getDefault(), "%.1f", value)

private fun riskColor(level: String): Color = when (level.lowercase()) {
    "high" -> Color(0xFFB3261E)
    "moderate" -> Color(0xFF9A6500)
    "low" -> Color(0xFF276749)
    else -> Color(0xFF59636A)
}
