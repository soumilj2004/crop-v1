package com.cropguardai.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val CropColors = lightColorScheme(
    primary = Color(0xFF276749),
    onPrimary = Color.White,
    primaryContainer = Color(0xFFD9F2DF),
    onPrimaryContainer = Color(0xFF123B28),
    secondary = Color(0xFF647A45),
    background = Color(0xFFF5F8F2),
    surface = Color(0xFFFFFFFF),
    surfaceVariant = Color(0xFFE9EFE5),
    onSurface = Color(0xFF1D2A20),
    onSurfaceVariant = Color(0xFF536257),
    error = Color(0xFFB3261E)
)

@Composable
fun CropGuardTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = CropColors, typography = MaterialTheme.typography, content = content)
}
