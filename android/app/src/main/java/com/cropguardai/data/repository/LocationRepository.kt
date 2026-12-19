package com.cropguardai.data.repository

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import androidx.core.content.ContextCompat
import com.google.android.gms.location.LocationServices
import com.google.android.gms.location.Priority
import com.google.android.gms.tasks.CancellationTokenSource
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.coroutines.resume

class LocationRepository(context: Context) {
    private val appContext = context.applicationContext
    private val client = LocationServices.getFusedLocationProviderClient(appContext)

    suspend fun currentCoordinatesOrNull(): Pair<Double, Double>? {
        // Approximate location is enough for weather; the app never asks for precise location.
        val coarse = ContextCompat.checkSelfPermission(appContext, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        if (!coarse) return null

        return try {
            // Do not hold up image analysis if location services cannot produce a fix.
            withTimeoutOrNull(8_000L) {
                suspendCancellableCoroutine { continuation ->
                val token = CancellationTokenSource()
                continuation.invokeOnCancellation { token.cancel() }
                client.getCurrentLocation(Priority.PRIORITY_BALANCED_POWER_ACCURACY, token.token)
                    .addOnSuccessListener { location ->
                        if (continuation.isActive) {
                            if (location != null) continuation.resume(location.latitude to location.longitude)
                            else client.lastLocation
                                .addOnSuccessListener { last ->
                                    if (continuation.isActive) continuation.resume(last?.let { it.latitude to it.longitude })
                                }
                                .addOnFailureListener { if (continuation.isActive) continuation.resume(null) }
                        }
                    }
                    .addOnFailureListener { if (continuation.isActive) continuation.resume(null) }
                }
            }
        } catch (_: SecurityException) {
            null
        } catch (_: Exception) {
            null
        }
    }
}
