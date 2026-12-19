package com.cropguardai.util

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Loads a user-selected image as an upright bitmap, at most 1024 px on its longest edge.
 * The models' own resize and normalisation happen in ml/PilImage.kt.
 */
object ImagePreprocessor {
    private const val MAX_EDGE = 1024

    suspend fun loadBitmap(context: Context, uri: Uri): Bitmap = withContext(Dispatchers.IO) {
        val resolver = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
            ?: throw IllegalArgumentException("Could not open the selected image")
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            throw IllegalArgumentException("The selected file is not a supported image")
        }

        // Decode at a reduced resolution first to avoid allocating a huge bitmap.
        var sample = 1
        while (bounds.outWidth / sample > MAX_EDGE * 2 || bounds.outHeight / sample > MAX_EDGE * 2) {
            sample *= 2
        }
        val options = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = resolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, options)
        } ?: throw IllegalArgumentException("Could not decode the selected image")

        var oriented: Bitmap? = null
        var resized: Bitmap? = null
        try {
            val orientation = try {
                resolver.openInputStream(uri)?.use { stream ->
                    ExifInterface(stream).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                    )
                } ?: ExifInterface.ORIENTATION_NORMAL
            } catch (_: Exception) {
                ExifInterface.ORIENTATION_NORMAL
            }

            val matrix = Matrix()
            when (orientation) {
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
                ExifInterface.ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
                ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.setScale(1f, -1f)
                ExifInterface.ORIENTATION_TRANSPOSE -> {
                    matrix.setRotate(90f)
                    matrix.postScale(-1f, 1f)
                }
                ExifInterface.ORIENTATION_ROTATE_90 -> matrix.setRotate(90f)
                ExifInterface.ORIENTATION_TRANSVERSE -> {
                    matrix.setRotate(-90f)
                    matrix.postScale(-1f, 1f)
                }
                ExifInterface.ORIENTATION_ROTATE_270 -> matrix.setRotate(-90f)
            }

            val orientedBitmap: Bitmap = if (matrix.isIdentity) decoded else Bitmap.createBitmap(
                decoded, 0, 0, decoded.width, decoded.height, matrix, true
            )
            oriented = orientedBitmap
            if (orientedBitmap !== decoded) decoded.recycle()

            val scale = minOf(
                1f,
                MAX_EDGE.toFloat() / maxOf(orientedBitmap.width, orientedBitmap.height)
            )
            val resizedBitmap: Bitmap = if (scale < 1f) {
                Bitmap.createScaledBitmap(
                    orientedBitmap,
                    (orientedBitmap.width * scale).toInt().coerceAtLeast(1),
                    (orientedBitmap.height * scale).toInt().coerceAtLeast(1),
                    true
                )
            } else orientedBitmap
            resized = resizedBitmap
            if (resizedBitmap !== orientedBitmap) orientedBitmap.recycle()

            val result = if (resizedBitmap.config == Bitmap.Config.ARGB_8888) resizedBitmap
                else resizedBitmap.copy(Bitmap.Config.ARGB_8888, false)
            if (result !== resizedBitmap) resizedBitmap.recycle()
            resized = null
            oriented = null
            result
        } finally {
            // Intermediate bitmaps are recycled above as soon as they are replaced; the
            // returned bitmap is owned (and recycled) by the caller.
            if (resized != null && !resized.isRecycled) resized.recycle()
        }
    }
}
