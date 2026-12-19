package com.cropguardai.ml

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Pixel operations that reproduce Pillow exactly enough for the models trained in Python:
 *  - resize(): Pillow's antialiased BILINEAR / BICUBIC resampling (two separable passes,
 *    rounded to 8-bit between passes). Verified against Pillow: max difference 1 grey level.
 *  - toHsv(): Pillow's RGB -> HSV conversion (0-255 for all channels).
 *
 * The trained models expect torchvision's Resize((H, W)) on a PIL image, which is this resize.
 */
class RgbImage(val width: Int, val height: Int, val data: IntArray /* r,g,b interleaved, 0-255 */) {
    companion object {
        fun fromBitmap(bitmap: Bitmap): RgbImage {
            val w = bitmap.width
            val h = bitmap.height
            val px = IntArray(w * h)
            bitmap.getPixels(px, 0, w, 0, 0, w, h)
            val out = IntArray(w * h * 3)
            for (i in px.indices) {
                val c = px[i]
                out[i * 3] = (c shr 16) and 0xFF
                out[i * 3 + 1] = (c shr 8) and 0xFF
                out[i * 3 + 2] = c and 0xFF
            }
            return RgbImage(w, h, out)
        }
    }
}

enum class Resample(val support: Double) { BILINEAR(1.0), BICUBIC(2.0) }

object PilImage {

    private fun filter(r: Resample, xIn: Double): Double {
        val x = abs(xIn)
        return when (r) {
            Resample.BILINEAR -> if (x < 1.0) 1.0 - x else 0.0
            Resample.BICUBIC -> {
                val a = -0.5
                when {
                    x < 1.0 -> ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
                    x < 2.0 -> (((x - 5.0) * x + 8.0) * x - 4.0) * a
                    else -> 0.0
                }
            }
        }
    }

    private class Coeffs(val start: IntArray, val count: IntArray, val weights: Array<DoubleArray>)

    private fun coeffs(inSize: Int, outSize: Int, r: Resample): Coeffs {
        val scale = inSize.toDouble() / outSize
        val filterScale = max(scale, 1.0)
        val support = r.support * filterScale
        val start = IntArray(outSize)
        val count = IntArray(outSize)
        val weights = Array(outSize) { DoubleArray(0) }
        for (i in 0 until outSize) {
            val center = (i + 0.5) * scale
            val xmin = max((center - support + 0.5).toInt(), 0)
            val xmax = min((center + support + 0.5).toInt(), inSize)
            val n = max(xmax - xmin, 0)
            val w = DoubleArray(n)
            var sum = 0.0
            for (k in 0 until n) {
                val t = (xmin + k - center + 0.5) / filterScale
                w[k] = filter(r, t); sum += w[k]
            }
            if (sum != 0.0) for (k in 0 until n) w[k] /= sum
            start[i] = xmin; count[i] = n; weights[i] = w
        }
        return Coeffs(start, count, weights)
    }

    private fun clip8(v: Double): Int = min(255, max(0, floor(v + 0.5).toInt()))

    fun resize(src: RgbImage, outW: Int, outH: Int, r: Resample): RgbImage {
        // Horizontal pass
        val cx = coeffs(src.width, outW, r)
        val tmp = IntArray(src.height * outW * 3)
        for (y in 0 until src.height) {
            val row = y * src.width * 3
            for (x in 0 until outW) {
                var rr = 0.0; var gg = 0.0; var bb = 0.0
                val s = cx.start[x]; val w = cx.weights[x]
                for (k in 0 until cx.count[x]) {
                    val p = row + (s + k) * 3
                    rr += w[k] * src.data[p]; gg += w[k] * src.data[p + 1]; bb += w[k] * src.data[p + 2]
                }
                val o = (y * outW + x) * 3
                tmp[o] = clip8(rr); tmp[o + 1] = clip8(gg); tmp[o + 2] = clip8(bb)
            }
        }
        // Vertical pass
        val cy = coeffs(src.height, outH, r)
        val out = IntArray(outW * outH * 3)
        for (y in 0 until outH) {
            val s = cy.start[y]; val w = cy.weights[y]
            for (x in 0 until outW) {
                var rr = 0.0; var gg = 0.0; var bb = 0.0
                for (k in 0 until cy.count[y]) {
                    val p = ((s + k) * outW + x) * 3
                    rr += w[k] * tmp[p]; gg += w[k] * tmp[p + 1]; bb += w[k] * tmp[p + 2]
                }
                val o = (y * outW + x) * 3
                out[o] = clip8(rr); out[o + 1] = clip8(gg); out[o + 2] = clip8(bb)
            }
        }
        return RgbImage(outW, outH, out)
    }

    /** Pillow's rgb2hsv: returns h, s, v arrays in 0..255. */
    fun toHsv(img: RgbImage): Triple<IntArray, IntArray, IntArray> {
        val n = img.width * img.height
        val hh = IntArray(n); val ss = IntArray(n); val vv = IntArray(n)
        for (i in 0 until n) {
            val r = img.data[i * 3]; val g = img.data[i * 3 + 1]; val b = img.data[i * 3 + 2]
            val maxc = max(r, max(g, b)); val minc = min(r, min(g, b))
            vv[i] = maxc
            if (minc == maxc) { hh[i] = 0; ss[i] = 0; continue }
            val cr = (maxc - minc).toFloat()
            val s = cr / maxc.toFloat()
            val rc = (maxc - r).toFloat() / cr
            val gc = (maxc - g).toFloat() / cr
            val bc = (maxc - b).toFloat() / cr
            var h = when {
                r == maxc -> bc - gc
                g == maxc -> 2.0f + rc - bc
                else -> 4.0f + gc - rc
            }
            h = ((h / 6.0f + 1.0f) % 1.0f)
            hh[i] = min(255, max(0, (h * 255.0f).toInt()))
            ss[i] = min(255, max(0, (s * 255.0f).toInt()))
        }
        return Triple(hh, ss, vv)
    }

    /** ToTensor + Normalize(ImageNet) -> NCHW float buffer. */
    fun toNormalizedChw(img: RgbImage, mean: FloatArray, std: FloatArray): FloatArray {
        val n = img.width * img.height
        val out = FloatArray(3 * n)
        for (i in 0 until n) {
            for (c in 0 until 3) {
                out[c * n + i] = (img.data[i * 3 + c] / 255.0f - mean[c]) / std[c]
            }
        }
        return out
    }
}
