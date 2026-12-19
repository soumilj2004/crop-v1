package com.cropguardai.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import com.google.gson.JsonParser
import java.nio.FloatBuffer
import kotlin.math.exp

data class Prediction(val label: String, val confidence: Double, val probs: Map<String, Double>)

/** One ONNX classifier exported from the project's PyTorch checkpoint (same weights). */
class OnnxClassifier(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    val classes: List<String>,
    val inputSize: Int,
    private val mean: FloatArray,
    private val std: FloatArray
) {
    fun predict(image: RgbImage): Prediction {
        val resized = PilImage.resize(image, inputSize, inputSize, Resample.BILINEAR)
        val chw = PilImage.toNormalizedChw(resized, mean, std)
        val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), shape).use { input ->
            session.run(mapOf("input" to input)).use { out ->
                @Suppress("UNCHECKED_CAST")
                val logits = (out[0].value as Array<FloatArray>)[0]
                val m = logits.max()
                val e = logits.map { exp((it - m).toDouble()) }
                val sum = e.sum()
                val probs = e.map { it / sum }
                val idx = probs.indices.maxBy { probs[it] }
                return Prediction(classes[idx], probs[idx], classes.zip(probs).toMap())
            }
        }
    }
}

/** Loads the four on-device models listed in assets/models/models.json. */
class ModelBundle private constructor(
    val crop: OnnxClassifier,
    val rice: OnnxClassifier,
    val wheat: OnnxClassifier,
    val wheatStage: OnnxClassifier
) {
    companion object {
        @Volatile private var instance: ModelBundle? = null

        fun get(context: Context): ModelBundle = instance ?: synchronized(this) {
            instance ?: load(context.applicationContext).also { instance = it }
        }

        private fun load(context: Context): ModelBundle {
            val env = OrtEnvironment.getEnvironment()
            val meta = context.assets.open("models/models.json").bufferedReader().use { JsonParser.parseString(it.readText()).asJsonObject }
            val norm = meta.getAsJsonObject("normalize")
            val mean = norm.getAsJsonArray("mean").map { it.asFloat }.toFloatArray()
            val std = norm.getAsJsonArray("std").map { it.asFloat }.toFloatArray()
            val options = OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) }
            fun model(key: String): OnnxClassifier {
                val m = meta.getAsJsonObject(key)
                val bytes = context.assets.open("models/" + m.get("file").asString).use { it.readBytes() }
                return OnnxClassifier(
                    env, env.createSession(bytes, options),
                    m.getAsJsonArray("classes").map { it.asString },
                    m.get("input_size").asInt, mean, std
                )
            }
            return ModelBundle(model("crop"), model("rice"), model("wheat"), model("wheat_stage"))
        }
    }
}
