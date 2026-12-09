package com.trustvoice.app.speech

import android.content.Context
import org.json.JSONObject
import org.vosk.LibVosk
import org.vosk.LogLevel
import org.vosk.Model
import org.vosk.Recognizer
import java.io.IOException

/**
 * The Hindi speech model (Vosk, vosk-model-small-hi-0.22, Apache-2.0), bundled in the APK's
 * assets by the `prepareVoskModel` Gradle task and unpacked to app storage on first use.
 * The app has no internet permission, so the model never downloads at run time.
 */
object SpeechModel {
    private const val ASSET_DIR = "model-hi"
    private var model: Model? = null

    /** Blocking: call from a worker thread. Throws [IOException] if the model is not in the APK. */
    @Synchronized
    fun get(context: Context): Model {
        model?.let { return it }
        LibVosk.setLogLevel(LogLevel.WARNINGS)
        val path = org.vosk.android.StorageService.sync(context.applicationContext, ASSET_DIR, "model")
        return Model(path).also { model = it }
    }

    fun isBundled(context: Context): Boolean =
        try { context.assets.list(ASSET_DIR)?.contains("uuid") == true } catch (e: IOException) { false }

    fun recognizer(context: Context): Recognizer = Recognizer(get(context), 16_000f)

    /** Text of a Vosk result (`{"text": …}`) or partial result (`{"partial": …}`). */
    fun text(json: String?, final: Boolean): String =
        try { JSONObject(json ?: "{}").optString(if (final) "text" else "partial") } catch (e: Exception) { "" }
}
