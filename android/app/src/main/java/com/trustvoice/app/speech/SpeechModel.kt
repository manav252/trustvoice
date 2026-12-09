package com.trustvoice.app.speech

import android.content.Context
import org.json.JSONObject
import org.vosk.LibVosk
import org.vosk.LogLevel
import org.vosk.Model
import org.vosk.Recognizer
import java.io.IOException

/**
 * The speech models, bundled in the APK's assets by the `prepareVoskModel` Gradle task and
 * unpacked to app storage on first use: Hindi (vosk-model-small-hi-0.22, also writes Hinglish
 * in Devanagari) and Indian English (vosk-model-small-en-in-0.4), both Apache-2.0. The app has
 * no internet permission, so the models never download at run time.
 */
object SpeechModel {
    enum class Lang(val asset: String, val label: String) { HI("model-hi", "Hindi"), EN("model-en", "English") }

    private val models = mutableMapOf<Lang, Model>()

    /** Blocking: call from a worker thread. Throws [IOException] if the model is not in the APK. */
    @Synchronized
    fun get(context: Context, lang: Lang): Model {
        models[lang]?.let { return it }
        LibVosk.setLogLevel(LogLevel.WARNINGS)
        val path = org.vosk.android.StorageService.sync(context.applicationContext, lang.asset, lang.asset)
        return Model(path).also { models[lang] = it }
    }

    fun isBundled(context: Context, lang: Lang): Boolean =
        try { context.assets.list(lang.asset)?.contains("uuid") == true } catch (e: IOException) { false }

    /** The languages whose models are in this build. */
    fun bundled(context: Context): List<Lang> = Lang.entries.filter { isBundled(context, it) }

    fun recognizer(context: Context, lang: Lang): Recognizer = Recognizer(get(context, lang), 16_000f)

    /** Text of a Vosk result (`{"text": …}`) or partial result (`{"partial": …}`). */
    fun text(json: String?, final: Boolean): String =
        try { JSONObject(json ?: "{}").optString(if (final) "text" else "partial") } catch (e: Exception) { "" }

    /** Feeds one block to every recogniser and passes each one's text to [listener]. */
    fun feed(recs: Map<Lang, Recognizer>, buf: ShortArray, n: Int, listener: ScamListener) {
        for ((lang, rec) in recs) {
            if (rec.acceptWaveForm(buf, n)) listener.onText(text(rec.result, true), true, lang.name)
            else listener.onText(text(rec.partialResult, false), false, lang.name)
        }
    }

    fun finish(recs: Map<Lang, Recognizer>, listener: ScamListener) {
        for ((lang, rec) in recs) listener.onText(text(rec.finalResult, true), true, lang.name)
    }
}
