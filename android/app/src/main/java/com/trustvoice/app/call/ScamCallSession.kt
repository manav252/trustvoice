package com.trustvoice.app.call

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.telecom.Call
import android.util.Log
import androidx.core.content.ContextCompat
import com.trustvoice.app.alert.FamilyAlert
import com.trustvoice.app.alert.FamilyPolicy
import com.trustvoice.app.audio.BeforeAfter
import com.trustvoice.app.scam.ScamPhraseMatcher.CallContext
import com.trustvoice.app.scam.ScamPhraseMatcher.Level
import com.trustvoice.app.spam.CallerCheck
import com.trustvoice.app.speech.AudioFeed
import com.trustvoice.app.speech.FileFeed
import com.trustvoice.app.speech.MicFeed
import com.trustvoice.app.speech.ScamListener
import com.trustvoice.app.speech.SpeechModel
import com.trustvoice.app.util.Prefs

/**
 * Scam-phrase check for the current call. Lives as long as the call, not the call screen.
 *
 * Audio comes from the microphone, or from an audio file the user picks (for demos and for
 * checking a recorded call). Hindi and English speech recognisers turn it into text on the phone, the
 * phrase matcher checks it, and the text is dropped. On the first high-risk match the user is
 * warned, favourites get one SMS, and the call can be ended if the caller is not a contact.
 */
object ScamCallSession {
    enum class Status { OFF, LOADING, LISTENING, NO_AUDIO, PLAYING_FILE, FILE_DONE, NO_PERMISSION, NO_MODEL, ERROR }

    data class State(
        val status: Status = Status.OFF,
        val best: ScamListener.Best? = null,
        val family: Family = Family.None,
        val autoEnding: Boolean = false,
        val error: String? = null,
        val languages: List<String> = emptyList(),
        /** Latest recognised words per language, only when the "show what it hears" testing aid is on. */
        val heard: Map<String, String> = emptyMap(),
    )

    /** What happened to the family alert in this call. */
    sealed class Family {
        object None : Family()
        object NoFavourites : Family()
        data class Pending(val seconds: Long) : Family()
        data class Sent(val count: Int) : Family()
        data class Skipped(val reason: String) : Family()
    }

    fun interface Listener { fun onScamState(state: State) }

    private val main = Handler(Looper.getMainLooper())
    private val listeners = mutableSetOf<Listener>()
    var state = State()
        private set

    /** Noise reduction of the audio now being heard, for the call screen. Null when there is none. */
    @Volatile var noise: BeforeAfter? = null
        private set

    private var callKey: String? = null
    private var number: String? = null
    private var callerIsContact = false
    @Volatile private var listener: ScamListener? = null
    @Volatile private var feed: AudioFeed? = null
    private var worker: Thread? = null
    private var alerted = false
    private lateinit var appContext: Context

    fun register(l: Listener) { listeners += l; l.onScamState(state) }
    fun unregister(l: Listener) { listeners -= l }

    private fun set(s: State) {
        main.post { state = s; listeners.toList().forEach { it.onScamState(s) } }
    }

    private fun update(f: (State) -> State) = main.post {
        state = f(state); val s = state; listeners.toList().forEach { it.onScamState(s) }
    }

    /** Called on every call change. Starts when a call becomes active, stops when it ends. */
    fun sync(context: Context, call: Call?) {
        val s = CallManager.state(call)
        if (call == null || s == Call.STATE_DISCONNECTED) { stop(); return }
        if (s != Call.STATE_ACTIVE) return
        val key = "${CallManager.number(call)}@${call.details.connectTimeMillis}"
        if (key == callKey) return
        stop()
        appContext = context.applicationContext
        if (!Prefs.scamCallCheckOn(appContext)) return
        callKey = key
        number = CallManager.number(call)
        val caller = CallerCheck.check(appContext, number)
        callerIsContact = caller.name != null
        listener = ScamListener(CallContext(callerIsContact, caller.verdict.seriesLabel), ::onMatch).apply {
            if (Prefs.showHeard(appContext)) onHeard = { lang, text ->
                val label = SpeechModel.Lang.entries.find { it.name == lang }?.label ?: lang
                update { it.copy(heard = it.heard + (label to text)) }
            }
        }
        alerted = false
        val micOk = ContextCompat.checkSelfPermission(appContext, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        if (micOk) startFeed(MicFeed(), BeforeAfter.create(appContext)) else set(State(Status.NO_PERMISSION))
    }

    /** Runs the check on an audio file instead of the microphone, playing it aloud. */
    fun useFile(uri: Uri) {
        if (callKey == null) return
        // The checks hear the original; the user hears the version chosen on the call screen.
        val n = BeforeAfter.create(appContext)
        startFeed(FileFeed(appContext, uri, play = true, process = n::push), n)
    }

    fun stop() {
        feed?.stop()
        worker?.interrupt()
        feed = null; worker = null; callKey = null; noise = null
        listener?.clear(); listener = null
        main.removeCallbacksAndMessages(null)
        main.post { state = State(); listeners.toList().forEach { it.onScamState(state) } }
    }

    private fun startFeed(f: AudioFeed, n: BeforeAfter) {
        feed?.stop()
        noise = n
        val previous = worker
        feed = f
        val langs = SpeechModel.bundled(appContext)
        if (langs.isEmpty()) { update { it.copy(status = Status.NO_MODEL) }; return }
        update { it.copy(status = Status.LOADING, error = null) }
        worker = Thread({
            previous?.join(2_000)
            try {
                val recs = langs.associateWith { SpeechModel.recognizer(appContext, it) }
                try {
                    update { it.copy(status = if (f is FileFeed) Status.PLAYING_FILE else Status.LISTENING, languages = langs.map { l -> l.label }) }
                    var lastNoAudio = false
                    f.run { buf, count ->
                        val l = listener ?: return@run
                        SpeechModel.feed(recs, buf, count, l)
                        if (f is MicFeed) {
                            if (f.silentSeconds == 0.0) n.push(buf, count) // shown, not played
                            val silent = f.silentSeconds >= 6
                            if (silent != lastNoAudio) {
                                lastNoAudio = silent
                                update { it.copy(status = if (silent) Status.NO_AUDIO else Status.LISTENING) }
                            }
                        }
                    }
                    listener?.let { SpeechModel.finish(recs, it) }
                } finally {
                    recs.values.forEach { it.close() }
                }
                if (f is FileFeed && feed === f) update { it.copy(status = Status.FILE_DONE) }
            } catch (e: Exception) {
                Log.w("ScamCallSession", "speech check stopped", e)
                if (feed === f) update { it.copy(status = Status.ERROR, error = e.message) }
            }
        }, "scam-speech").also { it.start() }
    }

    private fun onMatch(best: ScamListener.Best) {
        update { it.copy(best = best) }
        if (best.level != Level.HIGH || alerted) return
        alerted = true
        val ctx = appContext
        val caller = number
        main.post { vibrate(ctx) }
        scheduleFamily(ctx, caller, best)
        if (Prefs.autoEndScamOn(ctx) && !callerIsContact) {
            update { it.copy(autoEnding = true) }
            main.postDelayed({ CallManager.hangUp() }, AUTO_END_DELAY_MS)
        }
    }

    /** By default favourites are alerted only if the call is still going [FamilyPolicy.DELAY_MS] later (setting: 20 s, 10 s or at once). */
    private fun scheduleFamily(ctx: Context, caller: String?, best: ScamListener.Best) {
        if (!Prefs.familyAlertsOn(ctx)) return
        if (FamilyAlert.favourites(ctx).isEmpty()) { update { it.copy(family = Family.NoFavourites) }; return }
        val key = callKey
        val send = { stayed: Boolean ->
            Thread {
                val detected = (state.best ?: best).categories.joinToString(", ") { it.label }
                val family = when (val o = FamilyAlert.send(ctx, caller, detected, stayed)) {
                    is FamilyAlert.Outcome.Sent -> Family.Sent(o.count)
                    is FamilyAlert.Outcome.Skipped -> Family.Skipped(o.reason)
                }
                update { it.copy(family = family) }
            }.start()
        }
        val delay = Prefs.familyDelayMs(ctx)
        if (delay == 0L) { send(false); return }
        update { it.copy(family = Family.Pending(delay / 1000)) }
        // stop() clears pending callbacks when the call ends, so a call ended in time sends nothing.
        main.postDelayed({ if (callKey == key) send(true) }, delay)
    }

    private fun vibrate(ctx: Context) {
        ctx.getSystemService(Vibrator::class.java)
            ?.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 300, 150, 300), -1))
    }

    const val AUTO_END_DELAY_MS = 4_000L
}
