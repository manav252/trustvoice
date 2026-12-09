package com.trustvoice.app.voice

/**
 * On-device AI-voice (synthetic speech) detector.
 *
 * The plan: a small model exported from the TrustVoice research code, run with an on-device
 * runtime on 16 kHz mono windows, giving a verdict within the first five seconds of speech.
 * Audio stays in memory and is dropped after scoring.
 *
 * Not wired in yet: Android gives third-party apps no access to the caller's audio on regular SIM
 * calls, and the route for getting that audio (speakerphone, in-app calls or a partner build) is a
 * later decision. Until then [Unavailable] is used and the UI says so.
 */
interface SyntheticVoiceDetector {
    enum class Verdict { HUMAN, UNSURE, SYNTHETIC }

    data class Result(val verdict: Verdict, val chanceSynthetic: Float, val secondsAnalysed: Float)

    val isAvailable: Boolean

    /** Score one window of 16 kHz mono PCM in [-1, 1]. */
    fun score(pcm16k: FloatArray): Result?

    object Unavailable : SyntheticVoiceDetector {
        override val isAvailable = false
        override fun score(pcm16k: FloatArray): Result? = null
    }
}
