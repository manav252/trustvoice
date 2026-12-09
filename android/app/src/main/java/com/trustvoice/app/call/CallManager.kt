package com.trustvoice.app.call

import android.telecom.Call
import android.telecom.CallAudioState
import android.telecom.InCallService
import android.telecom.VideoProfile

/** Holds the live call handed to us by Telecom and lets the in-call screen act on it. */
object CallManager {
    interface Listener {
        fun onCallChanged(call: Call?)
    }

    var service: InCallService? = null
    var current: Call? = null
        private set
    private val listeners = mutableSetOf<Listener>()

    private val callback = object : Call.Callback() {
        override fun onStateChanged(call: Call, state: Int) = notifyListeners()
        override fun onDetailsChanged(call: Call, details: Call.Details) = notifyListeners()
    }

    fun add(call: Call) {
        current?.unregisterCallback(callback)
        current = call
        call.registerCallback(callback)
        notifyListeners()
    }

    fun remove(call: Call) {
        call.unregisterCallback(callback)
        if (current == call) current = null
        notifyListeners()
    }

    fun answer() = current?.answer(VideoProfile.STATE_AUDIO_ONLY)

    fun hangUp() {
        val c = current ?: return
        if (state(c) == Call.STATE_RINGING) c.reject(false, null) else c.disconnect()
    }

    fun setMuted(muted: Boolean) = service?.setMuted(muted)

    fun setSpeaker(on: Boolean) =
        service?.setAudioRoute(if (on) CallAudioState.ROUTE_SPEAKER else CallAudioState.ROUTE_EARPIECE)

    fun number(call: Call?): String? = call?.details?.handle?.schemeSpecificPart

    /** Call state on every supported version (Call.Details.getState needs Android 12). */
    @Suppress("DEPRECATION")
    fun state(call: Call?): Int? = when {
        call == null -> null
        android.os.Build.VERSION.SDK_INT >= 31 -> call.details.state
        else -> call.state
    }

    fun register(l: Listener) { listeners += l; l.onCallChanged(current) }
    fun unregister(l: Listener) { listeners -= l }
    private fun notifyListeners() {
        service?.let { ScamCallSession.sync(it, current) } ?: ScamCallSession.stop()
        listeners.toList().forEach { it.onCallChanged(current) }
    }
}
