package com.trustvoice.app.call

import android.os.Bundle
import android.telecom.Call
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import com.trustvoice.app.R
import com.trustvoice.app.audio.NoisePanel
import com.trustvoice.app.scam.ScamPhraseMatcher
import com.trustvoice.app.spam.CallerCheck
import com.trustvoice.app.spam.SpamDecider
import com.trustvoice.app.spam.SpamStore
import com.trustvoice.app.util.ContactLookup
import com.trustvoice.app.util.Prefs

class InCallActivity : AppCompatActivity(), CallManager.Listener, ScamCallSession.Listener {

    private lateinit var name: TextView
    private lateinit var label: TextView
    private lateinit var state: TextView
    private lateinit var answer: Button
    private lateinit var mute: MaterialButton
    private lateinit var speaker: MaterialButton
    private lateinit var block: Button
    private var muted = false
    private var speakerOn = false
    private var checkedNumber: String? = null
    private lateinit var scamBadge: TextView
    private lateinit var scamText: TextView
    private lateinit var scamWarning: TextView
    private lateinit var scamFile: Button
    private lateinit var addContact: Button
    private lateinit var noise: NoisePanel
    private val pickAudio = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) ScamCallSession.useFile(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setShowWhenLocked(true)
        setTurnScreenOn(true)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_in_call)
        name = findViewById(R.id.callerName)
        label = findViewById(R.id.callerLabel)
        state = findViewById(R.id.callState)
        answer = findViewById(R.id.answer)
        mute = findViewById(R.id.mute)
        speaker = findViewById(R.id.speaker)
        block = findViewById(R.id.blockReport)
        scamBadge = findViewById(R.id.scamBadge)
        scamText = findViewById(R.id.scamText)
        scamWarning = findViewById(R.id.scamWarning)
        scamFile = findViewById(R.id.scamFile)
        scamFile.setOnClickListener { pickAudio.launch(arrayOf("audio/*")) }
        noise = findViewById(R.id.noise)
        addContact = findViewById(R.id.addContact)
        addContact.setOnClickListener {
            CallManager.number(CallManager.current)?.let { startActivity(ContactLookup.addContactIntent(it)) }
        }

        answer.setOnClickListener { CallManager.answer() }
        findViewById<Button>(R.id.hangUp).setOnClickListener { CallManager.hangUp() }
        mute.setOnClickListener { muted = !muted; CallManager.setMuted(muted); mute.isChecked = muted }
        speaker.setOnClickListener { speakerOn = !speakerOn; CallManager.setSpeaker(speakerOn); speaker.isChecked = speakerOn }
        block.setOnClickListener {
            val n = CallManager.number(CallManager.current)
            val store = SpamStore.get(this)
            if (store.block(n, "Reported from call screen")) {
                store.report(n, null)
                CallManager.hangUp()
            }
        }
    }

    override fun onStart() { super.onStart(); CallManager.register(this); ScamCallSession.register(this) }
    override fun onStop() { ScamCallSession.unregister(this); CallManager.unregister(this); super.onStop() }

    override fun onScamState(state: ScamCallSession.State) {
        val active = CallManager.state(CallManager.current) == Call.STATE_ACTIVE
        val on = Prefs.scamCallCheckOn(this)
        scamFile.visibility = if (active && on) View.VISIBLE else View.GONE
        val playing = state.status == ScamCallSession.Status.PLAYING_FILE || state.status == ScamCallSession.Status.FILE_DONE
        noise.show(ScamCallSession.noise)
        noise.setHearing(playing)
        noise.visibility = if (active && (playing || state.status == ScamCallSession.Status.LISTENING)) View.VISIBLE else View.GONE
        val best = state.best
        val level = best?.level
        scamBadge.text = getString(
            when {
                level == ScamPhraseMatcher.Level.HIGH -> R.string.scam_badge_high
                level == ScamPhraseMatcher.Level.LOW -> R.string.scam_badge_low
                !on -> R.string.scam_badge_off
                state.status == ScamCallSession.Status.LISTENING || state.status == ScamCallSession.Status.PLAYING_FILE -> R.string.scam_badge_listening
                else -> R.string.scam_badge_ready
            }
        )
        val danger = level == ScamPhraseMatcher.Level.HIGH
        scamBadge.setTextColor(getColor(if (level != null) R.color.warn else R.color.text_secondary))
        val status = when (state.status) {
            ScamCallSession.Status.OFF -> if (on) "" else getString(R.string.scam_off)
            ScamCallSession.Status.LOADING -> getString(R.string.scam_loading)
            ScamCallSession.Status.LISTENING -> getString(R.string.scam_listening, state.languages.joinToString(" and "))
            ScamCallSession.Status.NO_AUDIO -> getString(R.string.scam_no_audio)
            ScamCallSession.Status.PLAYING_FILE -> getString(R.string.scam_playing)
            ScamCallSession.Status.FILE_DONE -> getString(R.string.scam_file_done)
            ScamCallSession.Status.NO_PERMISSION -> getString(R.string.scam_no_permission)
            ScamCallSession.Status.NO_MODEL -> getString(R.string.scam_no_model)
            ScamCallSession.Status.ERROR -> getString(R.string.scam_error, state.error ?: "unknown error")
        }
        val found = best?.let { (it.categories.map { c -> c.label } + it.reasons).joinToString(". ", postfix = ".") }
        val heard = state.heard.map { (lang, text) -> getString(R.string.scam_heard, "[$lang] $text") }
        scamText.text = (listOfNotNull(found, status.ifEmpty { null }) + heard).joinToString("\n")
        scamWarning.visibility = if (danger) View.VISIBLE else View.GONE
        if (danger && best != null) {
            val lines = mutableListOf(getString(R.string.scam_warning, best.categories.joinToString(", ") { it.label }))
            when (val f = state.family) {
                is ScamCallSession.Family.Pending -> lines += getString(R.string.scam_alert_pending, f.seconds)
                is ScamCallSession.Family.Sent ->
                    lines += if (f.count > 0) getString(R.string.scam_alert_sent, f.count) else getString(R.string.scam_alert_none)
                is ScamCallSession.Family.Skipped -> lines += getString(R.string.scam_alert_skipped, f.reason)
                ScamCallSession.Family.NoFavourites -> lines += getString(R.string.scam_alert_none)
                ScamCallSession.Family.None -> Unit
            }
            if (state.autoEnding) lines += getString(R.string.scam_auto_ending)
            scamWarning.text = lines.joinToString("\n\n")
        }
    }

    override fun onCallChanged(call: Call?) {
        if (call == null) { finish(); return }
        val number = CallManager.number(call)
        if (number != checkedNumber) {
            checkedNumber = number
            val caller = CallerCheck.check(this, number)
            name.text = caller.name ?: number ?: getString(R.string.unknown_caller)
            label.text = CallerCheck.label(caller)
            val warn = caller.verdict.action != SpamDecider.Action.ALLOW
            label.setTextColor(getColor(if (warn) R.color.warn else R.color.text_secondary))
            // TRAI 1600/140 numbers and contacts cannot be blocked from here.
            block.visibility = if (caller.verdict.seriesLabel == null && caller.name == null) View.VISIBLE else View.GONE
            addContact.visibility = if (caller.name == null && !number.isNullOrBlank()) View.VISIBLE else View.GONE
        }
        val s = CallManager.state(call)
        state.text = getString(
            when (s) {
                Call.STATE_RINGING -> R.string.state_ringing
                Call.STATE_DIALING, Call.STATE_CONNECTING -> R.string.state_dialing
                Call.STATE_ACTIVE -> R.string.state_active
                Call.STATE_HOLDING -> R.string.state_holding
                Call.STATE_DISCONNECTED -> R.string.state_ended
                else -> R.string.state_other
            }
        )
        answer.visibility = if (s == Call.STATE_RINGING) View.VISIBLE else View.GONE
        if (s == Call.STATE_DISCONNECTED) finish()
        onScamState(ScamCallSession.state)
    }
}
