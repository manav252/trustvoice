package com.trustvoice.app.call

import android.os.Bundle
import android.telecom.Call
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import com.trustvoice.app.R
import com.trustvoice.app.spam.CallerCheck
import com.trustvoice.app.spam.SpamDecider
import com.trustvoice.app.spam.SpamStore

class InCallActivity : AppCompatActivity(), CallManager.Listener {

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

    override fun onStart() { super.onStart(); CallManager.register(this) }
    override fun onStop() { CallManager.unregister(this); super.onStop() }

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
        }
        val s = call.details.state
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
    }
}
