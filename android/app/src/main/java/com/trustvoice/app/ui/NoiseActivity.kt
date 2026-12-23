package com.trustvoice.app.ui

import android.Manifest
import android.media.AudioTrack
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.trustvoice.app.R
import com.trustvoice.app.audio.BeforeAfter
import com.trustvoice.app.audio.NoisePanel
import com.trustvoice.app.speech.AudioFeed
import com.trustvoice.app.speech.FileFeed
import com.trustvoice.app.speech.MicFeed
import com.trustvoice.app.speech.hasHeadphones
import com.trustvoice.app.speech.speechPlayer

/** Real-time noise reduction on an audio file or the microphone, with before and after. */
class NoiseActivity : AppCompatActivity() {
    private lateinit var panel: NoisePanel
    private lateinit var status: TextView
    private lateinit var stop: Button
    private var feed: AudioFeed? = null
    private var worker: Thread? = null

    private val pickAudio = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> if (uri != null) playFile(uri) }
    private val askMic = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) useMic() else status.setText(R.string.noise_no_mic)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_noise)
        setTitle(R.string.noise_title)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        panel = findViewById(R.id.noise)
        status = findViewById(R.id.noiseStatus)
        stop = findViewById(R.id.noiseStop)
        status.setText(R.string.noise_idle)
        findViewById<Button>(R.id.noiseFile).setOnClickListener { pickAudio.launch(arrayOf("audio/*")) }
        findViewById<Button>(R.id.noiseMic).setOnClickListener { askMic.launch(Manifest.permission.RECORD_AUDIO) }
        stop.setOnClickListener { halt(); status.setText(R.string.noise_done) }
    }

    override fun onSupportNavigateUp(): Boolean { finish(); return true }
    override fun onStop() { halt(); super.onStop() }

    private fun halt() {
        feed?.stop(); feed = null
        stop.visibility = View.GONE
    }

    private fun playFile(uri: Uri) = start(R.string.noise_playing, true) { ba ->
        FileFeed(applicationContext, uri, play = true, bufferSeconds = 0.12, process = ba::push) to { _, _ -> }
    }

    private fun useMic() {
        val hear = hasHeadphones(this)
        val out = if (hear) speechPlayer(0.0) else null
        start(if (hear) R.string.noise_mic_headphones else R.string.noise_mic_silent, hear, { out?.release() }) { ba ->
            MicFeed(blockSize = 256) to { x, n ->
                val y = ba.push(x, n)
                out?.write(y, 0, y.size, AudioTrack.WRITE_NON_BLOCKING)
            }
        }
    }

    private fun start(message: Int, hearing: Boolean, cleanUp: () -> Unit = {}, make: (BeforeAfter) -> Pair<AudioFeed, (ShortArray, Int) -> Unit>) {
        halt()
        val previous = worker
        val ba = BeforeAfter.create(applicationContext)
        val (f, consumer) = make(ba)
        feed = f
        panel.show(ba)
        panel.setHearing(hearing)
        status.setText(message)
        stop.visibility = View.VISIBLE
        worker = Thread({
            previous?.join(2_000)
            val problem = try { f.run(consumer); null } catch (e: Exception) { e.message ?: e.javaClass.simpleName } finally { cleanUp() }
            runOnUiThread {
                if (feed !== f) return@runOnUiThread
                halt()
                status.text = if (problem == null) getString(R.string.noise_done) else getString(R.string.noise_error, problem)
            }
        }, "noise").also { it.start() }
    }
}
