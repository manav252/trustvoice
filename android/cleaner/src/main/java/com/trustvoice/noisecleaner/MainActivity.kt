package com.trustvoice.noisecleaner

import android.Manifest
import android.media.AudioTrack
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.materialswitch.MaterialSwitch
import com.trustvoice.app.audio.BeforeAfter
import com.trustvoice.app.audio.BeforeAfter.Version
import com.trustvoice.app.audio.SpectrogramView
import com.trustvoice.app.speech.AudioFeed
import com.trustvoice.app.speech.FileFeed
import com.trustvoice.app.speech.MicFeed
import com.trustvoice.app.speech.hasHeadphones
import com.trustvoice.app.speech.speechPlayer
import java.io.File
import kotlin.math.roundToInt

/**
 * Cleans a recording or the microphone in real time and shows the sound before and after. Files
 * repeat until stopped, so the versions can be compared by ear.
 * Nothing leaves the phone; the microphone's last seconds are kept in memory only, to be played back.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var view: SpectrogramView
    private lateinit var status: TextView
    private lateinit var level: TextView
    private lateinit var stop: Button
    private lateinit var hear: MaterialButtonToggleGroup
    @Volatile private var addNoise = false
    private var job: Job? = null
    private var filter: StrongFilter? = null
    private val main = Handler(Looper.getMainLooper())

    /** One running source. [recorded]: the microphone without headphones, to be played on stop. */
    private class Job(val feed: AudioFeed, val recorded: Recording?) {
        @Volatile var running = true
        lateinit var thread: Thread
        fun end() { running = false; feed.stop() }
    }

    private val pickFile = registerForActivityResult(ActivityResultContracts.OpenDocument()) { if (it != null) playFile(it) }
    private val askMic = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) useMicrophone() else status.setText(R.string.mic_denied)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)
        view = findViewById(R.id.spectrograms)
        status = findViewById(R.id.status)
        level = findViewById(R.id.level)
        stop = findViewById(R.id.stop)
        hear = findViewById(R.id.hear)
        view.panels = listOf(
            Version.BEFORE to getString(R.string.before_title),
            Version.AFTER to getString(R.string.after_title),
        )
        hear.addOnButtonCheckedListener { _, _, checked -> if (checked) view.source?.hear = chosen() }
        findViewById<MaterialSwitch>(R.id.addNoise).setOnCheckedChangeListener { _, on -> addNoise = on }
        val sample = findViewById<Button>(R.id.sample)
        if (assets.list("")?.contains(SAMPLE) == true) sample.setOnClickListener { playSample() } else sample.visibility = View.GONE
        findViewById<Button>(R.id.file).setOnClickListener { pickFile.launch(arrayOf("audio/*")) }
        findViewById<Button>(R.id.mic).setOnClickListener { askMic.launch(Manifest.permission.RECORD_AUDIO) }
        stop.setOnClickListener { stopPressed() }
        loadFilter()
    }

    /** The sources can be used once the filter is in memory. */
    private fun loadFilter() {
        val sources = listOf(R.id.sample, R.id.file, R.id.mic).map { findViewById<View>(it) }
        sources.forEach { it.isEnabled = false }
        status.setText(R.string.loading)
        val assets = applicationContext.assets
        Thread({
            val problem = try {
                StrongFilter.load { assets.open(StrongFilter.MODEL).use { it.readBytes() } }
                null
            } catch (e: Throwable) { e.message ?: e.javaClass.simpleName } // a missing library is an Error
            runOnUiThread {
                sources.forEach { it.isEnabled = problem == null }
                status.text = if (problem == null) getString(if (findViewById<View>(R.id.sample).visibility == View.VISIBLE) R.string.idle else R.string.idle_no_sample) else getString(R.string.no_filter, problem)
            }
        }, "load filter").start()
    }

    override fun onResume() { super.onResume(); main.post(showLevels) }
    override fun onPause() { main.removeCallbacks(showLevels); super.onPause() }
    override fun onStop() { halt(); super.onStop() }

    private fun chosen() = when (hear.checkedButtonId) {
        R.id.hearBefore -> Version.BEFORE
        else -> Version.AFTER
    }

    private fun halt() {
        job?.end()
        job = null
        stop.visibility = View.GONE
    }

    private fun stopPressed() {
        val recording = job?.recorded
        halt()
        status.setText(R.string.stopped)
        val heard = recording?.all() ?: return
        if (heard.isNotEmpty()) play(R.string.playing_back, noise = false) { process -> SamplesFeed(heard, process) }
    }

    private fun playSample() {
        // MediaExtractor needs a real file; assets are packed inside the app
        val copy = File(cacheDir, SAMPLE)
        assets.open(SAMPLE).use { from -> copy.outputStream().use { from.copyTo(it) } }
        playFile(Uri.fromFile(copy))
    }

    private fun playFile(uri: Uri) = play(R.string.playing) { process ->
        FileFeed(applicationContext, uri, play = true, bufferSeconds = BUFFER_S, process = process)
    }

    /** Plays a source again and again until stopped. */
    private fun play(message: Int, noise: Boolean = true, make: ((ShortArray, Int) -> ShortArray) -> AudioFeed) {
        val test = TestNoise()
        start(message, null) { ba ->
            val process = { x: ShortArray, n: Int -> if (noise && addNoise) ba.push(test.add(x, n), n) else ba.push(x, n) }
            make(process) to { _, _ -> }
        }
    }

    private fun useMicrophone() {
        val headphones = hasHeadphones(this)
        val out = if (headphones) speechPlayer(0.0) else null
        val recording = if (headphones) null else Recording(KEEP_S * 16_000)
        val test = TestNoise()
        start(if (headphones) R.string.mic_headphones else R.string.mic_speaker, recording, { out?.release() }) { ba ->
            MicFeed(blockSize = 256) to { x, n ->
                val y = if (addNoise) test.add(x, n) else x
                recording?.add(y, n)
                val heard = ba.push(y, n)
                out?.write(heard, 0, heard.size, AudioTrack.WRITE_NON_BLOCKING)
            }
        }
        if (!headphones) stop.setText(R.string.stop_and_listen)
    }

    private fun start(message: Int, recording: Recording?, cleanUp: () -> Unit = {}, make: (BeforeAfter) -> Pair<AudioFeed, (ShortArray, Int) -> Unit>) {
        val previous = job?.thread
        halt()
        val strong = StrongFilter(StrongFilter.load { error("not loaded") })
        val ba = BeforeAfter(strong).apply { hear = chosen() }
        filter = strong
        val (feed, consumer) = make(ba)
        val j = Job(feed, recording)
        job = j
        view.source = ba
        status.setText(message)
        stop.setText(R.string.stop)
        stop.visibility = View.VISIBLE
        j.thread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO) // so other apps don't delay the sound
            previous?.join(2_000)
            val problem = try {
                while (j.running) feed.run(consumer)
                null
            } catch (e: Exception) { e.message ?: e.javaClass.simpleName } finally { cleanUp(); strong.close() }
            if (problem != null) runOnUiThread {
                if (job === j) { halt(); status.text = getString(R.string.failed, problem) }
            }
        }, "cleaner").also { it.start() }
    }

    /** Twice a second: how loud the pauses are before and after, and a hint when there is no noise. */
    private val showLevels = object : Runnable {
        override fun run() {
            view.source?.volumes()?.let { (before, after) ->
                val noNoise = before.quiet < SILENT_DB || before.loud - before.quiet > NO_NOISE_GAP_DB
                level.text = if (noNoise) getString(if (addNoise) R.string.adding_noise else R.string.no_noise)
                else getString(R.string.levels, before.quiet.roundToInt(), after.quiet.roundToInt(), (before.quiet - after.quiet).roundToInt()) +
                    "\n" + (filter?.speed ?: 0.0).let { getString(if (it < 1.2) R.string.too_slow else R.string.speed, it) }
            }
            main.postDelayed(this, 500)
        }
    }

    private companion object {
        const val SAMPLE = "windy_voice.wav"
        const val BUFFER_S = 0.12
        const val KEEP_S = 20
        // Speech recorded in a quiet room has pauses this quiet, or this far below the voice.
        const val SILENT_DB = -58
        const val NO_NOISE_GAP_DB = 40
    }
}
