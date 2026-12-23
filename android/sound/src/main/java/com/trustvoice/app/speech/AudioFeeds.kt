package com.trustvoice.app.speech

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaRecorder
import android.net.Uri
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Sources of 16 kHz mono 16-bit audio for the speech recogniser. Audio stays in memory: each
 * block goes to the consumer and is then dropped. Nothing is written to storage.
 */
interface AudioFeed {
    /** Blocks until the audio ends or [stop] is called. */
    fun run(consumer: (ShortArray, Int) -> Unit)
    fun stop()
}

/** A started 16 kHz mono player. Writing blocks once [bufferSeconds] of audio are waiting. */
fun speechPlayer(bufferSeconds: Double): AudioTrack = AudioTrack.Builder()
    .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
    .setAudioFormat(AudioFormat.Builder().setSampleRate(16_000).setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
        .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
    .setTransferMode(AudioTrack.MODE_STREAM)
    .setBufferSizeInBytes(maxOf((bufferSeconds * 32_000).toInt(),
        AudioTrack.getMinBufferSize(16_000, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)))
    .build().also { it.play() }

/** Playing the microphone through the loudspeaker would howl; with headphones it is safe. */
fun hasHeadphones(context: Context): Boolean =
    context.getSystemService(AudioManager::class.java).getDevices(AudioManager.GET_DEVICES_OUTPUTS).any {
        it.type in setOf(
            AudioDeviceInfo.TYPE_WIRED_HEADSET, AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
            AudioDeviceInfo.TYPE_USB_HEADSET, AudioDeviceInfo.TYPE_BLUETOOTH_A2DP,
        )
    }

/**
 * The phone's microphone. On a SIM call Android normally gives ordinary apps silence while the
 * call is active (only system apps with CAPTURE_AUDIO_OUTPUT, or accessibility services, may
 * capture), so [silentSeconds] lets the caller tell the user when no audio is arriving.
 */
class MicFeed(private val blockSize: Int = 1_600) : AudioFeed { // 0.1 s
    @Volatile private var running = true
    @Volatile var silentSeconds = 0.0
        private set

    @SuppressLint("MissingPermission") // checked by the caller
    override fun run(consumer: (ShortArray, Int) -> Unit) {
        val min = AudioRecord.getMinBufferSize(16_000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, 16_000, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT, maxOf(min, 3_200 * 2),
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) { rec.release(); throw IllegalStateException("microphone unavailable") }
        val buf = ShortArray(blockSize)
        try {
            rec.startRecording()
            while (running) {
                val n = rec.read(buf, 0, buf.size)
                if (n <= 0) continue
                var peak = 0
                for (i in 0 until n) peak = maxOf(peak, abs(buf[i].toInt()))
                silentSeconds = if (peak < 30) silentSeconds + n / 16_000.0 else 0.0
                consumer(buf, n)
            }
        } finally {
            rec.stop()
            rec.release()
        }
    }

    override fun stop() { running = false }
}

/**
 * Decodes an audio file (WAV, MP3, M4A, OGG, AMR…) to 16 kHz mono. With [play], it also plays
 * the audio aloud at real speed, so a demo shows the check working as the words are heard.
 * [process] changes what is played (noise reduction); the consumer always gets the original.
 */
class FileFeed(
    private val context: Context,
    private val uri: Uri,
    private val play: Boolean,
    private val bufferSeconds: Double = 0.5,
    private val process: ((ShortArray, Int) -> ShortArray)? = null,
) : AudioFeed {
    @Volatile private var running = true

    override fun run(consumer: (ShortArray, Int) -> Unit) {
        val ex = MediaExtractor()
        ex.setDataSource(context, uri, null)
        val track = (0 until ex.trackCount).firstOrNull {
            ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
        } ?: run { ex.release(); throw IllegalArgumentException("no audio track in this file") }
        ex.selectTrack(track)
        val fmt = ex.getTrackFormat(track)
        val codec = MediaCodec.createDecoderByType(fmt.getString(MediaFormat.KEY_MIME)!!)
        codec.configure(fmt, null, null, 0)
        codec.start()
        val out = if (play) speechPlayer(bufferSeconds) else null

        var rate = fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        var channels = fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
        var floatPcm = false
        var resampler = Resampler(rate)
        val info = MediaCodec.BufferInfo()
        var inputDone = false
        try {
            while (running) {
                if (!inputDone) {
                    val i = codec.dequeueInputBuffer(10_000)
                    if (i >= 0) {
                        val n = ex.readSampleData(codec.getInputBuffer(i)!!, 0)
                        if (n < 0) {
                            codec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(i, 0, n, ex.sampleTime, 0)
                            ex.advance()
                        }
                    }
                }
                val o = codec.dequeueOutputBuffer(info, 10_000)
                if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    val f = codec.outputFormat
                    rate = f.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                    channels = f.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                    floatPcm = f.containsKey(MediaFormat.KEY_PCM_ENCODING) &&
                        f.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_FLOAT
                    resampler = Resampler(rate)
                } else if (o >= 0) {
                    val bb = codec.getOutputBuffer(o)!!.order(ByteOrder.nativeOrder())
                    bb.position(info.offset)
                    bb.limit(info.offset + info.size)
                    val mono = if (floatPcm) {
                        val fb = bb.asFloatBuffer()
                        FloatArray(fb.remaining() / channels) { k -> (0 until channels).sumOf { c -> fb.get(k * channels + c).toDouble() }.toFloat() / channels }
                    } else {
                        val sb = bb.asShortBuffer()
                        FloatArray(sb.remaining() / channels) { k -> (0 until channels).sumOf { c -> sb.get(k * channels + c).toDouble() }.toFloat() / channels / 32768f }
                    }
                    codec.releaseOutputBuffer(o, false)
                    val y = resampler.push(mono)
                    if (y.isNotEmpty()) {
                        val s = ShortArray(y.size) { (y[it].coerceIn(-1f, 1f) * 32767f).roundToInt().toShort() }
                        val heard = process?.invoke(s, s.size) ?: s
                        out?.write(heard, 0, heard.size) // blocks: paces the check at real speed while playing
                        consumer(s, s.size)
                    }
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                }
            }
        } finally {
            codec.stop(); codec.release(); ex.release()
            out?.let { it.stop(); it.release() }
        }
    }

    override fun stop() { running = false }
}
