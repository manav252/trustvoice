package com.trustvoice.noisecleaner

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.trustvoice.app.audio.LiveFilter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * The strong noise filter, the same one as on the web page: DPDFNet (Ceva, Apache-2.0; arXiv
 * 2512.16420), variant dpdfnet4, 2.8M parameters, 16 kHz, made for live sound. ONNX Runtime (MIT)
 * runs it, one 10 ms step at a time. [push] gives back as many samples as it gets, [delay] samples
 * (60 ms) late. Audio stays in memory. Not thread-safe; [close] frees the network's memory.
 */
class StrongFilter(private val session: OrtSession) : LiveFilter, AutoCloseable {
    override val delay = DELAY

    /** How many times faster than real time the filter has run so far. */
    @Volatile var speed = 0.0
        private set
    private var spent = 0L
    private var heard = 0L

    private val env = OrtEnvironment.getEnvironment()
    private val spec = floats(2 * BINS)
    private val specIn = OnnxTensor.createTensor(env, spec, longArrayOf(1, 1, BINS.toLong(), 2))
    private val firstState: OnnxTensor
    private var last: OrtSession.Result? = null // its second value is the network's memory

    private val buf = FloatArray(WIN)
    private var filled = 0
    private val tail = FloatArray(HOP)
    private val shaped = FloatArray(WIN)
    private val spectrum = FloatArray(2 * BINS)

    // Clean samples not handed out yet. The zeros at the start cover the wait for a full window.
    private val ready = FloatArray(WAIT + 2 * WIN)
    private var waiting = WAIT

    init {
        val meta = session.metadata.customMetadata
        val state = floats(meta.getValue("state_size").toInt())
        for (key in listOf("erb_norm_init", "spec_norm_init")) meta.getValue(key).split(",").forEach { state.put(it.trim().toFloat()) }
        state.rewind()
        firstState = OnnxTensor.createTensor(env, state, longArrayOf(state.capacity().toLong()))
    }

    override fun push(x: FloatArray): FloatArray {
        val start = System.nanoTime()
        val out = FloatArray(x.size)
        var o = 0
        var i = 0
        while (i < x.size) {
            // In pieces of at most one hop, so `ready` never overflows.
            val n = minOf(WIN - filled, x.size - i, HOP)
            x.copyInto(buf, filled, i, i + n)
            filled += n; i += n
            if (filled == WIN) { frame(); buf.copyInto(buf, 0, HOP, WIN); filled = HOP }
            ready.copyInto(out, o, 0, n)
            ready.copyInto(ready, 0, n, waiting)
            waiting -= n; o += n
        }
        spent += System.nanoTime() - start
        heard += x.size
        speed = heard / 16_000.0 / (spent / 1e9)
        return out
    }

    private fun frame() {
        for (i in 0 until WIN) shaped[i] = buf[i] * WINDOW[i]
        // Direct transforms: 320 is not a power of two, and 161 x 320 products are cheap here.
        for (k in 0 until BINS) {
            var re = 0f; var im = 0f; var a = 0
            for (i in 0 until WIN) { re += shaped[i] * COS[a]; im -= shaped[i] * SIN[a]; a += k; if (a >= WIN) a -= WIN }
            spectrum[2 * k] = re; spectrum[2 * k + 1] = im
        }
        spec.rewind(); spec.put(spectrum); spec.rewind()
        val state = last?.get(1) as OnnxTensor? ?: firstState
        val result = session.run(mapOf("spec" to specIn, "state_in" to state))
        last?.close()
        last = result
        (result.get(0) as OnnxTensor).floatBuffer.get(spectrum)
        for (i in 0 until WIN) {
            var s = spectrum[0] + (if (i and 1 == 1) -1 else 1) * spectrum[2 * (BINS - 1)]
            var a = i
            for (k in 1 until BINS - 1) { s += 2 * (spectrum[2 * k] * COS[a] - spectrum[2 * k + 1] * SIN[a]); a += i; if (a >= WIN) a -= WIN }
            s = s / WIN * WINDOW[i]
            if (i < HOP) ready[waiting + i] = tail[i] + s else tail[i - HOP] = s
        }
        waiting += HOP
    }

    override fun close() { last?.close(); last = null; firstState.close(); specIn.close() }

    companion object {
        const val MODEL = "dpdfnet4.onnx"
        private const val WIN = 320
        private const val HOP = 160
        private const val BINS = 161
        private const val WAIT = WIN
        private const val DELAY = 640 + WAIT // the network itself answers 640 samples late
        private val COS = FloatArray(WIN) { cos(2 * PI * it / WIN).toFloat() }
        private val SIN = FloatArray(WIN) { sin(2 * PI * it / WIN).toFloat() }
        private val WINDOW = FloatArray(WIN) { val s = sin(PI / 2 * (it + 0.5) / HOP); sin(PI / 2 * s * s).toFloat() }

        private fun floats(n: Int): FloatBuffer = ByteBuffer.allocateDirect(4 * n).order(ByteOrder.nativeOrder()).asFloatBuffer()

        private var shared: OrtSession? = null

        /** Takes up to a second the first time. The network is loaded once and shared by all filters. */
        @Synchronized fun load(model: () -> ByteArray): OrtSession = shared ?: run {
            val options = OrtSession.SessionOptions().apply { setIntraOpNumThreads(1); setInterOpNumThreads(1) }
            OrtEnvironment.getEnvironment().createSession(model(), options).also { shared = it }
        }
    }
}
