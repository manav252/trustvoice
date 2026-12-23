package com.trustvoice.app.audio

import android.content.Context
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Runs live 16 kHz audio through the noise filter and keeps the last seconds of the spectrogram
 * before and after, on the same time axis and the same fixed level scale. [push] is called by one
 * audio thread; the screen reads [history] from another. Only spectrogram levels are kept, never audio.
 */
class BeforeAfter(private val filter: NoiseFilter) {
    /** Which version [push] returns to be played. The change fades over one hop (16 ms). */
    @Volatile var playAfter = true

    private val pending = FloatArray(NoiseFilter.HOP)
    private var filled = 0
    private var delayed = FloatArray(NoiseFilter.HOP)
    private var share = 1f
    private val before = Spectrum()
    private val after = Spectrum()

    private val levels = Array(2) { ByteArray(COLUMNS * Spectrum.BINS) }
    private var next = 0
    var columns = 0L
        private set

    fun push(x: ShortArray, n: Int): ShortArray {
        val out = ShortArray((filled + n) / NoiseFilter.HOP * NoiseFilter.HOP)
        var o = 0
        for (i in 0 until n) {
            pending[filled++] = x[i] / 32768f
            if (filled < NoiseFilter.HOP) continue
            filled = 0
            val clean = filter.push(pending)
            val target = if (playAfter) 1f else 0f
            for (k in clean.indices) {
                val s = share + (target - share) * (k + 1) / clean.size
                val y = s * clean[k] + (1 - s) * delayed[k]
                out[o++] = (y * 32768f).roundToInt().coerceIn(-32768, 32767).toShort()
            }
            share = target
            val a = before.column(delayed)
            val b = after.column(clean)
            synchronized(levels) {
                a.copyInto(levels[0], next * Spectrum.BINS)
                b.copyInto(levels[1], next * Spectrum.BINS)
                next = (next + 1) % COLUMNS
                columns++
            }
            pending.copyInto(delayed)
        }
        return out
    }

    /** Copies both histories, oldest column first, and returns the number of columns so far. */
    fun history(before: ByteArray, after: ByteArray): Long = synchronized(levels) {
        for ((from, to) in listOf(levels[0] to before, levels[1] to after)) {
            from.copyInto(to, 0, next * Spectrum.BINS)
            from.copyInto(to, (COLUMNS - next) * Spectrum.BINS, 0, next * Spectrum.BINS)
        }
        columns
    }

    /** Level of each frequency, 0 = [FLOOR_DB] or less to 255 = [TOP_DB] or more (stored as a byte). */
    internal class Spectrum {
        private val fft = NoiseFilter.Fft(SIZE)
        private val window = FloatArray(SIZE) { (0.5 - 0.5 * cos(2 * PI * it / SIZE)).toFloat() }
        private val last = FloatArray(SIZE / 2)
        private val re = FloatArray(SIZE)
        private val im = FloatArray(SIZE)

        fun column(hop: FloatArray): ByteArray {
            for (i in last.indices) { re[i] = last[i] * window[i]; re[last.size + i] = hop[i] * window[last.size + i] }
            im.fill(0f)
            hop.copyInto(last)
            fft.run(re, im)
            return ByteArray(BINS) {
                // a full-scale sine reads 0 dB
                val db = 20 * log10(max(sqrt(re[it] * re[it] + im[it] * im[it]) / (SIZE / 4), 1e-9f))
                ((db - FLOOR_DB) / (TOP_DB - FLOOR_DB) * 255).roundToInt().coerceIn(0, 255).toByte()
            }
        }

        companion object { const val SIZE = 512; const val BINS = 257 }
    }

    companion object {
        const val COLUMNS = 320 // 5.1 s
        const val SECONDS = COLUMNS * NoiseFilter.HOP / 16_000f
        const val FLOOR_DB = -95f
        const val TOP_DB = -25f

        fun create(context: Context) = BeforeAfter(NoiseFilter(context.assets.open("gtcrn.bin")))
    }
}
