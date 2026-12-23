package com.trustvoice.app.audio

import android.content.Context
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Runs live 16 kHz audio through the noise filter and keeps the last seconds of the spectrograms:
 * before and after, on the same time axis and the same fixed level scale. [push] is called by one
 * audio thread; the screen reads [history] from another. Only spectrogram levels are kept, never audio.
 */
class BeforeAfter(private val filter: LiveFilter) {
    enum class Version { BEFORE, AFTER }

    /** Sound level in dB (0 = full scale) in the quietest and loudest tenth of the last seconds. */
    data class Levels(val quiet: Double, val loud: Double)

    /** Which version [push] returns to be played. The change fades over one hop (16 ms). */
    @Volatile var hear = Version.AFTER

    private val pending = FloatArray(NoiseFilter.HOP)
    private var filled = 0
    private val delayed = FloatArray(NoiseFilter.HOP)
    private val past = FloatArray(filter.delay + NoiseFilter.HOP)
    private var was = Version.AFTER
    private val spectra = Array(2) { Spectrum() }

    private val volume = Array(2) { DoubleArray(COLUMNS) }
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
            past.copyInto(past, 0, NoiseFilter.HOP)
            pending.copyInto(past, filter.delay)
            past.copyInto(delayed, 0, 0, NoiseFilter.HOP)
            val clean = filter.push(pending)
            val versions = arrayOf(delayed, clean)
            val now = hear
            for (k in clean.indices) {
                val s = (k + 1f) / clean.size
                val y = s * versions[now.ordinal][k] + (1 - s) * versions[was.ordinal][k]
                out[o++] = (y * 32768f).roundToInt().coerceIn(-32768, 32767).toShort()
            }
            was = now
            val new = Array(2) { spectra[it].column(versions[it]) }
            synchronized(levels) {
                for (v in 0 until 2) new[v].copyInto(levels[v], next * Spectrum.BINS)
                for (v in 0 until 2) volume[v][next] = decibels(versions[v])
                next = (next + 1) % COLUMNS
                columns++
            }
        }
        return out
    }

    /** Before and after, or null until a second has been heard. */
    fun volumes(): Pair<Levels, Levels>? = synchronized(levels) {
        val n = minOf(columns, COLUMNS.toLong()).toInt()
        if (n < 63) return null
        val (a, b) = volume.map { v ->
            val sorted = v.copyOf(n).also { it.sort() }
            Levels(sorted[n / 10], sorted[n * 9 / 10])
        }
        a to b
    }

    private fun decibels(x: FloatArray): Double {
        var s = 0.0
        for (v in x) s += v * v
        return max(-90.0, 10 * log10(s / x.size + 1e-12))
    }

    /** Copies the history of each [Version], oldest column first; returns the number of columns so far. */
    fun history(into: Array<ByteArray>): Long = synchronized(levels) {
        for ((from, to) in levels zip into) {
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
