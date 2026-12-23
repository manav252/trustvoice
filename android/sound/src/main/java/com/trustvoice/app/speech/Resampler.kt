package com.trustvoice.app.speech

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Streaming windowed-sinc resampler to 16 kHz for the speech recogniser. Same maths as the web
 * phone's resampler (`detector.js`), so both apps feed Vosk the same signal.
 */
class Resampler(from: Int, to: Int = 16_000) {
    private val ratio = from.toDouble() / to
    private val half = 16
    private val cut = min(1.0, to.toDouble() / from) * 0.95
    private var pos = 0.0
    private var hist = FloatArray(0)

    fun push(x: FloatArray): FloatArray {
        val buf = FloatArray(hist.size + x.size)
        hist.copyInto(buf)
        x.copyInto(buf, hist.size)
        val out = ArrayList<Float>((x.size / ratio).toInt() + 2)
        while (pos + half < buf.size) {
            val c = pos
            val i0 = floor(c).toInt()
            var acc = 0.0
            var wsum = 0.0
            for (k in i0 - half + 1..i0 + half) {
                if (k < 0) continue
                val t = (c - k) * cut
                val sinc = if (t == 0.0) 1.0 else sin(PI * t) / (PI * t)
                val w = 0.5 + 0.5 * cos(PI * (c - k) / (half + 1))
                acc += buf[k] * sinc * w
                wsum += sinc * w
            }
            out += if (wsum != 0.0) (acc / wsum).toFloat() else 0f
            pos += ratio
        }
        val drop = max(0, floor(pos).toInt() - half)
        hist = buf.copyOfRange(drop, buf.size)
        pos -= drop
        return out.toFloatArray()
    }
}
