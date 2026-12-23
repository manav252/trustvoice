package com.trustvoice.noisecleaner

import java.util.Random
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/** Adds artificial street-like noise (rumble, hiss, slow swell), about 8 dB below the loudest speech. */
class TestNoise {
    private val random = Random(1)
    private var rumble = 0.0
    private var level = 0.02
    private var time = 0L

    fun add(x: ShortArray, n: Int): ShortArray {
        var s = 0.0
        for (i in 0 until n) s += x[i] / 32768.0 * (x[i] / 32768.0)
        level = max(level * 0.999, sqrt(s / max(1, n)))
        return ShortArray(n) {
            rumble = 0.98 * rumble + random.nextGaussian()
            val swell = 1 + 0.4 * sin(2 * PI * 0.3 * time++ / 16_000)
            // the sum below has a level of 5.4 before scaling
            val noise = (rumble + 2 * random.nextGaussian()) / 5.4 * swell * level * 0.4
            (x[it] + noise * 32768).toInt().coerceIn(-32768, 32767).toShort()
        }
    }
}
