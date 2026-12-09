package com.trustvoice.app.speech

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt

class ResamplerTest {
    private fun tone(rate: Int, hz: Double, seconds: Double) =
        FloatArray((rate * seconds).toInt()) { (0.5 * sin(2 * PI * hz * it / rate)).toFloat() }

    private fun rms(x: FloatArray) = sqrt(x.sumOf { it.toDouble() * it } / x.size)

    @Test fun lengthAndLevelSurviveInChunks() {
        val x = tone(44_100, 440.0, 2.0)
        val r = Resampler(44_100)
        val out = (x.indices step 4410).flatMap { r.push(x.copyOfRange(it, minOf(it + 4410, x.size))).toList() }.toFloatArray()
        assertTrue("length ${out.size}", abs(out.size - 32_000) < 40)
        assertEquals(0.5 / sqrt(2.0), rms(out.copyOfRange(1000, 30_000)), 0.01)
    }

    @Test fun toneAboveNewNyquistIsRemoved() {
        val out = Resampler(48_000).push(tone(48_000, 12_000.0, 1.0)) // above 8 kHz
        assertTrue(rms(out.copyOfRange(1000, out.size - 1000)) < 0.03)
    }
}
