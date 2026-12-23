package com.trustvoice.app.audio

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

class BeforeAfterTest {
    private fun make() = BeforeAfter(NoiseFilter(File("src/main/assets/gtcrn.bin").inputStream()))
    private val bins = BeforeAfter.Spectrum.BINS

    private fun noise(seconds: Int) = Random(1).let { r -> ShortArray(16_000 * seconds) { (r.nextGaussian() * 1000).toInt().toShort() } }

    @Test fun beforeIsTheOriginalWithTheFiltersDelay() {
        val x = noise(1)
        val y = make().apply { hear = BeforeAfter.Version.BEFORE }.push(x, x.size)
        for (i in 2 * NoiseFilter.HOP until y.size) assertTrue(abs(y[i] - x[i - NoiseFilter.DELAY]) <= 1)
    }

    @Test fun loudSoundIsNotWrappedAround() {
        val x = ShortArray(8192) { if (it / 40 % 2 == 0) Short.MAX_VALUE else Short.MIN_VALUE }
        val y = make().apply { hear = BeforeAfter.Version.BEFORE }.push(x, x.size)
        for (i in 512 until y.size) assertTrue(abs(y[i] - x[i - 256]) <= 1)
    }

    @Test fun noiseIsWeakerAfterAndTheSpectrogramShowsIt() {
        val b = make()
        val x = noise(6) // more than the history holds
        b.push(x, x.size)
        val h = Array(3) { ByteArray(BeforeAfter.COLUMNS * bins) }
        assertEquals((x.size / 256).toLong(), b.history(h))
        val (before, after, removed) = h
        fun mean(a: ByteArray) = a.map { it.toInt() and 255 }.average()
        println("mean level before ${mean(before)}, after ${mean(after)} (0-255)")
        assertTrue(mean(after) < mean(before) - 40)
        assertEquals(mean(before), mean(removed), 3.0) // it was all noise
    }

    @Test fun aToneSitsAtItsFrequencyAndLevelWithTheNewestColumnLast() {
        val b = make()
        val x = ShortArray(16_000) { if (it < 8_000) 0 else (3276.8 * sin(2 * PI * 2000 * it / 16_000)).toInt().toShort() } // -20 dB
        b.push(x, x.size)
        val h = Array(3) { ByteArray(BeforeAfter.COLUMNS * bins) }
        b.history(h)
        val before = h[0]
        val newest = before.copyOfRange((BeforeAfter.COLUMNS - 1) * bins, BeforeAfter.COLUMNS * bins).map { it.toInt() and 255 }
        assertEquals(64, newest.indexOf(newest.max())) // 2000 Hz / 31.25 Hz
        assertEquals(255, newest.max()) // above the top of the scale
        assertTrue(before.copyOfRange(0, bins).all { it.toInt() == 0 })
    }

    @Test fun removedPlusAfterGivesBefore() {
        val x = noise(1)
        val (before, after, removed) = BeforeAfter.Version.entries.map { v -> make().apply { hear = v }.push(x, x.size) }
        for (i in 512 until x.size - 256) assertTrue(abs(before[i] - after[i] - removed[i]) <= 2)
    }

    @Test fun levelsTellNoiseFromSilence() {
        val b = make()
        assertEquals(null, b.volumes())
        val x = noise(3)
        b.push(x, x.size)
        val (before, after) = b.volumes()!!
        println("quiet level $before -> $after")
        assertEquals(-30.3, before.quiet, 1.0) // 20 log10(1000 / 32768)
        assertTrue(after.quiet < before.quiet - 20)
    }

    @Test fun switchingFadesWithoutAJump() {
        val b = make()
        val x = ShortArray(16_000) { (8000 * sin(2 * PI * 300 * it / 16_000)).toInt().toShort() }
        val out = ArrayList<Short>()
        for (i in 0 until x.size step 256) {
            if (i % 2048 == 0) b.hear = BeforeAfter.Version.entries[i / 2048 % 3]
            val e = minOf(i + 256, x.size)
            out += b.push(x.copyOfRange(i, e), e - i).toList()
        }
        val largest = (1 until out.size).maxOf { abs(out[it] - out[it - 1]) }
        assertTrue("step of $largest", largest < 1500) // the tone itself moves by up to 942
    }
}
