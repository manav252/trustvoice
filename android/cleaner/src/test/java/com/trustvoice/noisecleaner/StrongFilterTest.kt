package com.trustvoice.noisecleaner

import com.trustvoice.app.audio.BeforeAfter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/** Runs the real filter; skipped where it has not been downloaded. */
class StrongFilterTest {
    private val model = File("../../frontend/noise_cleaner/vendor/${StrongFilter.MODEL}")
    private val sample = File((System.getenv("TRUSTVOICE_DATA_ROOT") ?: "${System.getProperty("user.home")}/trustvoice-data") + "/wind_sample/windy_voice.wav")

    private fun make(): StrongFilter { assumeTrue(model.exists()); return StrongFilter(StrongFilter.load { model.readBytes() }) }

    @Test fun windySampleIsCleaned() {
        assumeTrue(sample.exists())
        val wav = sample.readBytes()
        val x = ShortArray((wav.size - 44) / 2).also { ByteBuffer.wrap(wav, 44, wav.size - 44).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(it) }
        val filter = make()
        val b = BeforeAfter(filter)
        val clean = b.push(x, x.size)
        val (before, after) = b.volumes()!!
        println("pauses ${before.quiet} -> ${after.quiet} dB, ${filter.speed} times real time")
        assertTrue(after.quiet < before.quiet - 25)
        // The clean voice sits `delay` samples after the noisy one: no other shift matches better.
        fun match(shift: Int): Double {
            var xy = 0.0; var yy = 0.0
            for (i in 2000 until clean.size - 2000) { val y = clean[i].toDouble(); xy += y * x[i - shift]; yy += y * y }
            return xy / sqrt(yy)
        }
        assertEquals(filter.delay, (filter.delay - 40..filter.delay + 40).maxBy { match(it) })
        System.getenv("CLEAN_OUT")?.let { p -> File(p).writeBytes(ByteBuffer.allocate(2 * clean.size).order(ByteOrder.LITTLE_ENDIAN).also { it.asShortBuffer().put(clean) }.array()) }
    }

    @Test fun blockSizeDoesNotChangeTheSound() {
        val x = FloatArray(256 * 60) { (0.2 * Math.sin(it * 0.1) + 0.1 * Math.sin(it * 0.37)).toFloat() }
        val whole = make().use { it.push(x) }
        val pieces = make().use { f -> x.toList().chunked(256).flatMap { f.push(it.toFloatArray()).toList() } }
        for (i in x.indices) assertEquals(whole[i], pieces[i], 1e-6f)
    }
}
