package com.trustvoice.app.audio

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

/** The reference is a synthetic signal and the official ONNX model's output for it. */
class NoiseFilterTest {
    private fun filter() = NoiseFilter(File("src/main/assets/gtcrn.bin").inputStream())

    private val both: FloatArray = File("src/test/resources/gtcrn_reference.bin").readBytes().let {
        FloatArray(it.size / 4).also { f -> ByteBuffer.wrap(it).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(f) }
    }
    private val input = both.copyOfRange(0, both.size / 2)
    private val expected = both.copyOfRange(both.size / 2, both.size)

    @Test fun matchesTheOfficialModel() {
        val y = filter().push(input)
        assertEquals(expected.size, y.size)
        val worst = y.indices.maxOf { abs(y[it] - expected[it]) }
        println("largest difference from the official model: $worst (signal peak ${expected.maxOf { abs(it) }})")
        assertTrue("differs by $worst", worst < 1e-4)
    }

    @Test fun blockSizeDoesNotMatter() {
        val f = filter()
        val out = ArrayList<Float>()
        var i = 0
        for (n in generateSequence(1) { it * 3 % 1601 + 1 }) {
            if (i >= input.size) break
            val e = minOf(i + n, input.size)
            f.push(input.copyOfRange(i, e)).forEach { out += it }
            i = e
        }
        assertArrayEquals(filter().push(input), out.toFloatArray(), 0f)
    }

    @Test fun fasterThanRealTime() {
        val f = filter()
        repeat(5) { f.push(input) }
        val t = System.nanoTime()
        repeat(10) { f.push(input) }
        val perFrame = (System.nanoTime() - t) / 1e6 / (10 * input.size / NoiseFilter.HOP)
        println("%.3f ms per 16 ms of audio".format(perFrame))
        assertTrue("$perFrame ms", perFrame < 8)
    }
}
