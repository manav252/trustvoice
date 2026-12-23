package com.trustvoice.noisecleaner

import com.trustvoice.app.speech.AudioFeed
import com.trustvoice.app.speech.speechPlayer

/** The last [size] samples, in memory only. */
class Recording(private val size: Int) {
    private val data = ShortArray(size)
    private var count = 0L

    @Synchronized fun add(x: ShortArray, n: Int) { for (i in 0 until n) data[(count++ % size).toInt()] = x[i] }

    @Synchronized fun all(): ShortArray {
        val n = minOf(count, size.toLong()).toInt()
        return ShortArray(n) { data[((count - n + it) % size).toInt()] }
    }
}

/** Plays samples aloud after [process]. */
class SamplesFeed(private val samples: ShortArray, private val process: (ShortArray, Int) -> ShortArray) : AudioFeed {
    @Volatile private var running = true

    override fun run(consumer: (ShortArray, Int) -> Unit) {
        val out = speechPlayer(0.12)
        try {
            var i = 0
            while (running && i < samples.size) {
                val block = samples.copyOfRange(i, minOf(i + 512, samples.size))
                val heard = process(block, block.size)
                out.write(heard, 0, heard.size)
                consumer(block, block.size)
                i += block.size
            }
        } finally {
            out.stop()
            out.release()
        }
    }

    override fun stop() { running = false }
}
