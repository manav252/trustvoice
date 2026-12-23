package com.trustvoice.app.audio

import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Real-time noise reduction for 16 kHz speech: GTCRN (Rong et al., ICASSP 2024; code and weights
 * MIT, trained on DNS3), written out in Kotlin so the app needs no machine-learning library.
 * The 0.2 MB weight file is made by `scripts/export_gtcrn_android.py`; a unit test holds the output to
 * the official streaming ONNX model's.
 *
 * Audio goes in blocks of any length and comes out [DELAY] samples later (plus the wait until
 * [HOP] samples have arrived: 32 ms in all). Audio stays in memory. Not thread-safe.
 */
class NoiseFilter(weights: InputStream) : LiveFilter {
    override val delay = DELAY

    private val w = Reader(weights.use { it.readBytes() })
    private val erb = w.take(64 * 192)
    private val en0 = FreqConv(w, 9, 16, groups = 1)
    private val en1 = FreqConv(w, 16, 16, groups = 2)
    private val en = listOf(Block(w, 1), Block(w, 2), Block(w, 5))
    private val dp = listOf(DualPath(w), DualPath(w))
    private val de = listOf(Block(w, 5), Block(w, 2), Block(w, 1))
    private val de3 = FreqDeconv(w, 16, 16, groups = 2, last = false)
    private val de4 = FreqDeconv(w, 16, 2, groups = 1, last = true)

    init { require(w.done) { "unexpected weight file" } }

    private val window = FloatArray(N) { sqrt(0.5 - 0.5 * cos(2 * PI * it / N)).toFloat() }
    private val fft = Fft(N)
    private val waiting = FloatArray(HOP)
    private var filled = 0
    private val last = FloatArray(HOP)
    private val tail = FloatArray(HOP)
    private val re = FloatArray(N)
    private val im = FloatArray(N)

    override fun push(x: FloatArray) = push(x, x.size)

    fun push(x: FloatArray, n: Int): FloatArray {
        val out = FloatArray((filled + n) / HOP * HOP)
        var o = 0
        for (i in 0 until n) {
            waiting[filled++] = x[i]
            if (filled == HOP) { frame(out, o); o += HOP; filled = 0 }
        }
        return out
    }

    private fun frame(out: FloatArray, at: Int) {
        for (i in 0 until HOP) { re[i] = last[i] * window[i]; re[HOP + i] = waiting[i] * window[HOP + i] }
        im.fill(0f)
        fft.run(re, im)
        val mask = mask()
        for (k in 0..HOP) {
            val r = re[k] * mask[k] - im[k] * mask[BINS + k]
            val j = im[k] * mask[k] + re[k] * mask[BINS + k]
            re[k] = r; im[k] = j
        }
        im[0] = 0f; im[HOP] = 0f
        for (k in 1 until HOP) { re[N - k] = re[k]; im[N - k] = -im[k] }
        // inverse by swapping the real and imaginary parts
        fft.run(im, re)
        for (i in 0 until HOP) {
            out[at + i] = tail[i] + re[i] / N * window[i]
            tail[i] = re[HOP + i] / N * window[HOP + i]
        }
        waiting.copyInto(last)
    }

    /** The network: a complex mask for each of the 257 bins (real part first, then imaginary). */
    private fun mask(): FloatArray {
        val spec = Array(3) { FloatArray(BINS) }
        for (k in 0 until BINS) {
            spec[0][k] = sqrt(re[k] * re[k] + im[k] * im[k] + 1e-12f)
            spec[1][k] = re[k]
            spec[2][k] = im[k]
        }
        val feat = FloatArray(3 * 129)
        for (c in 0 until 3) {
            spec[c].copyInto(feat, c * 129, 0, 65)
            for (b in 0 until 64) {
                var a = 0f
                for (k in 0 until 192) a += erb[b * 192 + k] * spec[c][65 + k]
                feat[c * 129 + 65 + b] = a
            }
        }
        val skips = ArrayList<FloatArray>(5)
        var x = en0.run(neighbours(feat, 3, 129), 129).also { skips += it }
        x = en1.run(x, 65).also { skips += it }
        for (b in en) x = b.run(x).also { skips += it }
        for (d in dp) x = d.run(x)
        for ((i, b) in de.withIndex()) x = b.run(sum(x, skips[4 - i]))
        x = de3.run(sum(x, skips[1]), 33)
        x = de4.run(sum(x, skips[0]), 65)
        val mask = FloatArray(2 * BINS)
        for (c in 0 until 2) {
            x.copyInto(mask, c * BINS, c * 129, c * 129 + 65)
            for (b in 0 until 64) {
                val v = x[c * 129 + 65 + b]
                for (k in 0 until 192) mask[c * BINS + 65 + k] += erb[b * 192 + k] * v
            }
        }
        return mask
    }

    private class Reader(bytes: ByteArray) {
        private val b: FloatBuffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val done get() = !b.hasRemaining()
        fun take(n: Int) = FloatArray(n).also { b.get(it) }
    }

    /** Kernel 5, stride 2 along frequency, then PReLU. */
    private class FreqConv(w: Reader, private val inC: Int, private val outC: Int, private val groups: Int) {
        private val k = w.take(outC * inC / groups * 5)
        private val b = w.take(outC)
        private val a = w.take(1)[0]

        fun run(x: FloatArray, f: Int): FloatArray {
            val fo = (f + 1) / 2
            val y = FloatArray(outC * fo)
            val gi = inC / groups
            for (o in 0 until outC) {
                val first = o / (outC / groups) * gi
                for (j in 0 until fo) {
                    var s = b[o]
                    for (i in 0 until gi) for (q in 0 until 5) {
                        val p = 2 * j + q - 2
                        if (p in 0 until f) s += k[(o * gi + i) * 5 + q] * x[(first + i) * f + p]
                    }
                    y[o * fo + j] = if (s < 0) a * s else s
                }
            }
            return y
        }
    }

    /** Transposed kernel 5, stride 2 along frequency, then PReLU, or tanh in the last layer. */
    private class FreqDeconv(w: Reader, private val inC: Int, private val outC: Int, private val groups: Int, private val last: Boolean) {
        private val k = w.take(inC * outC / groups * 5)
        private val b = w.take(outC)
        private val a = if (last) 0f else w.take(1)[0]

        fun run(x: FloatArray, f: Int): FloatArray {
            val fo = 2 * f - 1
            val y = FloatArray(outC * fo) { b[it / fo] }
            val go = outC / groups
            for (i in 0 until inC) {
                val first = i / (inC / groups) * go
                for (o in 0 until go) for (j in 0 until f) {
                    val v = x[i * f + j]
                    for (q in 0 until 5) {
                        val p = 2 * j + q - 2
                        if (p in 0 until fo) y[(first + o) * fo + p] += k[(i * go + o) * 5 + q] * v
                    }
                }
            }
            for (i in y.indices) y[i] = if (last) tanh(y[i]) else if (y[i] < 0) a * y[i] else y[i]
            return y
        }
    }

    /** Grouped temporal convolution block on 16 channels x 33 bands, with its own history. */
    private class Block(w: Reader, private val dilation: Int) {
        private val p1 = w.take(16 * 24); private val b1 = w.take(16); private val a1 = w.take(1)[0]
        private val d = w.take(16 * 9); private val bd = w.take(16); private val ad = w.take(1)[0]
        private val p2 = w.take(8 * 16); private val b2 = w.take(8)
        private val gru = Gru(w, 8, 16)
        private val fc = w.take(8 * 16); private val bf = w.take(8)
        private val past = Array(2 * dilation + 1) { FloatArray(16 * F) }
        private var now = 0
        private val h = FloatArray(16)

        fun run(x: FloatArray): FloatArray {
            val cur = past[now]
            pointwise(neighbours(x, 8, F), 24, p1, b1, cur, 16)
            for (i in cur.indices) if (cur[i] < 0) cur[i] *= a1
            val rows = Array(3) { past[(now + past.size - (2 - it) * dilation) % past.size] }
            val y = FloatArray(16 * F)
            for (c in 0 until 16) for (f in 0 until F) {
                var s = bd[c]
                for (t in 0 until 3) for (q in 0 until 3) {
                    val p = f + q - 1
                    if (p in 0 until F) s += d[c * 9 + t * 3 + q] * rows[t][c * F + p]
                }
                y[c * F + f] = if (s < 0) ad * s else s
            }
            now = (now + 1) % past.size
            val z = FloatArray(8 * F)
            pointwise(y, 16, p2, b2, z, 8)

            val energy = FloatArray(8) { c -> var s = 0f; for (f in 0 until F) s += z[c * F + f] * z[c * F + f]; s / F }
            gru.step(energy, 0, h, 0)
            val out = FloatArray(16 * F)
            for (c in 0 until 8) {
                var s = bf[c]
                for (i in 0 until 16) s += fc[c * 16 + i] * h[i]
                val g = sigmoid(s)
                for (f in 0 until F) {
                    out[2 * c * F + f] = z[c * F + f] * g
                    out[(2 * c + 1) * F + f] = x[(8 + c) * F + f]
                }
            }
            return out
        }

        private fun pointwise(x: FloatArray, inC: Int, k: FloatArray, b: FloatArray, y: FloatArray, outC: Int) {
            for (o in 0 until outC) {
                y.fill(b[o], o * F, (o + 1) * F)
                for (i in 0 until inC) {
                    val v = k[o * inC + i]
                    for (f in 0 until F) y[o * F + f] += v * x[i * F + f]
                }
            }
        }
    }

    /** Recurrent layers across the bands (both directions), then along time for each band. */
    private class DualPath(w: Reader) {
        private val intra = Array(4) { Gru(w, 8, 4) } // group 1 forward, backward, group 2 forward, backward
        private val fc1 = w.take(256); private val b1 = w.take(16)
        private val g1 = w.take(F * 16); private val o1 = w.take(F * 16)
        private val inter = Array(2) { Gru(w, 8, 8) }
        private val fc2 = w.take(256); private val b2 = w.take(16)
        private val g2 = w.take(F * 16); private val o2 = w.take(F * 16)
        private val h = FloatArray(F * 16)

        fun run(x: FloatArray): FloatArray {
            val v = FloatArray(F * 16) { x[it % 16 * F + it / 16] } // [band][channel]
            val r = FloatArray(F * 16)
            for (g in 0 until 2) {
                val s = FloatArray(4)
                for (f in 0 until F) { intra[2 * g].step(v, f * 16 + 8 * g, s, 0); s.copyInto(r, f * 16 + 8 * g) }
                s.fill(0f)
                for (f in F - 1 downTo 0) { intra[2 * g + 1].step(v, f * 16 + 8 * g, s, 0); s.copyInto(r, f * 16 + 8 * g + 4) }
            }
            add(v, r, fc1, b1, g1, o1)
            for (f in 0 until F) for (g in 0 until 2) inter[g].step(v, f * 16 + 8 * g, h, f * 16 + 8 * g)
            add(v, h, fc2, b2, g2, o2)
            return FloatArray(16 * F) { v[it % F * 16 + it / F] }
        }

        /** v += layerNorm(fc(r)) */
        private fun add(v: FloatArray, r: FloatArray, fc: FloatArray, b: FloatArray, gain: FloatArray, offset: FloatArray) {
            val y = FloatArray(F * 16)
            var mean = 0.0
            for (f in 0 until F) for (o in 0 until 16) {
                var s = b[o]
                for (i in 0 until 16) s += fc[o * 16 + i] * r[f * 16 + i]
                y[f * 16 + o] = s
                mean += s
            }
            mean /= y.size
            var variance = 0.0
            for (s in y) variance += (s - mean) * (s - mean)
            val scale = (1 / sqrt(variance / y.size + 1e-8)).toFloat()
            val m = mean.toFloat()
            for (i in y.indices) v[i] += (y[i] - m) * scale * gain[i] + offset[i]
        }
    }

    private class Gru(w: Reader, private val nx: Int, private val nh: Int) {
        private val wx = w.take(3 * nh * nx); private val wh = w.take(3 * nh * nh)
        private val bx = w.take(3 * nh); private val bh = w.take(3 * nh)
        private val a = FloatArray(3 * nh); private val b = FloatArray(3 * nh)

        /** One step: reads [nx] inputs at [xAt], updates the [nh] states at [hAt]. */
        fun step(x: FloatArray, xAt: Int, h: FloatArray, hAt: Int) {
            for (i in 0 until 3 * nh) {
                var s = bx[i]
                for (j in 0 until nx) s += wx[i * nx + j] * x[xAt + j]
                a[i] = s
                s = bh[i]
                for (j in 0 until nh) s += wh[i * nh + j] * h[hAt + j]
                b[i] = s
            }
            for (i in 0 until nh) {
                val reset = sigmoid(a[i] + b[i])
                val keep = sigmoid(a[nh + i] + b[nh + i])
                val new = tanh(a[2 * nh + i] + reset * b[2 * nh + i])
                h[hAt + i] = (1 - keep) * new + keep * h[hAt + i]
            }
        }
    }

    /** In-place radix-2 FFT. */
    internal class Fft(private val n: Int) {
        private val c = FloatArray(n / 2) { cos(2 * PI * it / n).toFloat() }
        private val s = FloatArray(n / 2) { sin(2 * PI * it / n).toFloat() }
        private val rev = IntArray(n).also { r -> for (i in 1 until n) r[i] = (r[i shr 1] shr 1) or (if (i and 1 == 1) n shr 1 else 0) }

        fun run(re: FloatArray, im: FloatArray) {
            for (i in 0 until n) {
                val j = rev[i]
                if (j > i) { val a = re[i]; re[i] = re[j]; re[j] = a; val b = im[i]; im[i] = im[j]; im[j] = b }
            }
            var len = 2
            while (len <= n) {
                val half = len / 2
                val step = n / len
                var start = 0
                while (start < n) {
                    for (k in 0 until half) {
                        val p = start + k; val q = p + half
                        val wr = c[k * step]; val wi = -s[k * step]
                        val xr = re[q] * wr - im[q] * wi
                        val xi = re[q] * wi + im[q] * wr
                        re[q] = re[p] - xr; im[q] = im[p] - xi
                        re[p] += xr; im[p] += xi
                    }
                    start += len
                }
                len *= 2
            }
        }
    }

    companion object {
        const val HOP = 256
        const val DELAY = 256
        private const val N = 512
        private const val BINS = 257
        private const val F = 33

        private fun sigmoid(x: Float) = 1 / (1 + exp(-x))

        private fun sum(a: FloatArray, b: FloatArray) = FloatArray(a.size) { a[it] + b[it] }

        /** Each band together with its two neighbours: [c] channels become 3 x [c]. */
        private fun neighbours(x: FloatArray, c: Int, f: Int): FloatArray {
            val y = FloatArray(3 * c * f)
            for (i in 0 until c) {
                x.copyInto(y, 3 * i * f + 1, i * f, (i + 1) * f - 1)
                x.copyInto(y, (3 * i + 1) * f, i * f, (i + 1) * f)
                x.copyInto(y, (3 * i + 2) * f, i * f + 1, (i + 1) * f)
            }
            return y
        }
    }
}
