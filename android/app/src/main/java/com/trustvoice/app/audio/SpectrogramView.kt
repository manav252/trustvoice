package com.trustvoice.app.audio

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.util.AttributeSet
import android.view.View
import com.trustvoice.app.R

/**
 * Live spectrograms, before above after: 0-8 kHz upwards, the newest audio at the right, one
 * colour scale for both, so a darker lower picture means less sound there.
 */
class SpectrogramView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    var source: BeforeAfter? = null
        set(value) { field = value; drawn = -1; invalidate() }

    private val rows = BeforeAfter.Spectrum.BINS
    private val cols = BeforeAfter.COLUMNS
    private val data = Array(2) { ByteArray(cols * rows) }
    private val pixels = IntArray(cols * rows)
    private val images = Array(2) { Bitmap.createBitmap(cols, rows, Bitmap.Config.ARGB_8888).apply { eraseColor(COLORS[0]) } }
    private var drawn = -1L
    private val dp = resources.displayMetrics.density
    private val smooth = Paint(Paint.FILTER_BITMAP_FLAG)
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 12 * resources.displayMetrics.scaledDensity
        color = context.getColor(R.color.text_secondary)
    }
    private val area = Rect()

    init { contentDescription = "Spectrograms of the sound before and after noise reduction" }

    override fun onMeasure(w: Int, h: Int) =
        setMeasuredDimension(getDefaultSize(suggestedMinimumWidth, w), resolveSize((300 * dp).toInt(), h))

    override fun onDraw(canvas: Canvas) {
        source?.let { s ->
            if (s.columns != drawn) {
                drawn = s.history(data[0], data[1])
                for (p in 0 until 2) {
                    for (c in 0 until cols) for (r in 0 until rows)
                        pixels[(rows - 1 - r) * cols + c] = COLORS[data[p][c * rows + r].toInt() and 255]
                    images[p].setPixels(pixels, 0, cols, 0, 0, cols, rows)
                }
            }
        }
        val line = text.fontSpacing
        val left = (text.measureText("8 kHz") + 6 * dp).toInt()
        val each = (height - line) / 2
        for (p in 0 until 2) {
            val top = p * each
            canvas.drawText(context.getString(if (p == 0) R.string.noise_before else R.string.noise_after), left.toFloat(), top + line * 0.8f, text)
            area.set(left, (top + line).toInt(), width, (top + each - 4 * dp).toInt())
            canvas.drawBitmap(images[p], null, area, smooth)
            canvas.drawText("8 kHz", 0f, area.top + line * 0.8f, text)
            canvas.drawText("4", 0f, area.exactCenterY() + line * 0.3f, text)
            canvas.drawText("0", 0f, area.bottom.toFloat(), text)
        }
        canvas.drawText("${BeforeAfter.SECONDS.toInt()} s ago", left.toFloat(), height - line * 0.2f, text)
        canvas.drawText("now", width - text.measureText("now"), height - line * 0.2f, text)
        if (source != null && isShown) postInvalidateOnAnimation()
    }

    private companion object {
        /** Dark to bright, evenly rising lightness (samples of matplotlib's magma). */
        val COLORS: IntArray = intArrayOf(0x000004, 0x1D1147, 0x51127C, 0x832681, 0xB73779, 0xE75263, 0xFC8961, 0xFEC488, 0xFCFDBF).let { s ->
            IntArray(256) {
                val f = it / 255f * (s.size - 1)
                val i = f.toInt().coerceAtMost(s.size - 2)
                val t = f - i
                fun mix(shift: Int): Int { val a = s[i] shr shift and 255; val b = s[i + 1] shr shift and 255; return (a + (b - a) * t).toInt() }
                Color.rgb(mix(16), mix(8), mix(0))
            }
        }
    }
}
