package com.trustvoice.app.audio

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.util.AttributeSet
import android.view.View

/**
 * Live spectrograms, one below the other: 0-8 kHz upwards, the newest audio at the right, one
 * colour scale for all, so darker means less sound.
 */
class SpectrogramView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    var source: BeforeAfter? = null
        set(value) { field = value; drawn = -1; invalidate() }

    /** The pictures to show, in order: [BeforeAfter.Version.BEFORE] and so on, each with its title. */
    var panels: List<Pair<BeforeAfter.Version, String>> = emptyList()
        set(value) { field = value; contentDescription = "Spectrograms: " + value.joinToString { it.second }; requestLayout() }

    private val rows = BeforeAfter.Spectrum.BINS
    private val cols = BeforeAfter.COLUMNS
    private val data = Array(3) { ByteArray(cols * rows) }
    private val pixels = IntArray(cols * rows)
    private val images = Array(3) { Bitmap.createBitmap(cols, rows, Bitmap.Config.ARGB_8888).apply { eraseColor(COLORS[0]) } }
    private var drawn = -1L
    private val dp = resources.displayMetrics.density
    private val smooth = Paint(Paint.FILTER_BITMAP_FLAG)
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 12 * resources.displayMetrics.scaledDensity
        val a = context.obtainStyledAttributes(intArrayOf(android.R.attr.textColorSecondary))
        color = a.getColor(0, Color.GRAY)
        a.recycle()
    }
    private val area = Rect()

    override fun onMeasure(w: Int, h: Int) =
        setMeasuredDimension(getDefaultSize(suggestedMinimumWidth, w), resolveSize(((135 * panels.size + 20) * dp).toInt(), h))

    override fun onDraw(canvas: Canvas) {
        source?.let { s ->
            if (s.columns != drawn) {
                drawn = s.history(data)
                for ((version, _) in panels) {
                    val p = version.ordinal
                    for (c in 0 until cols) for (r in 0 until rows)
                        pixels[(rows - 1 - r) * cols + c] = COLORS[data[p][c * rows + r].toInt() and 255]
                    images[p].setPixels(pixels, 0, cols, 0, 0, cols, rows)
                }
            }
        }
        val line = text.fontSpacing
        val left = (text.measureText("8 kHz") + 6 * dp).toInt()
        val each = (height - line) / maxOf(1, panels.size)
        for ((i, panel) in panels.withIndex()) {
            val top = i * each
            canvas.drawText(panel.second, left.toFloat(), top + line * 0.8f, text)
            area.set(left, (top + line).toInt(), width, (top + each - 4 * dp).toInt())
            canvas.drawBitmap(images[panel.first.ordinal], null, area, smooth)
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
