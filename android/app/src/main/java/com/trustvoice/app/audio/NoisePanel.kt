package com.trustvoice.app.audio

import android.content.Context
import android.util.AttributeSet
import android.view.LayoutInflater
import android.view.View
import android.widget.LinearLayout
import com.google.android.material.button.MaterialButtonToggleGroup
import com.trustvoice.app.R

/** The before and after spectrograms, and the switch that chooses which version is heard. */
class NoisePanel @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : LinearLayout(context, attrs) {
    private val view: SpectrogramView
    private val hear: View
    private val choice: MaterialButtonToggleGroup

    init {
        orientation = VERTICAL
        setBackgroundResource(R.drawable.bg_card)
        val p = (16 * resources.displayMetrics.density).toInt()
        setPadding(p, p, p, p)
        LayoutInflater.from(context).inflate(R.layout.view_noise, this, true)
        view = findViewById(R.id.noiseSpectrogram)
        hear = findViewById(R.id.noiseHear)
        choice = findViewById(R.id.noiseChoice)
        choice.addOnButtonCheckedListener { _, id, checked -> if (checked) view.source?.hear = version() }
        view.panels = listOf(
            BeforeAfter.Version.BEFORE to context.getString(R.string.noise_before),
            BeforeAfter.Version.AFTER to context.getString(R.string.noise_after),
        )
    }

    fun show(source: BeforeAfter?) {
        if (source === view.source) return
        source?.hear = version()
        view.source = source
    }

    private fun version() =
        if (choice.checkedButtonId == R.id.noiseAfter) BeforeAfter.Version.AFTER else BeforeAfter.Version.BEFORE

    /** Hides the switch when nothing is played back. */
    fun setHearing(on: Boolean) { hear.visibility = if (on) View.VISIBLE else View.GONE }
}
