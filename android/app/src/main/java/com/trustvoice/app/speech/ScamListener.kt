package com.trustvoice.app.speech

import com.trustvoice.app.scam.Category
import com.trustvoice.app.scam.ScamPhraseMatcher
import com.trustvoice.app.scam.ScamPhraseMatcher.CallContext
import com.trustvoice.app.scam.ScamPhraseMatcher.Level

/**
 * Turns the speech recognisers' text into scam alerts, the same way as the web phone
 * (`speech.js`, `ScamSpeechCheck.onText`).
 *
 * Each recogniser (channel: Hindi, English) has its own window of the last two final results and
 * the current partial result, so phrases that span two results still match; matches from all
 * channels are merged. Nothing is stored or shown: [onMatch] receives only the strongest
 * level, the categories and the reasons seen so far in this call, and only when they change.
 */
class ScamListener(private val context: CallContext, private val onMatch: (Best) -> Unit) {

    data class Best(val level: Level, val categories: Set<Category>, val reasons: List<String>)

    private class Window { val recent = ArrayDeque<String>(); var partial = "" }

    private val windows = mutableMapOf<String, Window>()

    /** Testing aid ("show what it hears"): receives each channel's latest words. Null by default. */
    @Volatile var onHeard: ((channel: String, text: String) -> Unit)? = null
    var best: Best? = null
        private set

    @Synchronized
    fun onText(text: String?, final: Boolean, channel: String = "") {
        val w = windows.getOrPut(channel) { Window() }
        val recent = w.recent
        if (final) {
            if (!text.isNullOrBlank()) recent.addLast(text)
            while (recent.size > 2) recent.removeFirst()
            w.partial = ""
        } else {
            w.partial = text.orEmpty()
        }
        val heard = (recent + w.partial).joinToString(" ").trim()
        if (heard.isNotEmpty()) onHeard?.invoke(channel, heard)
        val r = ScamPhraseMatcher.match(heard, context)
        if (r.level == Level.NONE) return
        val prev = best
        val level = if (prev == null || r.level > prev.level) r.level else prev.level
        val cats = LinkedHashSet<Category>().apply { prev?.let { addAll(it.categories) }; addAll(r.categories) }
        val reasons = LinkedHashSet<String>().apply { prev?.let { addAll(it.reasons) }; addAll(r.reasons) }.toList()
        val next = Best(level, cats, reasons)
        best = next
        if (prev == null || prev.level != level || prev.categories.size != cats.size) onMatch(next)
    }

    @Synchronized
    fun clear() = windows.clear()
}
