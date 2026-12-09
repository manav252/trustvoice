package com.trustvoice.app.speech

import com.trustvoice.app.scam.Category
import com.trustvoice.app.scam.ScamPhraseMatcher
import com.trustvoice.app.scam.ScamPhraseMatcher.CallContext
import com.trustvoice.app.scam.ScamPhraseMatcher.Level

/**
 * Turns the speech recogniser's text into scam alerts, the same way as the web phone
 * (`speech.js`, `ScamSpeechCheck.onText`).
 *
 * Only the last two final results and the current partial result are held, so phrases that span
 * two results still match. Nothing is stored or shown: [onMatch] receives only the strongest
 * level, the categories and the reasons seen so far in this call, and only when they change.
 */
class ScamListener(private val context: CallContext, private val onMatch: (Best) -> Unit) {

    data class Best(val level: Level, val categories: Set<Category>, val reasons: List<String>)

    private val recent = ArrayDeque<String>()
    private var partial = ""
    var best: Best? = null
        private set

    fun onText(text: String?, final: Boolean) {
        if (final) {
            if (!text.isNullOrBlank()) recent.addLast(text)
            while (recent.size > 2) recent.removeFirst()
            partial = ""
        } else {
            partial = text.orEmpty()
        }
        val r = ScamPhraseMatcher.match((recent + partial).joinToString(" "), context)
        if (r.level == Level.NONE) return
        val prev = best
        val level = if (prev == null || r.level > prev.level) r.level else prev.level
        val cats = LinkedHashSet<Category>().apply { prev?.let { addAll(it.categories) }; addAll(r.categories) }
        val reasons = LinkedHashSet<String>().apply { prev?.let { addAll(it.reasons) }; addAll(r.reasons) }.toList()
        val next = Best(level, cats, reasons)
        best = next
        if (prev == null || prev.level != level || prev.categories.size != cats.size) onMatch(next)
    }

    fun clear() {
        recent.clear()
        partial = ""
    }
}
