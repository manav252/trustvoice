package com.trustvoice.app.spam

/**
 * Number-based call decision. Pure Kotlin so it can be unit-tested.
 *
 * Signals available today are local only: the user's own block list and reports, whether the
 * caller is a saved contact, and whether the number is withheld. There is no community spam
 * database yet; that needs a server and a data source, and will plug in as [Input.communityScore].
 *
 * The weights below are product defaults, not measured values. Tune them once real reports exist.
 */
object SpamDecider {

    enum class Action { ALLOW, WARN, BLOCK }

    data class Input(
        val number: String?,
        val isContact: Boolean,
        val isBlocked: Boolean,
        val userReports: Int,
        /** 0..1 from a future community database; null when unavailable. */
        val communityScore: Float? = null,
    )

    data class Settings(
        val autoBlock: Boolean = false,
        val blockHidden: Boolean = false,
        /** Auto-block only at or above this score (0..1). */
        val blockThreshold: Float = 0.9f,
        /** Show a warning at or above this score (0..1). */
        val warnThreshold: Float = 0.5f,
    )

    data class Verdict(
        val action: Action,
        val score: Float,
        val reasons: List<String>,
        /** Official label for TRAI series numbers; never a spam label. */
        val seriesLabel: String? = null,
    )

    const val HIDDEN_SCORE = 0.6f
    const val FIRST_REPORT_SCORE = 0.6f
    const val EXTRA_REPORT_SCORE = 0.15f

    fun decide(input: Input, settings: Settings): Verdict {
        val series = NumberRules.series(input.number)
        if (series != NumberRules.Series.NONE) {
            // TRAI: 1600 and 140 series must not be tagged or blocked by apps.
            return Verdict(Action.ALLOW, 0f, emptyList(), series.description)
        }
        if (input.isContact && !input.isBlocked) {
            return Verdict(Action.ALLOW, 0f, listOf("Saved contact"))
        }

        val reasons = mutableListOf<String>()
        var score = 0f
        val hidden = NumberRules.normalise(input.number).isEmpty()

        if (input.isBlocked) {
            score = 1f
            reasons += "On your block list"
        }
        if (input.userReports > 0) {
            val s = (FIRST_REPORT_SCORE + EXTRA_REPORT_SCORE * (input.userReports - 1)).coerceAtMost(1f)
            score = maxOf(score, s)
            reasons += if (input.userReports == 1) "You reported this number" else "You reported this number ${input.userReports} times"
        }
        if (hidden) {
            score = maxOf(score, HIDDEN_SCORE)
            reasons += "Number withheld"
        }
        input.communityScore?.let {
            score = maxOf(score, it.coerceIn(0f, 1f))
            if (it >= settings.warnThreshold) reasons += "Reported by other users"
        }

        val action = when {
            input.isBlocked -> Action.BLOCK
            hidden && settings.blockHidden -> Action.BLOCK
            settings.autoBlock && score >= settings.blockThreshold -> Action.BLOCK
            score >= settings.warnThreshold -> Action.WARN
            else -> Action.ALLOW
        }
        return Verdict(action, score, reasons)
    }
}
