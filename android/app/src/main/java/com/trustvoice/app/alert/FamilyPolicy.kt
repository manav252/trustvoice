package com.trustvoice.app.alert

/**
 * Keeps family alerts rare enough to be taken seriously. Same rules as the web phone (FAMILY and
 * familyAlertAllowed in logic.js): by default favourites are told only if the person is still on
 * the call [DELAY_MS] after the warning; one alert per scam number per day; at most [DAILY_MAX] a day.
 */
object FamilyPolicy {
    const val DELAY_MS = 20_000L
    const val PER_CALLER_MS = 24 * 3600_000L
    const val DAILY_MAX = 3

    data class Sent(val peer: String, val at: Long)

    /** Null if an alert may be sent, otherwise the reason it may not. */
    fun blockedReason(log: List<Sent>, peer: String, now: Long): String? {
        val recent = log.filter { now - it.at < PER_CALLER_MS }
        return when {
            recent.any { it.peer == peer } -> "they were already alerted about this number in the last 24 hours"
            recent.size >= DAILY_MAX -> "$DAILY_MAX family alerts were already sent today"
            else -> null
        }
    }

    fun encode(log: List<Sent>): String = log.joinToString(";") { "${it.peer}@${it.at}" }

    fun decode(s: String?): List<Sent> = s.orEmpty().split(';').mapNotNull {
        val i = it.lastIndexOf('@')
        if (i <= 0) null else it.substring(i + 1).toLongOrNull()?.let { at -> Sent(it.substring(0, i), at) }
    }
}
