package com.trustvoice.app.spam

import android.content.Context
import com.trustvoice.app.util.ContactLookup
import com.trustvoice.app.util.Prefs

/** Gathers the local signals for a number and asks [SpamDecider]. */
object CallerCheck {
    data class Caller(val number: String?, val name: String?, val verdict: SpamDecider.Verdict)

    fun check(context: Context, number: String?): Caller {
        val store = SpamStore.get(context)
        val name = ContactLookup.name(context, number)
        val verdict = SpamDecider.decide(
            SpamDecider.Input(
                number = number,
                isContact = name != null,
                isBlocked = store.isBlocked(number),
                userReports = store.reportCount(number),
            ),
            Prefs.spamSettings(context),
        )
        return Caller(number, name, verdict)
    }

    fun label(caller: Caller): String = when {
        caller.verdict.seriesLabel != null -> caller.verdict.seriesLabel
        caller.verdict.action == SpamDecider.Action.BLOCK -> "Blocked: " + caller.verdict.reasons.joinToString(", ")
        caller.verdict.action == SpamDecider.Action.WARN -> "Possible spam: " + caller.verdict.reasons.joinToString(", ")
        caller.name != null -> "Saved contact"
        else -> "Not in your contacts"
    }
}
