package com.trustvoice.app.alert

import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** The family alert SMS. Same wording as the web phone's alert message. */
object AlertText {
    fun build(myName: String?, myNumber: String?, caller: String?, detected: String, at: Date): String {
        val me = listOfNotNull(myName?.trim()?.takeIf { it.isNotEmpty() }, myNumber?.takeIf { it.isNotBlank() }?.let { "($it)" })
            .joinToString(" ").ifEmpty { "Your family member" }
        val time = SimpleDateFormat("hh:mm a", Locale.ENGLISH).format(at)
        val callBack = if (myNumber.isNullOrBlank()) "them" else me
        return "TrustVoice family alert: $me may be on a scam call right now. " +
            "Caller: ${caller ?: "unknown number"}. Detected: $detected. Time $time. Please call $callBack to check."
    }
}
