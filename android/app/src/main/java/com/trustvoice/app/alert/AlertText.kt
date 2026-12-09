package com.trustvoice.app.alert

import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** The family alert SMS. Same wording as the web phone (familyAlertText in logic.js). */
object AlertText {
    fun build(myName: String?, myNumber: String?, caller: String?, detected: String, at: Date, stayed: Boolean = false): String {
        val me = listOfNotNull(myName?.trim()?.takeIf { it.isNotEmpty() }, myNumber?.takeIf { it.isNotBlank() }?.let { "($it)" })
            .joinToString(" ").ifEmpty { "Your family member" }
        val time = SimpleDateFormat("hh:mm a", Locale.ENGLISH).format(at)
        val callBack = if (myNumber.isNullOrBlank()) "them" else me
        return "TrustVoice family alert: $me may be on a scam call right now. " +
            "Caller: ${caller ?: "unknown number"}. Detected: $detected. Time $time." +
            (if (stayed) " They were warned and stayed on the call." else "") +
            " Please call $callBack to check. If money or an OTP was shared, call 1930 (cyber crime helpline) or report at" +
            " cybercrime.gov.in, and ask the bank to block the account."
    }
}
