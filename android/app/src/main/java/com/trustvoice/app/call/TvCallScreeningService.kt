package com.trustvoice.app.call

import android.telecom.Call
import android.telecom.CallScreeningService
import com.trustvoice.app.spam.CallerCheck
import com.trustvoice.app.spam.SpamDecider

/**
 * Number-based filtering before an incoming call rings. Only the number is seen here; no audio.
 * Calls are logged even when blocked so the user can review them.
 */
class TvCallScreeningService : CallScreeningService() {
    override fun onScreenCall(details: Call.Details) {
        val response = CallResponse.Builder()
        if (details.callDirection == Call.Details.DIRECTION_INCOMING) {
            val caller = CallerCheck.check(this, details.handle?.schemeSpecificPart)
            if (caller.verdict.action == SpamDecider.Action.BLOCK) {
                response.setDisallowCall(true).setRejectCall(true).setSkipNotification(true).setSkipCallLog(false)
            }
        }
        respondToCall(details, response.build())
    }
}
