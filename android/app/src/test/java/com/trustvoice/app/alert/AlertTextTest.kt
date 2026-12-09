package com.trustvoice.app.alert

import org.junit.Assert.assertEquals
import org.junit.Test
import java.util.Calendar

class AlertTextTest {
    private val at = Calendar.getInstance().apply { set(2026, 11, 9, 19, 34) }.time

    @Test fun includesCallerNumberAndWhoToCall() {
        assertEquals(
            "TrustVoice family alert: Manav (9000000002) may be on a scam call right now. Caller: 9876500001. " +
                "Detected: Lottery or prize. Time 07:34 PM. They were warned and stayed on the call. " +
                "Please call Manav (9000000002) to check. If money or an OTP was shared, call 1930 (cyber crime helpline) " +
                "or report at cybercrime.gov.in, and ask the bank to block the account.",
            AlertText.build("Manav", "9000000002", "9876500001", "Lottery or prize", at, stayed = true),
        )
    }

    @Test fun worksWithoutNameOrNumber() {
        assertEquals(
            "TrustVoice family alert: Your family member may be on a scam call right now. Caller: unknown number. " +
                "Detected: Lottery or prize. Time 07:34 PM. Please call them to check. If money or an OTP was shared, " +
                "call 1930 (cyber crime helpline) or report at cybercrime.gov.in, and ask the bank to block the account.",
            AlertText.build("  ", null, null, "Lottery or prize", at),
        )
    }
}
