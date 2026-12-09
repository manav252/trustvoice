package com.trustvoice.app.alert

import com.trustvoice.app.alert.FamilyPolicy.Sent
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

/** Same cases as the web phone test "family alerts stay rare". */
class FamilyPolicyTest {
    private val now = 1_796_000_000_000L
    private val h = 3_600_000L

    @Test fun firstAlertIsAllowed() = assertNull(FamilyPolicy.blockedReason(emptyList(), "9876500001", now))

    @Test fun sameScammerOncePerDay() {
        assertNotNull(FamilyPolicy.blockedReason(listOf(Sent("9876500001", now - 2 * h)), "9876500001", now))
        assertNull(FamilyPolicy.blockedReason(listOf(Sent("9876500001", now - 25 * h)), "9876500001", now))
    }

    @Test fun atMostThreeADay() {
        val three = (1..3).map { Sent("900000000$it", now - it * h) }
        assertNotNull(FamilyPolicy.blockedReason(three, "9876500001", now))
    }

    @Test fun logRoundTrips() {
        val log = listOf(Sent("9876500001", now), Sent("9000000003", now - h))
        assertEquals(log, FamilyPolicy.decode(FamilyPolicy.encode(log)))
        assertEquals(emptyList<Sent>(), FamilyPolicy.decode(null))
    }
}
