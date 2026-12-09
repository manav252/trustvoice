package com.trustvoice.app.spam

import com.trustvoice.app.spam.SpamDecider.Action
import com.trustvoice.app.spam.SpamDecider.Input
import com.trustvoice.app.spam.SpamDecider.Settings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Test

class SpamDeciderTest {
    private val stranger = Input("9876543210", isContact = false, isBlocked = false, userReports = 0)

    @Test fun unknownNumberIsAllowed() {
        assertEquals(Action.ALLOW, SpamDecider.decide(stranger, Settings()).action)
    }

    @Test fun blockListAlwaysBlocks() {
        assertEquals(Action.BLOCK, SpamDecider.decide(stranger.copy(isBlocked = true), Settings()).action)
    }

    @Test fun reportsWarnUntilAutoBlockIsOn() {
        val reported = stranger.copy(userReports = 3)   // 0.6 + 2 * 0.15 = 0.9
        assertEquals(Action.WARN, SpamDecider.decide(reported, Settings()).action)
        assertEquals(Action.BLOCK, SpamDecider.decide(reported, Settings(autoBlock = true, blockThreshold = 0.9f)).action)
        assertEquals(Action.WARN, SpamDecider.decide(reported, Settings(autoBlock = true, blockThreshold = 0.95f)).action)
    }

    @Test fun withheldNumbers() {
        val hidden = stranger.copy(number = null)
        assertEquals(Action.WARN, SpamDecider.decide(hidden, Settings()).action)
        assertEquals(Action.BLOCK, SpamDecider.decide(hidden, Settings(blockHidden = true)).action)
    }

    @Test fun contactsAreAllowed() {
        assertEquals(Action.ALLOW, SpamDecider.decide(stranger.copy(isContact = true, userReports = 5), Settings(autoBlock = true)).action)
    }

    @Test fun traiSeriesIsNeverBlockedOrTagged() {
        val bank = Input("1600123456", isContact = false, isBlocked = true, userReports = 9, communityScore = 1f)
        val v = SpamDecider.decide(bank, Settings(autoBlock = true, blockThreshold = 0.5f))
        assertEquals(Action.ALLOW, v.action)
        assertEquals(0, v.reasons.size)
        assertNotNull(v.seriesLabel)
        val promo = SpamDecider.decide(bank.copy(number = "1401234567"), Settings(autoBlock = true))
        assertEquals(Action.ALLOW, promo.action)
    }

    @Test fun communityScoreFeedsIn() {
        val v = SpamDecider.decide(stranger.copy(communityScore = 0.97f), Settings(autoBlock = true))
        assertEquals(Action.BLOCK, v.action)
    }
}
