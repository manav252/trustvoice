package com.trustvoice.app.scam

import com.trustvoice.app.scam.ScamPhraseMatcher.Category
import com.trustvoice.app.scam.ScamPhraseMatcher.Level
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ScamPhraseMatcherTest {
    @Test fun ordinaryMessageIsClean() {
        assertEquals(Level.NONE, ScamPhraseMatcher.match("See you at 6 near the station, bring the charger").level)
        assertEquals(Level.NONE, ScamPhraseMatcher.match(null).level)
    }

    @Test fun kycOtpWithUrgencyIsHigh() {
        val r = ScamPhraseMatcher.match("Dear customer your account will be blocked today. Update your KYC immediately and share the OTP.")
        assertEquals(Level.HIGH, r.level)
        assertTrue(Category.KYC_OTP in r.categories)
        assertTrue(Category.URGENT_MONEY in r.categories)
    }

    @Test fun lottery() {
        val r = ScamPhraseMatcher.match("Congratulations! You have won Rs 25,00,000 in KBC lucky draw")
        assertTrue(Category.LOTTERY_PRIZE in r.categories)
    }

    @Test fun hinglishAndDevanagari() {
        assertTrue(Category.URGENT_MONEY in ScamPhraseMatcher.match("Beta jaldi bhejo 10000, paise bhejo abhi").categories)
        assertTrue(Category.GOLD_TREASURE in ScamPhraseMatcher.match("खेत में खुदाई में सोना मिला है, सस्ते में दे देंगे").categories)
        assertTrue(Category.AUTHORITY in ScamPhraseMatcher.match("आपके खिलाफ डिजिटल अरेस्ट वारंट है").categories)
    }

    @Test fun wordBoundaries() {
        // "otp" inside another word must not match; "upi" inside "cupid" must not match.
        assertEquals(Level.NONE, ScamPhraseMatcher.match("The hotpot place and cupid cafe").level)
    }

    @Test fun goldFarmScam() {
        val r = ScamPhraseMatcher.match("Found gold coins in my farm while digging, need money urgent to transport, send money on UPI")
        assertEquals(Level.HIGH, r.level)
        assertTrue(Category.GOLD_TREASURE in r.categories)
    }
}
