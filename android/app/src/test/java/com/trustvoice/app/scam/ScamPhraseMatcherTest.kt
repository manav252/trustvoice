package com.trustvoice.app.scam

import com.trustvoice.app.scam.ScamPhraseMatcher.CallContext
import com.trustvoice.app.scam.ScamPhraseMatcher.Level
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Mirrors tests/js/phone_logic.test.mjs so both apps behave the same. */
class ScamPhraseMatcherTest {
    private val unknown = CallContext(callerIsContact = false, callerSeries = null)

    @Test fun ordinaryMessageIsClean() {
        assertEquals(Level.NONE, ScamPhraseMatcher.match("See you at 6 near the station, bring the charger").level)
        assertEquals(Level.NONE, ScamPhraseMatcher.match(null).level)
    }

    @Test fun deliveryOtpGetsTheDoorTip() {
        val r = ScamPhraseMatcher.match("aapka parcel aaya hai, otp share kijiye")
        assertEquals(Level.HIGH, r.level)
        assertTrue(ScamPhrases.DELIVERY_TIP in r.reasons)
        assertTrue(ScamPhrases.DELIVERY_TIP !in ScamPhraseMatcher.match("otp bataiye").reasons)
    }

    @Test fun kycOtpWithUrgencyIsHigh() {
        val r = ScamPhraseMatcher.match("Dear customer your account will be blocked today. Update your KYC immediately and share the OTP.")
        assertEquals(Level.HIGH, r.level)
        assertTrue(Category.BANK_ACCOUNT in r.categories)
        assertTrue(Category.URGENT_MONEY in r.categories)
    }

    @Test fun hinglishAndDevanagari() {
        assertTrue(Category.URGENT_MONEY in ScamPhraseMatcher.match("Beta jaldi bhejo 10000, paise bhejo abhi").categories)
        assertTrue(Category.GOLD_TREASURE in ScamPhraseMatcher.match("खेत में खुदाई में सोना मिला है").categories)
        assertTrue(Category.AUTHORITY in ScamPhraseMatcher.match("आपके खिलाफ डिजिटल अरेस्ट वारंट है").categories)
    }

    @Test fun wordBoundaries() {
        assertEquals(Level.NONE, ScamPhraseMatcher.match("The hotpot place and cupid cafe").level)
    }

    @Test fun spokenScamClaimsAreHigh() {
        listOf(
            "aap lottery jeet gaye ho", "aapka bank account hack ho gaya hai", "main cyber police se baat kar raha hoon",
            "आप लॉटरी जीत गए हो", "आपका बैंक अकाउंट हैक हो गया है", "मैं साइबर पुलिस से बात कर रहा हूं",
            "आपके नाम पर गिरफ्तारी का वारंट है", "खेत में खुदाई में सोना मिला है", "पैसा डबल हो जाएगा गारंटी है",
        ).forEach { assertEquals(it, Level.HIGH, ScamPhraseMatcher.match(it, unknown).level) }
    }

    @Test fun ordinaryHindiIsClean() {
        listOf(
            "कल शाम को मिलते हैं खाना खा लिया क्या", "मैं ऑफिस से बात कर रहा हूँ मीटिंग पाँच बजे है",
            "बेटा घर कब आओगे मम्मी याद कर रही है", "आज बारिश बहुत हो रही है छाता लेकर जाना",
        ).forEach { assertEquals(it, Level.NONE, ScamPhraseMatcher.match(it, unknown).level) }
    }

    @Test fun policeClaimDependsOnCaller() {
        val t = "पुलिस स्टेशन से बोल रहा हूं"
        assertEquals(Level.HIGH, ScamPhraseMatcher.match(t, unknown).level)
        assertEquals(Level.LOW, ScamPhraseMatcher.match(t, CallContext(true, null)).level)
        assertEquals(Level.LOW, ScamPhraseMatcher.match(t, CallContext(false, "Bank, financial or government (TRAI 1600)")).level)
        assertEquals(Level.LOW, ScamPhraseMatcher.match("जल्दी पैसे भेजो", unknown).level)
    }

    /** The same file the web phone tests read, so both apps must agree sentence by sentence. */
    @Test fun sharedSentences() {
        val rows = java.io.File("../../tests/scam_sentences.tsv").readLines()
            .filter { it.isNotBlank() && !it.startsWith("#") }.map { it.split('\t') }
        assertTrue(rows.size >= 50)
        for ((level, text) in rows) assertEquals(text, Level.valueOf(level.uppercase()), ScamPhraseMatcher.match(text, unknown).level)
    }

    // Same cases as tests/js/phone_logic.test.mjs ("contact asking for money").
    @Test fun contactAskingForMoney() {
        for (t in listOf("mujhe 5000 rupaye bhej do abhi", "paise bhej do jaldi", "please send 5000 urgently",
            "is number pe 2000 transfer kar do", "mera phone kho gaya, is number pe paise bhejo",
            "hospital mein hoon 10000 bhejo", "जल्दी 5000 रुपये भेज दो")) assertTrue(t, ScamPhraseMatcher.contactMoneyAsk(t))
        for (t in listOf("beta paise bhej dena kal", "pizza ke paise bhej de", "abhi paise bhej deta hoon",
            "maine 5000 bhej diye", "kal 500 de dena", "hi beta", "abhi aa raha hoon"))
            assertFalse(t, ScamPhraseMatcher.contactMoneyAsk(t))
    }

    @Test fun contactMessagesOnlyFlagUnusualAsks() {
        assertEquals(null, ScamPhraseMatcher.messageCheck("hi beta, khana kha liya?", "Papa"))
        val money = ScamPhraseMatcher.messageCheck("papa urgent 5000 bhej do", "Papa")!!
        assertEquals("Papa", money.contact)
        assertEquals(ScamPhraseMatcher.Level.HIGH, money.level)
        assertEquals("Papa", ScamPhraseMatcher.messageCheck("apna OTP bata do", "Papa")?.contact)
        assertEquals(null, ScamPhraseMatcher.messageCheck("hello", null))
    }
}
