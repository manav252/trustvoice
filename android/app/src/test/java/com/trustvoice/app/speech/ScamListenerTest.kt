package com.trustvoice.app.speech

import com.trustvoice.app.scam.Category
import com.trustvoice.app.scam.ScamPhraseMatcher.CallContext
import com.trustvoice.app.scam.ScamPhraseMatcher.Level
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ScamListenerTest {
    private val unknown = CallContext(callerIsContact = false, callerSeries = null)

    @Test fun phraseSplitAcrossTwoResultsStillMatches() {
        val seen = mutableListOf<ScamListener.Best>()
        val l = ScamListener(unknown) { seen += it }
        l.onText("नमस्ते मैं साइबर", true)
        l.onText("पुलिस से बात कर रहा हूं", true)
        assertEquals(Level.HIGH, l.best?.level)
        assertTrue(Category.AUTHORITY in l.best!!.categories)
        assertEquals(1, seen.size)
    }

    @Test fun categoriesAccumulateAndOnlyChangesAreReported() {
        val seen = mutableListOf<ScamListener.Best>()
        val l = ScamListener(unknown) { seen += it }
        l.onText("आप लॉटरी", false)           // partial: weak lottery -> low
        l.onText("आप लॉटरी जीत गए हो", true)   // strong -> high
        l.onText("आप लॉटरी जीत गए हो", false)  // same again: no new report
        l.onText("ओटीपी बताइए", true)          // new category
        assertEquals(listOf(Level.LOW, Level.HIGH, Level.HIGH), seen.map { it.level })
        assertTrue(seen.last().categories.containsAll(listOf(Category.LOTTERY_PRIZE, Category.BANK_ACCOUNT)))
    }

    @Test fun ordinaryTalkIsSilent() {
        val l = ScamListener(unknown) { error("no match expected") }
        listOf("कल शाम को मिलते हैं", "खाना खा लिया क्या", "बेटा घर कब आओगे").forEach { l.onText(it, true) }
        assertNull(l.best)
    }

    @Test fun oldTextIsDropped() {
        val l = ScamListener(unknown) {}
        l.onText("मैं साइबर", true)
        l.onText("कुछ और", true)
        l.onText("बात", true)
        l.onText("पुलिस वाला", true) // "साइबर" is now three results back
        assertEquals(Level.HIGH, l.best?.level) // plain police claim from unknown number: still high
        assertTrue(l.best!!.reasons.none { it == "Typical scam claim" })
    }

    @Test fun hindiAndEnglishRecognisersKeepSeparateWindows() {
        val l = ScamListener(unknown) {}
        // The English recogniser hears the claim in two results while the Hindi one writes noise in between.
        l.onText("your bank", true, "EN")
        l.onText("योर बैंक", true, "HI")
        l.onText("अकाउंट हैज", true, "HI")
        l.onText("account has been blocked", true, "EN")
        assertEquals(Level.HIGH, l.best?.level)
        assertTrue(Category.BANK_ACCOUNT in l.best!!.categories)
    }

    @Test fun spelledOutOtpFromEnglishRecogniser() {
        val l = ScamListener(unknown) {}
        l.onText("please share the o t p", true, "EN")
        assertEquals(Level.HIGH, l.best?.level)
    }
}
