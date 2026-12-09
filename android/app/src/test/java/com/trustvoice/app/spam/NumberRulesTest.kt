package com.trustvoice.app.spam

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NumberRulesTest {
    @Test fun normalisesIndianFormats() {
        assertEquals("9876543210", NumberRules.normalise("+91 98765 43210"))
        assertEquals("9876543210", NumberRules.normalise("09876543210"))
        assertEquals("9876543210", NumberRules.normalise("98765-43210"))
        assertEquals("", NumberRules.normalise(null))
        assertEquals("12345", NumberRules.normalise("12345"))
    }

    @Test fun detectsTraiSeries() {
        assertEquals(NumberRules.Series.SERVICE_1600, NumberRules.series("1600123456"))
        assertEquals(NumberRules.Series.SERVICE_1600, NumberRules.series("+91 1601 234 567"))
        assertEquals(NumberRules.Series.PROMOTIONAL_140, NumberRules.series("1401234567"))
        assertEquals(NumberRules.Series.NONE, NumberRules.series("9876543210"))
        assertEquals(NumberRules.Series.NONE, NumberRules.series("140"))
    }

    @Test fun indianMobile() {
        assertTrue(NumberRules.isIndianMobile("+919876543210"))
        assertFalse(NumberRules.isIndianMobile("1600123456"))
    }
}
