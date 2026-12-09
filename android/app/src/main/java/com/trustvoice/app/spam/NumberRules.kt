package com.trustvoice.app.spam

/**
 * Number normalisation and the Indian regulator's (TRAI) number series.
 *
 * TRAI reserves the 1600 series for service and transactional calls from banks, financial
 * institutions and government bodies, and the 140 series for promotional calls. TRAI has
 * stated that calls from the 1600 series must not be tagged, filtered or blocked, and that
 * promotional (140) calls are controlled through the DND registry. This app therefore never
 * blocks or labels either series as spam; it only shows what the series officially is.
 * Re-check the current TRAI directions before release.
 */
object NumberRules {

    enum class Series(val description: String?) {
        /** 1600 series (1600–1609): service and transactional calls from banks, insurers, government. */
        SERVICE_1600("Registered service number (TRAI 1600 series)"),
        /** 140 series: promotional calls; the user controls these through the DND registry. */
        PROMOTIONAL_140("Promotional number (TRAI 140 series)"),
        NONE(null),
    }

    /** Digits only, with an Indian country code or trunk 0 removed from 10-digit numbers. */
    fun normalise(raw: String?): String {
        if (raw == null) return ""
        val digits = raw.filter { it.isDigit() }
        return when {
            digits.length == 12 && digits.startsWith("91") -> digits.substring(2)
            digits.length == 11 && digits.startsWith("0") -> digits.substring(1)
            else -> digits
        }
    }

    fun series(raw: String?): Series {
        val n = normalise(raw)
        if (n.length != 10) return Series.NONE
        return when {
            n.startsWith("160") -> Series.SERVICE_1600
            n.startsWith("140") -> Series.PROMOTIONAL_140
            else -> Series.NONE
        }
    }

    /** Series that this app must not tag, filter or block. */
    fun isProtected(raw: String?): Boolean = series(raw) != Series.NONE

    /** Indian mobile numbers are 10 digits starting 6–9. */
    fun isIndianMobile(raw: String?): Boolean {
        val n = normalise(raw)
        return n.length == 10 && n[0] in '6'..'9'
    }
}
