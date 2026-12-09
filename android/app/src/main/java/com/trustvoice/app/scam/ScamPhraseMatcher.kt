package com.trustvoice.app.scam

/**
 * On-device scam phrase spotting for common Indian phone and message scams.
 *
 * It looks only for a fixed list of phrases. It keeps no transcript and sends nothing anywhere:
 * the caller gets back which categories matched. Today it runs on SMS text; later the same matcher
 * will run on the output of a small on-device keyword spotter for call audio.
 *
 * Phrases are in English, romanised Hindi (Hinglish) and Devanagari. The list is a starting point
 * written for this project, not taken from a labelled dataset; measure it before relying on it.
 */
object ScamPhraseMatcher {

    enum class Category(val label: String) {
        LOTTERY_PRIZE("Lottery or prize"),
        INVESTMENT("Investment or quick money"),
        AUTHORITY("Police, court or government impersonation"),
        KYC_OTP("Bank KYC, OTP or blocked account"),
        URGENT_MONEY("Urgent money request"),
        GOLD_TREASURE("Gold or treasure find"),
        REMOTE_ACCESS("Remote-access app"),
    }

    enum class Level { NONE, LOW, HIGH }

    data class Match(val category: Category, val phrase: String)

    data class Result(val level: Level, val matches: List<Match>) {
        val categories: Set<Category> get() = matches.map { it.category }.toSet()
    }

    val PHRASES: Map<Category, List<String>> = mapOf(
        Category.LOTTERY_PRIZE to listOf(
            "lottery", "you have won", "you won", "lucky draw", "lucky winner", "jackpot", "prize money",
            "claim your prize", "kbc", "inaam", "lottery lagi", "लॉटरी", "इनाम", "लकी ड्रा",
        ),
        Category.INVESTMENT to listOf(
            "guaranteed returns", "guaranteed profit", "double your money", "high returns", "stock tips",
            "trading group", "crypto", "task based job", "work from home earn", "paisa double", "paise double",
            "निवेश", "मुनाफा", "पैसा डबल",
        ),
        Category.AUTHORITY to listOf(
            "digital arrest", "arrest warrant", "cbi", "narcotics", "customs", "court notice", "police case",
            "income tax notice", "your sim will be blocked", "trai", "fedex parcel", "drugs in your parcel",
            "गिरफ्तार", "पुलिस", "डिजिटल अरेस्ट",
        ),
        Category.KYC_OTP to listOf(
            "otp", "kyc", "account blocked", "account will be blocked", "card blocked", "pan update",
            "verification code", "share the code", "update your kyc", "ओटीपी", "केवाईसी", "खाता बंद",
        ),
        Category.URGENT_MONEY to listOf(
            "send money", "transfer money", "transfer the money", "urgent", "immediately", "right now",
            "upi", "gpay", "phonepe", "paise bhejo", "paisa bhejo", "jaldi bhejo", "turant", "abhi bhejo",
            "पैसे भेजो", "तुरंत", "जल्दी",
        ),
        Category.GOLD_TREASURE to listOf(
            "found gold", "gold coins", "gold in my farm", "treasure", "buried gold", "sona mila", "khajana",
            "सोना मिला", "खजाना", "सोने के सिक्के",
        ),
        Category.REMOTE_ACCESS to listOf(
            "anydesk", "teamviewer", "quicksupport", "screen share", "install this app", "download this app",
        ),
    )

    private val compiled: List<Triple<Category, String, Regex>> = PHRASES.flatMap { (cat, phrases) ->
        phrases.map { p -> Triple(cat, p, phraseRegex(p)) }
    }

    private fun phraseRegex(phrase: String): Regex {
        val body = phrase.split(' ').joinToString("\\s+") { Regex.escape(it) }
        // Word boundaries for Latin text; Devanagari is matched as a substring because \b is ASCII-only.
        return if (phrase.any { it in 'a'..'z' }) Regex("(?<![a-z0-9])$body(?![a-z0-9])") else Regex(body)
    }

    fun normalise(text: String): String =
        text.lowercase().replace(Regex("[^\\p{L}\\p{M}\\p{N}]+"), " ").trim()

    fun match(text: String?): Result {
        if (text.isNullOrBlank()) return Result(Level.NONE, emptyList())
        val t = normalise(text)
        val matches = compiled.filter { it.third.containsMatchIn(t) }.map { Match(it.first, it.second) }
        val cats = matches.map { it.category }.toSet()
        val level = when {
            cats.isEmpty() -> Level.NONE
            cats.size >= 2 -> Level.HIGH
            else -> Level.LOW
        }
        return Result(level, matches)
    }
}
