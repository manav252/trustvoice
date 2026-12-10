package com.trustvoice.app.scam

import java.util.Locale

/**
 * On-device scam phrase spotting for common Indian phone and message scams.
 *
 * Same rules as the web phone (`backend/app/static/phone/logic.js`, `matchScam`); the phrase
 * lists are generated from that file into [ScamPhrases]. It looks only for fixed phrases, keeps
 * no transcript and sends nothing anywhere. It runs on SMS text and on the call speech
 * recogniser's output.
 *
 * - A "strong" phrase is a complete scam claim and is high risk on its own.
 * - "Weak" phrases are high risk only together with a second category.
 * - Word combinations catch claims said in many ways: an account word near a trouble word
 *   ("aapka account band / freeze / suspend ho gaya hai") is weak, and strong with "you/your";
 *   any request for an OTP or PIN is strong unless negated ("OTP share mat karna").
 * - In a call, a police or government claim from a number that is neither a saved contact nor a
 *   TRAI 1600 number is high risk.
 *
 * The lists were written for this project, not taken from a labelled dataset; measure them
 * before relying on them.
 */
object ScamPhraseMatcher {

    enum class Level { NONE, LOW, HIGH }

    data class Match(val category: Category, val phrase: String, val strong: Boolean)

    data class Result(val level: Level, val matches: List<Match>, val reasons: List<String>) {
        val categories: Set<Category> get() = matches.mapTo(LinkedHashSet()) { it.category }
    }

    /** Call context: whether the caller is a saved contact, and the TRAI series label if any. */
    data class CallContext(val callerIsContact: Boolean, val callerSeries: String?)

    private class Compiled(val category: Category, val phrase: String, val strong: Boolean, val regex: Regex)

    private val compiled: List<Compiled> = ScamPhrases.PHRASES.flatMap { (cat, tiers) ->
        tiers.strong.map { Compiled(cat, it, true, phraseRegex(it)) } +
            tiers.weak.map { Compiled(cat, it, false, phraseRegex(it)) }
    }

    // A phrase must start at a word start in any script; Latin phrases must also end at a word
    // end ("otp" not in "hotpot"), while Devanagari phrases may take a suffix (पुलिस -> पुलिसवाले).
    private fun phraseRegex(phrase: String): Regex {
        val body = phrase.split(' ').joinToString("\\s+") { Regex.escape(it) }
        val latin = phrase.any { it in 'a'..'z' }
        val end = if (latin) "(?![\\p{L}\\p{M}\\p{N}])" else ""
        return Regex("(?<![\\p{L}\\p{M}\\p{N}])$body$end")
    }

    private val invisible = Regex("[\\u200B-\\u200D\\u2060\\uFEFF\\u00AD]")
    private val spelledLetters = Regex("(?<![\\p{L}\\p{M}\\p{N}])[a-z](?: [a-z])+(?![\\p{L}\\p{M}\\p{N}])")

    /**
     * Unicode NFC, drop invisible joiners, fold look-alike Devanagari spellings (ा+ॅ -> ॉ, हूँ/हूं),
     * lower-case, drop punctuation, and join letters the English recogniser spells out ("o t p" -> "otp").
     */
    fun normalise(text: String): String {
        val t = java.text.Normalizer.normalize(text, java.text.Normalizer.Form.NFC)
            .replace(invisible, "").replace("\u093E\u0945", "\u0949")
            .lowercase(Locale.ROOT).replace('ँ', 'ं').replace(Regex("[^\\p{L}\\p{M}\\p{N}]+"), " ").trim()
        return spelledLetters.replace(t) { it.value.replace(" ", "") }
    }

    private val youWords = ScamPhrases.YOU_WORDS.toSet()
    private val negations = ScamPhrases.NEGATIONS.toSet()

    private class ComboHit(val category: Category, val phrase: String?, val strong: Boolean, val negated: Boolean)

    /** Same as comboMatches in logic.js. */
    private fun comboMatches(tokens: List<String>): List<ComboHit> = ScamPhrases.COMBOS.mapNotNull { c ->
        val a = c.a.toSet()
        val b = c.b.toSet()
        var best: ComboHit? = null
        for (i in tokens.indices) {
            if (tokens[i] !in a) continue
            for (j in tokens.indices) {
                if (tokens[j] !in b || i == j || kotlin.math.abs(i - j) > c.gap) continue
                val start = minOf(i, j)
                val end = maxOf(i, j)
                if (c.negatable && tokens.subList(maxOf(0, start - 3), minOf(tokens.size, end + 3)).any { it in negations }) {
                    if (best == null) best = ComboHit(c.category, null, false, true)
                    continue
                }
                val you = tokens.subList(maxOf(0, start - 3), end).any { it in youWords }
                if (c.youOnly && !you) continue
                val strong = c.strong || tokens[j] in c.strongB || you
                if (best == null || best.negated || (strong && !best.strong)) best = ComboHit(c.category, "${tokens[i]} … ${tokens[j]}", strong, false)
            }
        }
        best
    }

    private val cmMoney = Regex(ScamPhrases.CONTACT_MONEY_MONEY)
    private val cmSend = Regex(ScamPhrases.CONTACT_MONEY_SEND)
    private val cmUrgent = Regex(ScamPhrases.CONTACT_MONEY_URGENT)
    private val cmNewNumber = Regex(ScamPhrases.CONTACT_MONEY_NEW_NUMBER)

    /**
     * A message from a saved contact that asks for money urgently or "on this new number": unusual,
     * because the contact's account may have been taken over. Same as contactMoneyAsk in logic.js.
     */
    fun contactMoneyAsk(text: String?): Boolean {
        if (text.isNullOrBlank()) return false
        val t = normalise(text)
        return cmMoney.containsMatchIn(t) && cmSend.containsMatchIn(t) &&
            (cmUrgent.containsMatchIn(t) || cmNewNumber.containsMatchIn(t))
    }

    /**
     * The check for one incoming message. From an unknown sender: any scam sign. From a saved
     * contact: only a high-risk claim or an urgent money request, reported as unusual for them.
     */
    fun messageCheck(text: String?, contactName: String?): MessageCheck? {
        val r = match(text)
        if (contactName == null) return if (r.level == Level.NONE) null else MessageCheck(r.level, r.categories.toList(), r.reasons, null)
        if (r.level == Level.HIGH) return MessageCheck(Level.HIGH, r.categories.toList(), r.reasons, contactName)
        if (contactMoneyAsk(text)) return MessageCheck(Level.HIGH, listOf(Category.URGENT_MONEY), emptyList(), contactName)
        return null
    }

    /** [contact] is set when the sender is a saved contact. */
    data class MessageCheck(val level: Level, val categories: List<Category>, val reasons: List<String>, val contact: String?)

    fun match(text: String?, call: CallContext? = null): Result {
        if (text.isNullOrBlank()) return Result(Level.NONE, emptyList(), emptyList())
        val t = normalise(text)
        val combos = comboMatches(t.split(' '))
        // A warning such as "never share your OTP" cancels the weak signs of its category.
        val negated = combos.filter { it.negated }.map { it.category }.toSet()
        val matches = compiled.filter { it.regex.containsMatchIn(t) }.map { Match(it.category, it.phrase, it.strong) }
            .filter { it.strong || it.category !in negated } +
            combos.filter { !it.negated }.map { Match(it.category, it.phrase!!, it.strong) }
        val cats = matches.map { it.category }.toSet()
        val reasons = mutableListOf<String>()
        var level = if (cats.isEmpty()) Level.NONE else Level.LOW
        if (matches.any { it.strong }) { level = Level.HIGH; reasons += "Typical scam claim" }
        if (cats.size >= 2) { level = Level.HIGH; reasons += "Several scam signs together" }
        if (call != null && Category.AUTHORITY in cats && !call.callerIsContact && call.callerSeries == null) {
            level = Level.HIGH
            reasons += "Claims to be police or government from an unknown number"
        }
        val words = t.split(' ')
        if (Category.BANK_ACCOUNT in cats && words.any { it == "otp" || it == "ओटीपी" } &&
            words.any { it in ScamPhrases.DELIVERY_WORDS }) reasons += ScamPhrases.DELIVERY_TIP
        return Result(level, matches, reasons)
    }
}
