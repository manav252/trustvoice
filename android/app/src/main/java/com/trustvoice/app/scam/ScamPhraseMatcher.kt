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
 *   ("aapka account band / freeze / suspend ho gaya hai") is weak, and strong with "you/your".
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

    private val spelledLetters = Regex("(?<![\\p{L}\\p{M}\\p{N}])[a-z](?: [a-z])+(?![\\p{L}\\p{M}\\p{N}])")

    /**
     * Lower-case, drop punctuation, fold chandrabindu to anusvara (हूँ/हूं) as the recogniser varies,
     * and join letters the English recogniser spells out ("o t p" -> "otp").
     */
    fun normalise(text: String): String {
        val t = text.lowercase(Locale.ROOT).replace('ँ', 'ं').replace(Regex("[^\\p{L}\\p{M}\\p{N}]+"), " ").trim()
        return spelledLetters.replace(t) { it.value.replace(" ", "") }
    }

    private val comboSets = ScamPhrases.COMBOS.map { Triple(it, it.a.toSet(), it.b.toSet()) }
    private val youWords = ScamPhrases.YOU_WORDS.toSet()

    private fun comboMatches(tokens: List<String>): List<Match> = comboSets.mapNotNull { (c, a, b) ->
        var best: Match? = null
        val ai = tokens.indices.filter { tokens[it] in a }
        val bi = tokens.indices.filter { tokens[it] in b }
        for (i in ai) for (j in bi) {
            if (kotlin.math.abs(i - j) > c.gap) continue
            val start = minOf(i, j)
            val strong = tokens.subList(maxOf(0, start - 3), maxOf(i, j)).any { it in youWords }
            if (best == null || (strong && !best.strong)) best = Match(c.category, "${tokens[i]} … ${tokens[j]}", strong)
        }
        best
    }

    fun match(text: String?, call: CallContext? = null): Result {
        if (text.isNullOrBlank()) return Result(Level.NONE, emptyList(), emptyList())
        val t = normalise(text)
        val matches = compiled.filter { it.regex.containsMatchIn(t) }.map { Match(it.category, it.phrase, it.strong) } +
            comboMatches(t.split(' '))
        val cats = matches.map { it.category }.toSet()
        val reasons = mutableListOf<String>()
        var level = if (cats.isEmpty()) Level.NONE else Level.LOW
        if (matches.any { it.strong }) { level = Level.HIGH; reasons += "Typical scam claim" }
        if (cats.size >= 2) { level = Level.HIGH; reasons += "Several scam signs together" }
        if (call != null && Category.AUTHORITY in cats && !call.callerIsContact && call.callerSeries == null) {
            level = Level.HIGH
            reasons += "Claims to be police or government from an unknown number"
        }
        return Result(level, matches, reasons)
    }
}
