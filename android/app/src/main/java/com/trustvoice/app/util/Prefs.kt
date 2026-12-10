package com.trustvoice.app.util

import android.content.Context
import androidx.preference.PreferenceManager
import com.trustvoice.app.spam.SpamDecider

object Prefs {
    const val AUTO_BLOCK = "auto_block"
    const val BLOCK_HIDDEN = "block_hidden"
    const val BLOCK_THRESHOLD = "block_threshold"
    const val SCAM_PHRASES = "scam_phrases"
    const val VOICE_CHECK = "voice_check"
    const val AUTO_END_SCAM = "auto_end_scam"
    const val SCAM_CALL_CHECK = "scam_call_check"
    const val FAMILY_ALERTS = "family_alerts"
    const val MY_NAME = "my_name"
    const val MY_NUMBER = "my_number"
    const val FAMILY_WHEN = "family_when"
    private const val FAMILY_LOG = "family_log"

    fun spamSettings(context: Context): SpamDecider.Settings {
        val p = PreferenceManager.getDefaultSharedPreferences(context)
        return SpamDecider.Settings(
            autoBlock = p.getBoolean(AUTO_BLOCK, false),
            blockHidden = p.getBoolean(BLOCK_HIDDEN, false),
            blockThreshold = p.getInt(BLOCK_THRESHOLD, 90) / 100f,
        )
    }

    fun scamPhrasesOn(context: Context): Boolean =
        PreferenceManager.getDefaultSharedPreferences(context).getBoolean(SCAM_PHRASES, true)

    private fun p(context: Context) = PreferenceManager.getDefaultSharedPreferences(context)

    fun scamCallCheckOn(context: Context): Boolean = p(context).getBoolean(SCAM_CALL_CHECK, true)
    fun familyAlertsOn(context: Context): Boolean = p(context).getBoolean(FAMILY_ALERTS, true)
    fun autoEndScamOn(context: Context): Boolean = p(context).getBoolean(AUTO_END_SCAM, false)
    fun myName(context: Context): String? = p(context).getString(MY_NAME, null)
    fun myNumber(context: Context): String? = p(context).getString(MY_NUMBER, null)

    const val SHOW_HEARD = "show_heard"

    /**
     * How long after the warning favourites are alerted if the call is still going: "stay" (default)
     * 20 s, "10" 10 s, "now" at once. Same choices as the web phone.
     */
    fun familyDelayMs(context: Context): Long = when (p(context).getString(FAMILY_WHEN, "stay")) {
        "now" -> 0L
        "10" -> 10_000L
        else -> com.trustvoice.app.alert.FamilyPolicy.DELAY_MS
    }

    /** Testing aid: show the recognised words on the call screen. Off by default; never stored. */
    fun showHeard(context: Context): Boolean = p(context).getBoolean(SHOW_HEARD, false)
    fun familyLog(context: Context): String? = p(context).getString(FAMILY_LOG, null)
    fun setFamilyLog(context: Context, value: String) = p(context).edit().putString(FAMILY_LOG, value).apply()
}
