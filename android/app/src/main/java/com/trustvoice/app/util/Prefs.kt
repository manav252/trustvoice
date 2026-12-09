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

    fun spamSettings(context: Context): SpamDecider.Settings {
        val p = PreferenceManager.getDefaultSharedPreferences(context)
        return SpamDecider.Settings(
            autoBlock = p.getBoolean(AUTO_BLOCK, false),
            blockHidden = p.getBoolean(BLOCK_HIDDEN, false),
            blockThreshold = p.getInt(BLOCK_THRESHOLD, 90) / 100f,
        )
    }

    fun scamPhrasesOn(context: Context): Boolean =
        PreferenceManager.getDefaultSharedPreferences(context).getBoolean(SCAM_PHRASES, false)
}
