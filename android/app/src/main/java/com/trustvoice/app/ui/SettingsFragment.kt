package com.trustvoice.app.ui

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.ContactsContract
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.preference.Preference
import androidx.preference.PreferenceFragmentCompat
import com.trustvoice.app.R
import com.trustvoice.app.alert.FamilyAlert
import com.trustvoice.app.alert.FamilyPolicy
import com.trustvoice.app.util.Prefs
import com.trustvoice.app.scam.ScamPhraseMatcher.CallContext
import com.trustvoice.app.scam.ScamPhraseMatcher.Level
import com.trustvoice.app.speech.FileFeed
import com.trustvoice.app.speech.ScamListener
import com.trustvoice.app.speech.SpeechModel

class SettingsFragment : PreferenceFragmentCompat() {

    private val pickAudio = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) checkRecording(uri)
    }

    override fun onCreatePreferences(savedInstanceState: Bundle?, rootKey: String?) {
        setPreferencesFromResource(R.xml.settings, rootKey)
        findPreference<Preference>("blocked_list")?.setOnPreferenceClickListener {
            startActivity(Intent(requireContext(), BlockedActivity::class.java)); true
        }
        findPreference<Preference>("noise_reduction")?.setOnPreferenceClickListener {
            startActivity(Intent(requireContext(), NoiseActivity::class.java)); true
        }
        findPreference<Preference>("check_recording")?.setOnPreferenceClickListener {
            pickAudio.launch(arrayOf("audio/*")); true
        }
        findPreference<Preference>("family_status")?.setOnPreferenceClickListener {
            AlertDialog.Builder(requireContext()).setMessage(R.string.family_reset_confirm)
                .setPositiveButton("Clear") { _, _ -> Prefs.setFamilyLog(requireContext(), ""); showFamilyStatus() }
                .setNegativeButton(android.R.string.cancel, null).show()
            true
        }
        findPreference<Preference>("favourites")?.setOnPreferenceClickListener {
            startActivity(Intent(Intent.ACTION_VIEW, ContactsContract.Contacts.CONTENT_URI)); true
        }
    }

    override fun onResume() {
        super.onResume()
        val favs = FamilyAlert.favourites(requireContext())
        findPreference<Preference>("favourites")?.summary =
            if (favs.isEmpty()) "None yet. Star contacts in your Contacts app; they get the scam alert SMS."
            else favs.joinToString(", ") { "${it.name} (${it.number})" }
        showFamilyStatus()
    }

    /** Same rule as the web phone: at most [FamilyPolicy.DAILY_MAX] alerts in 24 hours. Tap to clear. */
    private fun showFamilyStatus() {
        val now = System.currentTimeMillis()
        val recent = FamilyPolicy.decode(Prefs.familyLog(requireContext())).filter { now - it.at < FamilyPolicy.PER_CALLER_MS }
        findPreference<Preference>("family_status")?.summary =
            if (recent.isEmpty()) getString(R.string.family_status_none, FamilyPolicy.DAILY_MAX)
            else getString(R.string.family_status, recent.size, FamilyPolicy.DAILY_MAX) + " Tap to clear."
    }

    /** Checks a file for scam phrases as an unknown caller's speech. Nothing is kept. */
    private fun checkRecording(uri: Uri) {
        val ctx = requireContext().applicationContext
        val langs = SpeechModel.bundled(ctx)
        if (langs.isEmpty()) { show(getString(R.string.scam_no_model)); return }
        val progress = AlertDialog.Builder(requireContext()).setMessage("Checking the recording on this phone…").setCancelable(false).show()
        val main = Handler(Looper.getMainLooper())
        Thread {
            val message = try {
                val listener = ScamListener(CallContext(callerIsContact = false, callerSeries = null)) {}
                val recs = langs.associateWith { SpeechModel.recognizer(ctx, it) }
                try {
                    FileFeed(ctx, uri, play = false).run { buf, n -> SpeechModel.feed(recs, buf, n, listener) }
                    SpeechModel.finish(recs, listener)
                } finally {
                    recs.values.forEach { it.close() }
                }
                val best = listener.best
                when (best?.level) {
                    null, Level.NONE -> "No scam phrases found. This check knows a fixed list of Hindi, Hinglish and English scam claims; a clean result does not prove a call is safe."
                    Level.LOW -> "Be careful: " + best.categories.joinToString(", ") { it.label } + "."
                    Level.HIGH -> "Possible scam: " + (best.categories.map { it.label } + best.reasons).joinToString(". ") + "."
                }
            } catch (e: Exception) {
                "Could not check this file: ${e.message}"
            }
            main.post { progress.dismiss(); if (isAdded) show(message) }
        }.start()
    }

    private fun show(message: String) {
        AlertDialog.Builder(requireContext()).setTitle(R.string.scam_check_title).setMessage(message)
            .setPositiveButton(android.R.string.ok, null).show()
    }
}
