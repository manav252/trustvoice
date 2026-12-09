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
        findPreference<Preference>("check_recording")?.setOnPreferenceClickListener {
            pickAudio.launch(arrayOf("audio/*")); true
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
    }

    /** Checks a file for scam phrases as an unknown caller's speech. Nothing is kept. */
    private fun checkRecording(uri: Uri) {
        val ctx = requireContext().applicationContext
        if (!SpeechModel.isBundled(ctx)) { show(getString(R.string.scam_no_model)); return }
        val progress = AlertDialog.Builder(requireContext()).setMessage("Checking the recording on this phone…").setCancelable(false).show()
        val main = Handler(Looper.getMainLooper())
        Thread {
            val message = try {
                val listener = ScamListener(CallContext(callerIsContact = false, callerSeries = null)) {}
                SpeechModel.recognizer(ctx).use { rec ->
                    FileFeed(ctx, uri, play = false).run { buf, n ->
                        if (rec.acceptWaveForm(buf, n)) listener.onText(SpeechModel.text(rec.result, true), true)
                        else listener.onText(SpeechModel.text(rec.partialResult, false), false)
                    }
                    listener.onText(SpeechModel.text(rec.finalResult, true), true)
                }
                val best = listener.best
                when (best?.level) {
                    null, Level.NONE -> "No scam phrases found. This check knows a fixed list of Hindi and Hinglish scam claims; a clean result does not prove a call is safe."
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
