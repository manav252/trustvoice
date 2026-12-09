package com.trustvoice.app.ui

import android.content.Intent
import android.os.Bundle
import androidx.preference.PreferenceFragmentCompat
import com.trustvoice.app.R

class SettingsFragment : PreferenceFragmentCompat() {
    override fun onCreatePreferences(savedInstanceState: Bundle?, rootKey: String?) {
        setPreferencesFromResource(R.xml.settings, rootKey)
        findPreference<androidx.preference.Preference>("blocked_list")?.setOnPreferenceClickListener {
            startActivity(Intent(requireContext(), BlockedActivity::class.java)); true
        }
    }
}
