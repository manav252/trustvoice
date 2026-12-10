package com.trustvoice.app.ui

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.telecom.TelecomManager
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.GridLayout
import android.widget.TextView
import android.widget.Toast
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import com.trustvoice.app.R
import com.trustvoice.app.spam.CallerCheck
import com.trustvoice.app.util.ContactLookup

class DialpadFragment : Fragment() {
    private lateinit var number: EditText
    private lateinit var info: TextView
    private lateinit var addContact: Button

    override fun onCreateView(inflater: LayoutInflater, container: ViewGroup?, s: Bundle?): View =
        inflater.inflate(R.layout.fragment_dialpad, container, false)

    // A contact added from here shows by name when the user comes back.
    override fun onResume() { super.onResume(); if (::number.isInitialized) updateInfo() }

    override fun onViewCreated(view: View, s: Bundle?) {
        number = view.findViewById(R.id.number)
        info = view.findViewById(R.id.numberInfo)
        number.showSoftInputOnFocus = false
        arguments?.getString(ARG)?.let { number.setText(it) }
        val grid = view.findViewById<GridLayout>(R.id.keys)
        for (key in KEYS) {
            val b = layoutInflater.inflate(R.layout.item_key, grid, false) as Button
            b.text = key
            b.setOnClickListener { number.append(key); updateInfo() }
            grid.addView(b)
        }
        view.findViewById<View>(R.id.backspace).apply {
            setOnClickListener { number.text?.let { if (it.isNotEmpty()) it.delete(it.length - 1, it.length) }; updateInfo() }
            setOnLongClickListener { number.text?.clear(); updateInfo(); true }
        }
        view.findViewById<View>(R.id.call).setOnClickListener { placeCall() }
        addContact = view.findViewById(R.id.addContact)
        addContact.setOnClickListener { startActivity(ContactLookup.addContactIntent(number.text.toString().trim())) }
        updateInfo()
    }

    private fun updateInfo() {
        val n = number.text.toString()
        val caller = if (n.length >= 10) CallerCheck.check(requireContext(), n) else null
        info.text = caller?.let { CallerCheck.label(it) } ?: ""
        addContact.visibility = if (caller != null && caller.name == null) View.VISIBLE else View.GONE
    }

    private fun placeCall() {
        val n = number.text.toString().trim()
        if (n.isEmpty()) return
        val ctx = requireContext()
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.CALL_PHONE) != PackageManager.PERMISSION_GRANTED) {
            Toast.makeText(ctx, R.string.need_call_permission, Toast.LENGTH_LONG).show()
            return
        }
        ctx.getSystemService(TelecomManager::class.java).placeCall(Uri.fromParts("tel", n, null), Bundle())
    }

    companion object {
        private const val ARG = "number"
        private val KEYS = listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "*", "0", "#")
        fun newInstance(n: String?) = DialpadFragment().apply { arguments = Bundle().apply { putString(ARG, n) } }
    }
}
