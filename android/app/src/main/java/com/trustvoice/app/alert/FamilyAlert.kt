package com.trustvoice.app.alert

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.provider.ContactsContract.CommonDataKinds.Phone
import android.util.Log
import androidx.core.content.ContextCompat
import com.trustvoice.app.sms.SmsRepository
import com.trustvoice.app.spam.NumberRules
import com.trustvoice.app.util.Prefs
import java.util.Date

/**
 * Family alerts: when a call looks like a scam, each favourite gets one SMS with the caller's
 * number. Favourites are the contacts starred in the phone's Contacts app.
 */
object FamilyAlert {
    data class Favourite(val name: String, val number: String)

    fun favourites(context: Context): List<Favourite> {
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.READ_CONTACTS) != PackageManager.PERMISSION_GRANTED) return emptyList()
        val seen = mutableSetOf<String>()
        val out = mutableListOf<Favourite>()
        context.contentResolver.query(
            Phone.CONTENT_URI, arrayOf(Phone.DISPLAY_NAME, Phone.NUMBER), "${Phone.STARRED} = 1", null, Phone.DISPLAY_NAME,
        )?.use { c ->
            while (c.moveToNext()) {
                val number = c.getString(1) ?: continue
                if (seen.add(NumberRules.normalise(number))) out += Favourite(c.getString(0) ?: number, number)
            }
        }
        return out
    }

    /** Sends the alert to every favourite. Returns how many were sent. Call from a worker thread. */
    fun send(context: Context, caller: String?, detected: String): Int {
        if (!Prefs.familyAlertsOn(context)) return 0
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.SEND_SMS) != PackageManager.PERMISSION_GRANTED) return 0
        val text = AlertText.build(Prefs.myName(context), Prefs.myNumber(context), caller, detected, Date())
        var sent = 0
        val callerKey = NumberRules.normalise(caller)
        for (f in favourites(context)) {
            if (NumberRules.normalise(f.number) == callerKey) continue // never alert the caller
            try {
                SmsRepository.send(context, f.number, text)
                sent++
            } catch (e: Exception) {
                Log.w("FamilyAlert", "SMS to a favourite failed", e)
            }
        }
        return sent
    }
}
