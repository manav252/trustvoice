package com.trustvoice.app.sms

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.provider.Telephony
import com.trustvoice.app.R
import com.trustvoice.app.scam.ScamPhraseMatcher
import com.trustvoice.app.spam.SpamStore
import com.trustvoice.app.util.ContactLookup
import com.trustvoice.app.util.Prefs

/** Receives SMS while the app is the default SMS app. Scam phrase checks run on the device only. */
class SmsReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != Telephony.Sms.Intents.SMS_DELIVER_ACTION) return
        val parts = Telephony.Sms.Intents.getMessagesFromIntent(intent) ?: return
        if (parts.isEmpty()) return
        val address = parts[0].displayOriginatingAddress ?: ""
        val body = parts.joinToString("") { it.displayMessageBody ?: "" }
        val date = parts[0].timestampMillis
        SmsRepository.storeIncoming(context, address, body, date)

        if (SpamStore.get(context).isBlocked(address)) return  // stored, but no notification

        val known = ContactLookup.name(context, address)
        val scam = if (Prefs.scamPhrasesOn(context)) ScamPhraseMatcher.messageCheck(body, known) else null
        notify(context, known ?: address, body, scam, SmsRepository.threadIdFor(context, address), address)
    }

    private fun notify(context: Context, title: String, body: String, scam: ScamPhraseMatcher.MessageCheck?, threadId: Long, address: String) {
        val nm = context.getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CHANNEL, context.getString(R.string.channel_sms), NotificationManager.IMPORTANCE_HIGH))
        val open = Intent(context, ThreadActivity::class.java)
            .putExtra(ThreadActivity.EXTRA_THREAD, threadId)
            .putExtra(ThreadActivity.EXTRA_ADDRESS, address)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        val pi = PendingIntent.getActivity(context, threadId.toInt(), open, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val text = if (scam != null && scam.level == ScamPhraseMatcher.Level.HIGH) {
            val cats = scam.categories.joinToString(", ") { it.label }
            if (scam.contact != null) context.getString(R.string.contact_unusual_short, scam.contact, cats)
            else context.getString(R.string.scam_sms_warning, cats)
        } else body
        val n = Notification.Builder(context, CHANNEL)
            .setSmallIcon(R.drawable.ic_message)
            .setContentTitle(title)
            .setContentText(text)
            .setStyle(Notification.BigTextStyle().bigText(text))
            .setAutoCancel(true)
            .setContentIntent(pi)
            .build()
        nm.notify(threadId.toInt() + 1000, n)
    }

    companion object { const val CHANNEL = "messages" }
}
