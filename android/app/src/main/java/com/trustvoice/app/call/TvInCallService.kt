package com.trustvoice.app.call

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Intent
import android.telecom.Call
import android.telecom.InCallService
import com.trustvoice.app.R
import com.trustvoice.app.spam.CallerCheck

/** Telecom binds this while the app is the default phone app. */
class TvInCallService : InCallService() {

    override fun onCreate() {
        super.onCreate()
        CallManager.service = this
    }

    override fun onDestroy() {
        if (CallManager.service == this) CallManager.service = null
        super.onDestroy()
    }

    override fun onCallAdded(call: Call) {
        CallManager.add(call)
        val intent = Intent(this, InCallActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        if (CallManager.state(call) == Call.STATE_RINGING) {
            showIncomingNotification(call, intent)
        } else {
            startActivity(intent)
        }
    }

    override fun onCallRemoved(call: Call) {
        CallManager.remove(call)
        getSystemService(NotificationManager::class.java).cancel(NOTIFICATION_ID)
    }

    private fun showIncomingNotification(call: Call, intent: Intent) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL, getString(R.string.channel_incoming), NotificationManager.IMPORTANCE_HIGH)
        )
        val pi = PendingIntent.getActivity(this, 0, intent, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val caller = CallerCheck.check(this, CallManager.number(call))
        val n = Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_call)
            .setContentTitle(caller.name ?: caller.number ?: getString(R.string.unknown_caller))
            .setContentText(CallerCheck.label(caller))
            .setCategory(Notification.CATEGORY_CALL)
            .setOngoing(true)
            .setContentIntent(pi)
            .setFullScreenIntent(pi, true)
            .build()
        nm.notify(NOTIFICATION_ID, n)
    }

    companion object {
        const val CHANNEL = "incoming_calls"
        const val NOTIFICATION_ID = 1
    }
}
