package com.trustvoice.app.sms

import android.app.Service
import android.content.Intent
import android.os.IBinder
import android.telephony.TelephonyManager

/** "Respond via message" from the incoming-call screen; required for the default SMS role. */
class HeadlessSmsSendService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == TelephonyManager.ACTION_RESPOND_VIA_MESSAGE) {
            val address = intent.data?.schemeSpecificPart
            val body = intent.getStringExtra(Intent.EXTRA_TEXT)
            if (!address.isNullOrBlank() && !body.isNullOrBlank()) SmsRepository.send(this, address, body)
        }
        stopSelf(startId)
        return START_NOT_STICKY
    }
}
