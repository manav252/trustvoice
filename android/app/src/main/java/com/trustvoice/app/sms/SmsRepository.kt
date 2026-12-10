package com.trustvoice.app.sms

import android.content.ContentValues
import android.content.Context
import android.provider.Telephony
import android.telephony.SmsManager

object SmsRepository {
    data class Conversation(val threadId: Long, val address: String, val snippet: String, val date: Long)
    data class Message(val id: Long, val body: String, val date: Long, val incoming: Boolean)

    /** Latest message per thread, newest first. */
    fun conversations(context: Context): List<Conversation> {
        val seen = mutableSetOf<Long>()
        val out = mutableListOf<Conversation>()
        context.contentResolver.query(
            Telephony.Sms.CONTENT_URI,
            arrayOf(Telephony.Sms.THREAD_ID, Telephony.Sms.ADDRESS, Telephony.Sms.BODY, Telephony.Sms.DATE),
            null, null, Telephony.Sms.DEFAULT_SORT_ORDER,
        )?.use { c ->
            while (c.moveToNext()) {
                val tid = c.getLong(0)
                if (seen.add(tid)) out += Conversation(tid, c.getString(1) ?: "", c.getString(2) ?: "", c.getLong(3))
            }
        }
        return out
    }

    fun thread(context: Context, threadId: Long): List<Message> =
        context.contentResolver.query(
            Telephony.Sms.CONTENT_URI,
            arrayOf(Telephony.Sms._ID, Telephony.Sms.BODY, Telephony.Sms.DATE, Telephony.Sms.TYPE),
            "${Telephony.Sms.THREAD_ID} = ?", arrayOf(threadId.toString()), "${Telephony.Sms.DATE} ASC",
        )?.use { c ->
            buildList {
                while (c.moveToNext()) add(Message(c.getLong(0), c.getString(1) ?: "", c.getLong(2), c.getInt(3) == Telephony.Sms.MESSAGE_TYPE_INBOX))
            }
        } ?: emptyList()

    /** As the default SMS app we must write incoming messages to the provider ourselves. */
    fun storeIncoming(context: Context, address: String, body: String, date: Long) {
        context.contentResolver.insert(Telephony.Sms.Inbox.CONTENT_URI, ContentValues().apply {
            put(Telephony.Sms.ADDRESS, address)
            put(Telephony.Sms.BODY, body)
            put(Telephony.Sms.DATE, date)
            put(Telephony.Sms.READ, 0)
            put(Telephony.Sms.SEEN, 0)
        })
    }

    fun send(context: Context, address: String, body: String) {
        val sms = context.getSystemService(SmsManager::class.java)
        val parts = sms.divideMessage(body)
        sms.sendMultipartTextMessage(address, null, parts, null, null)
        context.contentResolver.insert(Telephony.Sms.Sent.CONTENT_URI, ContentValues().apply {
            put(Telephony.Sms.ADDRESS, address)
            put(Telephony.Sms.BODY, body)
            put(Telephony.Sms.DATE, System.currentTimeMillis())
            put(Telephony.Sms.READ, 1)
        })
    }

    /** Deletes one message from the phone. Only the default SMS app may do this. */
    fun deleteMessage(context: Context, id: Long): Boolean =
        context.contentResolver.delete(android.content.ContentUris.withAppendedId(Telephony.Sms.CONTENT_URI, id), null, null) > 0

    /** Deletes every message in a conversation. */
    fun deleteThread(context: Context, threadId: Long): Int =
        context.contentResolver.delete(Telephony.Sms.CONTENT_URI, "${Telephony.Sms.THREAD_ID} = ?", arrayOf(threadId.toString()))

    fun threadIdFor(context: Context, address: String): Long =
        Telephony.Threads.getOrCreateThreadId(context, address)
}
