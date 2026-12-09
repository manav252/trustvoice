package com.trustvoice.app.spam

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

/** The user's own block list and spam reports, kept on the device only. */
class SpamStore(context: Context) : SQLiteOpenHelper(context.applicationContext, "spam.db", null, 1) {

    data class Blocked(val number: String, val reason: String?, val addedAt: Long)

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE blocked (number TEXT PRIMARY KEY, reason TEXT, added_at INTEGER NOT NULL)")
        db.execSQL("CREATE TABLE reports (number TEXT NOT NULL, category TEXT, at INTEGER NOT NULL)")
        db.execSQL("CREATE INDEX reports_number ON reports(number)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) = Unit

    private fun key(number: String?) = NumberRules.normalise(number)

    fun isBlocked(number: String?): Boolean {
        val k = key(number)
        if (k.isEmpty()) return false
        readableDatabase.rawQuery("SELECT 1 FROM blocked WHERE number = ?", arrayOf(k)).use { return it.moveToFirst() }
    }

    /** Returns false for numbers the app must not block (TRAI 1600 / 140 series) or empty numbers. */
    fun block(number: String?, reason: String? = null): Boolean {
        val k = key(number)
        if (k.isEmpty() || NumberRules.isProtected(k)) return false
        writableDatabase.insertWithOnConflict(
            "blocked", null,
            ContentValues().apply { put("number", k); put("reason", reason); put("added_at", System.currentTimeMillis()) },
            SQLiteDatabase.CONFLICT_REPLACE,
        )
        return true
    }

    fun unblock(number: String?) {
        writableDatabase.delete("blocked", "number = ?", arrayOf(key(number)))
    }

    fun report(number: String?, category: String?): Boolean {
        val k = key(number)
        if (k.isEmpty() || NumberRules.isProtected(k)) return false
        writableDatabase.insert("reports", null, ContentValues().apply {
            put("number", k); put("category", category); put("at", System.currentTimeMillis())
        })
        return true
    }

    fun reportCount(number: String?): Int {
        val k = key(number)
        if (k.isEmpty()) return 0
        readableDatabase.rawQuery("SELECT COUNT(*) FROM reports WHERE number = ?", arrayOf(k)).use {
            return if (it.moveToFirst()) it.getInt(0) else 0
        }
    }

    fun allBlocked(): List<Blocked> =
        readableDatabase.rawQuery("SELECT number, reason, added_at FROM blocked ORDER BY added_at DESC", null).use { c ->
            buildList { while (c.moveToNext()) add(Blocked(c.getString(0), c.getString(1), c.getLong(2))) }
        }

    companion object {
        @Volatile private var instance: SpamStore? = null
        fun get(context: Context): SpamStore = instance ?: synchronized(this) {
            instance ?: SpamStore(context).also { instance = it }
        }
    }
}
