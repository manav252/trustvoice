package com.trustvoice.app.sms

import android.os.Bundle
import android.view.LayoutInflater
import android.view.Menu
import android.view.MenuItem
import android.view.View
import android.view.ViewGroup
import android.widget.EditText
import android.widget.ImageButton
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.trustvoice.app.R
import com.trustvoice.app.scam.ScamPhraseMatcher
import com.trustvoice.app.scam.ScamPhrases
import com.trustvoice.app.util.ContactLookup
import com.trustvoice.app.util.Prefs
import java.text.DateFormat

class ThreadActivity : AppCompatActivity() {
    private var threadId = -1L
    private lateinit var address: String
    private lateinit var list: RecyclerView
    private var contactName: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_thread)
        address = intent.getStringExtra(EXTRA_ADDRESS)
            ?: intent.data?.schemeSpecificPart?.substringBefore('?')
            ?: ""
        threadId = intent.getLongExtra(EXTRA_THREAD, -1L).takeIf { it >= 0 }
            ?: if (address.isNotBlank()) SmsRepository.threadIdFor(this, address) else -1L
        supportActionBar?.setDisplayHomeAsUpEnabled(true)

        list = findViewById(R.id.messages)
        list.layoutManager = LinearLayoutManager(this).apply { stackFromEnd = true }
        val input = findViewById<EditText>(R.id.input)
        findViewById<ImageButton>(R.id.send).setOnClickListener {
            val body = input.text.toString().trim()
            if (body.isNotEmpty() && address.isNotBlank()) {
                SmsRepository.send(this, address, body)
                input.text.clear()
                load()
            }
        }
    }

    // Reloaded on resume so a contact added from here takes effect at once.
    override fun onResume() { super.onResume(); load() }
    override fun onSupportNavigateUp(): Boolean { finish(); return true }

    override fun onCreateOptionsMenu(menu: Menu): Boolean {
        if (contactName == null && address.isNotBlank()) menu.add(0, MENU_ADD, 0, R.string.add_contact)
        if (threadId >= 0) menu.add(0, MENU_DELETE, 1, R.string.delete_conversation)
        return true
    }

    override fun onOptionsItemSelected(item: MenuItem): Boolean = when (item.itemId) {
        MENU_ADD -> { startActivity(ContactLookup.addContactIntent(address)); true }
        MENU_DELETE -> {
            AlertDialog.Builder(this).setMessage(R.string.delete_conversation_confirm)
                .setPositiveButton(R.string.delete) { _, _ ->
                    SmsRepository.deleteThread(this, threadId)
                    finish()
                }
                .setNegativeButton(android.R.string.cancel, null).show()
            true
        }
        else -> super.onOptionsItemSelected(item)
    }

    private fun load() {
        contactName = ContactLookup.name(this, address)
        title = contactName ?: address
        invalidateOptionsMenu()
        val msgs = if (threadId >= 0) SmsRepository.thread(this, threadId) else emptyList()
        list.adapter = Adapter(msgs, Prefs.scamPhrasesOn(this), contactName, ::confirmDelete)
        list.scrollToPosition(maxOf(0, msgs.size - 1))
    }

    private fun confirmDelete(m: SmsRepository.Message) {
        AlertDialog.Builder(this).setMessage(R.string.delete_message_confirm)
            .setPositiveButton(R.string.delete) { _, _ ->
                if (!SmsRepository.deleteMessage(this, m.id)) Toast.makeText(this, R.string.delete_failed, Toast.LENGTH_LONG).show()
                load()
            }
            .setNegativeButton(android.R.string.cancel, null).show()
    }

    private class Adapter(
        val items: List<SmsRepository.Message>,
        val check: Boolean,
        val contactName: String?,
        val onDelete: (SmsRepository.Message) -> Unit,
    ) : RecyclerView.Adapter<Adapter.VH>() {
        class VH(v: View) : RecyclerView.ViewHolder(v) {
            val body: TextView = v.findViewById(R.id.body)
            val meta: TextView = v.findViewById(R.id.meta)
            val warning: TextView = v.findViewById(R.id.warning)
        }
        override fun onCreateViewHolder(p: ViewGroup, t: Int) =
            VH(LayoutInflater.from(p.context).inflate(if (t == 1) R.layout.item_message_in else R.layout.item_message_out, p, false))
        override fun getItemViewType(position: Int) = if (items[position].incoming) 1 else 0
        override fun getItemCount() = items.size
        override fun onBindViewHolder(h: VH, i: Int) {
            val m = items[i]
            val ctx = h.itemView.context
            h.body.text = m.body
            h.meta.text = DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT).format(m.date)
            h.itemView.setOnLongClickListener { onDelete(m); true }
            val scam = if (check && m.incoming) ScamPhraseMatcher.messageCheck(m.body, contactName) else null
            if (scam == null) { h.warning.visibility = View.GONE; return }
            h.warning.visibility = View.VISIBLE
            val cats = scam.categories.joinToString(", ") { it.label }
            val tip = if (ScamPhrases.DELIVERY_TIP in scam.reasons) " " + ScamPhrases.DELIVERY_TIP + "." else ""
            h.warning.text = if (scam.contact != null) {
                ctx.getString(R.string.contact_unusual, scam.contact, cats) + tip
            } else {
                val prefix = ctx.getString(if (scam.level == ScamPhraseMatcher.Level.HIGH) R.string.scam_high else R.string.scam_low)
                "$prefix $cats.$tip"
            }
        }
    }

    companion object {
        const val EXTRA_THREAD = "thread_id"
        const val EXTRA_ADDRESS = "address"
        private const val MENU_ADD = 1
        private const val MENU_DELETE = 2
    }
}
