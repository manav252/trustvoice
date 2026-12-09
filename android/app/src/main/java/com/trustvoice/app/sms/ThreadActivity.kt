package com.trustvoice.app.sms

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.EditText
import android.widget.ImageButton
import android.widget.TextView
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

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_thread)
        address = intent.getStringExtra(EXTRA_ADDRESS)
            ?: intent.data?.schemeSpecificPart?.substringBefore('?')
            ?: ""
        threadId = intent.getLongExtra(EXTRA_THREAD, -1L).takeIf { it >= 0 }
            ?: if (address.isNotBlank()) SmsRepository.threadIdFor(this, address) else -1L
        title = ContactLookup.name(this, address) ?: address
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

    override fun onResume() { super.onResume(); load() }
    override fun onSupportNavigateUp(): Boolean { finish(); return true }

    private fun load() {
        val msgs = if (threadId >= 0) SmsRepository.thread(this, threadId) else emptyList()
        val check = Prefs.scamPhrasesOn(this) && ContactLookup.name(this, address) == null
        list.adapter = Adapter(msgs, check)
        list.scrollToPosition(maxOf(0, msgs.size - 1))
    }

    private class Adapter(val items: List<SmsRepository.Message>, val check: Boolean) : RecyclerView.Adapter<Adapter.VH>() {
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
            h.body.text = m.body
            h.meta.text = DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT).format(m.date)
            val scam = if (check && m.incoming) ScamPhraseMatcher.match(m.body) else null
            if (scam != null && scam.level != ScamPhraseMatcher.Level.NONE) {
                h.warning.visibility = View.VISIBLE
                val prefix = h.itemView.context.getString(
                    if (scam.level == ScamPhraseMatcher.Level.HIGH) R.string.scam_high else R.string.scam_low
                )
                val tip = if (ScamPhrases.DELIVERY_TIP in scam.reasons) ". " + ScamPhrases.DELIVERY_TIP + "." else ""
                h.warning.text = prefix + " " + scam.categories.joinToString(", ") { it.label } + tip
            } else {
                h.warning.visibility = View.GONE
            }
        }
    }

    companion object {
        const val EXTRA_THREAD = "thread_id"
        const val EXTRA_ADDRESS = "address"
    }
}
