package com.trustvoice.app.ui

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.text.format.DateUtils
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.trustvoice.app.R
import com.trustvoice.app.scam.ScamPhraseMatcher
import com.trustvoice.app.sms.SmsRepository
import com.trustvoice.app.sms.ThreadActivity
import com.trustvoice.app.util.ContactLookup
import com.trustvoice.app.util.Prefs

class MessagesFragment : Fragment() {
    private lateinit var list: RecyclerView
    private lateinit var empty: TextView

    override fun onCreateView(inflater: LayoutInflater, container: ViewGroup?, s: Bundle?): View =
        inflater.inflate(R.layout.fragment_list, container, false)

    override fun onViewCreated(view: View, s: Bundle?) {
        list = view.findViewById(R.id.list)
        empty = view.findViewById(R.id.empty)
        list.layoutManager = LinearLayoutManager(requireContext())
    }

    override fun onResume() { super.onResume(); load() }

    private fun load() {
        val ctx = requireContext()
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.READ_SMS) != PackageManager.PERMISSION_GRANTED) {
            empty.setText(R.string.need_sms_role); empty.visibility = View.VISIBLE; list.adapter = null; return
        }
        val items = SmsRepository.conversations(ctx)
        empty.setText(R.string.no_messages)
        empty.visibility = if (items.isEmpty()) View.VISIBLE else View.GONE
        list.adapter = Adapter(items, Prefs.scamPhrasesOn(ctx))
    }

    private class Adapter(val items: List<SmsRepository.Conversation>, val check: Boolean) : RecyclerView.Adapter<Adapter.VH>() {
        class VH(v: View) : RecyclerView.ViewHolder(v) {
            val title: TextView = v.findViewById(R.id.title)
            val subtitle: TextView = v.findViewById(R.id.subtitle)
            val badge: TextView = v.findViewById(R.id.badge)
        }
        override fun onCreateViewHolder(p: ViewGroup, t: Int) = VH(LayoutInflater.from(p.context).inflate(R.layout.item_row, p, false))
        override fun getItemCount() = items.size
        override fun onBindViewHolder(h: VH, i: Int) {
            val c = items[i]
            val ctx = h.itemView.context
            val name = ContactLookup.name(ctx, c.address)
            h.title.text = name ?: c.address
            h.subtitle.text = c.snippet.take(80) + " · " + DateUtils.getRelativeTimeSpanString(c.date)
            val scam = if (check) ScamPhraseMatcher.messageCheck(c.snippet, name) else null
            when {
                scam?.contact != null -> { h.badge.setText(R.string.badge_unusual); h.badge.visibility = View.VISIBLE }
                scam?.level == ScamPhraseMatcher.Level.HIGH -> { h.badge.setText(R.string.badge_scam); h.badge.visibility = View.VISIBLE }
                else -> h.badge.visibility = View.GONE
            }
            h.itemView.setOnClickListener {
                ctx.startActivity(
                    Intent(ctx, ThreadActivity::class.java)
                        .putExtra(ThreadActivity.EXTRA_THREAD, c.threadId)
                        .putExtra(ThreadActivity.EXTRA_ADDRESS, c.address)
                )
            }
        }
    }
}
