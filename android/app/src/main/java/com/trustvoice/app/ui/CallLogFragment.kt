package com.trustvoice.app.ui

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.CallLog
import android.telecom.TelecomManager
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.PopupMenu
import android.widget.TextView
import android.widget.Toast
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.trustvoice.app.R
import com.trustvoice.app.spam.CallerCheck
import com.trustvoice.app.spam.SpamDecider
import com.trustvoice.app.spam.SpamStore
import com.trustvoice.app.util.ContactLookup
import android.text.format.DateUtils

class CallLogFragment : Fragment() {
    data class Entry(val number: String, val cachedName: String?, val type: Int, val date: Long, val durationS: Long)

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
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.READ_CALL_LOG) != PackageManager.PERMISSION_GRANTED) {
            empty.setText(R.string.need_call_log_permission); empty.visibility = View.VISIBLE; list.adapter = null; return
        }
        val entries = mutableListOf<Entry>()
        ctx.contentResolver.query(
            CallLog.Calls.CONTENT_URI,
            arrayOf(CallLog.Calls.NUMBER, CallLog.Calls.CACHED_NAME, CallLog.Calls.TYPE, CallLog.Calls.DATE, CallLog.Calls.DURATION),
            null, null, CallLog.Calls.DEFAULT_SORT_ORDER + " LIMIT 300",
        )?.use { c ->
            while (c.moveToNext()) entries += Entry(c.getString(0) ?: "", c.getString(1), c.getInt(2), c.getLong(3), c.getLong(4))
        }
        empty.setText(R.string.no_calls)
        empty.visibility = if (entries.isEmpty()) View.VISIBLE else View.GONE
        list.adapter = Adapter(entries)
    }

    private fun call(number: String) {
        val ctx = requireContext()
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.CALL_PHONE) != PackageManager.PERMISSION_GRANTED) {
            Toast.makeText(ctx, R.string.need_call_permission, Toast.LENGTH_LONG).show(); return
        }
        ctx.getSystemService(TelecomManager::class.java).placeCall(Uri.fromParts("tel", number, null), Bundle())
    }

    private fun menu(anchor: View, e: Entry) {
        val store = SpamStore.get(requireContext())
        val blocked = store.isBlocked(e.number)
        PopupMenu(requireContext(), anchor).apply {
            menu.add(0, 1, 0, R.string.action_call)
            menu.add(0, 2, 1, if (blocked) R.string.action_unblock else R.string.action_block_report)
            if (e.number.isNotEmpty() && ContactLookup.name(requireContext(), e.number) == null) menu.add(0, 3, 2, R.string.add_contact)
            setOnMenuItemClickListener {
                when (it.itemId) {
                    1 -> call(e.number)
                    2 -> if (blocked) store.unblock(e.number) else if (store.block(e.number, "Reported from call log")) {
                        store.report(e.number, null)
                    } else {
                        Toast.makeText(requireContext(), R.string.cannot_block_series, Toast.LENGTH_LONG).show()
                    }
                    3 -> startActivity(ContactLookup.addContactIntent(e.number))
                }
                load(); true
            }
        }.show()
    }

    private inner class Adapter(val items: List<Entry>) : RecyclerView.Adapter<Adapter.VH>() {
        inner class VH(v: View) : RecyclerView.ViewHolder(v) {
            val title: TextView = v.findViewById(R.id.title)
            val subtitle: TextView = v.findViewById(R.id.subtitle)
            val badge: TextView = v.findViewById(R.id.badge)
        }
        override fun onCreateViewHolder(p: ViewGroup, t: Int) = VH(LayoutInflater.from(p.context).inflate(R.layout.item_row, p, false))
        override fun getItemCount() = items.size
        override fun onBindViewHolder(h: VH, i: Int) {
            val e = items[i]
            val caller = CallerCheck.check(h.itemView.context, e.number)
            h.title.text = caller.name ?: e.cachedName ?: e.number.ifEmpty { h.itemView.context.getString(R.string.unknown_caller) }
            val kind = h.itemView.context.getString(
                when (e.type) {
                    CallLog.Calls.INCOMING_TYPE -> R.string.call_incoming
                    CallLog.Calls.OUTGOING_TYPE -> R.string.call_outgoing
                    CallLog.Calls.MISSED_TYPE -> R.string.call_missed
                    CallLog.Calls.REJECTED_TYPE -> R.string.call_rejected
                    CallLog.Calls.BLOCKED_TYPE -> R.string.call_blocked
                    else -> R.string.call_other
                }
            )
            h.subtitle.text = "$kind · " + DateUtils.getRelativeTimeSpanString(e.date)
            val v = caller.verdict
            when {
                v.seriesLabel != null -> { h.badge.text = v.seriesLabel; h.badge.visibility = View.VISIBLE }
                v.action == SpamDecider.Action.BLOCK -> { h.badge.setText(R.string.badge_blocked); h.badge.visibility = View.VISIBLE }
                v.action == SpamDecider.Action.WARN -> { h.badge.setText(R.string.badge_spam); h.badge.visibility = View.VISIBLE }
                else -> h.badge.visibility = View.GONE
            }
            h.itemView.setOnClickListener { if (e.number.isNotEmpty()) call(e.number) }
            h.itemView.setOnLongClickListener { menu(it, e); true }
        }
    }
}
