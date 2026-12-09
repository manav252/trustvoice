package com.trustvoice.app.ui

import android.os.Bundle
import android.text.format.DateUtils
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.trustvoice.app.R
import com.trustvoice.app.spam.SpamStore

class BlockedActivity : AppCompatActivity() {
    private lateinit var list: RecyclerView
    private lateinit var empty: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.fragment_list)
        setTitle(R.string.blocked_numbers)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        list = findViewById(R.id.list)
        empty = findViewById(R.id.empty)
        list.layoutManager = LinearLayoutManager(this)
        load()
    }

    override fun onSupportNavigateUp(): Boolean { finish(); return true }

    private fun load() {
        val store = SpamStore.get(this)
        val items = store.allBlocked()
        empty.setText(R.string.no_blocked)
        empty.visibility = if (items.isEmpty()) View.VISIBLE else View.GONE
        list.adapter = object : RecyclerView.Adapter<RecyclerView.ViewHolder>() {
            override fun onCreateViewHolder(p: ViewGroup, t: Int) =
                object : RecyclerView.ViewHolder(LayoutInflater.from(p.context).inflate(R.layout.item_row, p, false)) {}
            override fun getItemCount() = items.size
            override fun onBindViewHolder(h: RecyclerView.ViewHolder, i: Int) {
                val b = items[i]
                h.itemView.findViewById<TextView>(R.id.title).text = b.number
                h.itemView.findViewById<TextView>(R.id.subtitle).text =
                    (b.reason ?: "") + " · " + DateUtils.getRelativeTimeSpanString(b.addedAt)
                h.itemView.findViewById<TextView>(R.id.badge).visibility = View.GONE
                h.itemView.setOnClickListener {
                    AlertDialog.Builder(this@BlockedActivity)
                        .setMessage(getString(R.string.unblock_confirm, b.number))
                        .setPositiveButton(R.string.action_unblock) { _, _ -> store.unblock(b.number); load() }
                        .setNegativeButton(android.R.string.cancel, null)
                        .show()
                }
            }
        }
    }
}
