package com.trustvoice.app

import android.Manifest
import android.app.role.RoleManager
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import com.google.android.material.bottomnavigation.BottomNavigationView
import com.trustvoice.app.ui.CallLogFragment
import com.trustvoice.app.ui.DialpadFragment
import com.trustvoice.app.ui.MessagesFragment
import com.trustvoice.app.ui.SettingsFragment

class MainActivity : AppCompatActivity() {

    private val roleLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { refreshSetup() }
    private val permLauncher = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { refreshSetup() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        val nav = findViewById<BottomNavigationView>(R.id.nav)
        nav.setOnItemSelectedListener { show(it.itemId); true }
        if (savedInstanceState == null) {
            val dialNumber = dialNumberFrom(intent)
            if (dialNumber != null) {
                nav.selectedItemId = R.id.tab_dialpad
                show(R.id.tab_dialpad, dialNumber)
            } else {
                nav.selectedItemId = R.id.tab_calls
            }
        }
        findViewById<Button>(R.id.setupButton).setOnClickListener { nextSetupStep() }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        dialNumberFrom(intent)?.let {
            findViewById<BottomNavigationView>(R.id.nav).selectedItemId = R.id.tab_dialpad
            show(R.id.tab_dialpad, it)
        }
    }

    override fun onResume() { super.onResume(); refreshSetup() }

    private fun dialNumberFrom(intent: Intent?): String? =
        if (intent?.action == Intent.ACTION_DIAL || intent?.action == Intent.ACTION_VIEW) intent.data?.schemeSpecificPart ?: "" else null

    private fun show(id: Int, dial: String? = null) {
        val f: Fragment = when (id) {
            R.id.tab_dialpad -> DialpadFragment.newInstance(dial)
            R.id.tab_messages -> MessagesFragment()
            R.id.tab_settings -> SettingsFragment()
            else -> CallLogFragment()
        }
        supportFragmentManager.beginTransaction().replace(R.id.content, f).commit()
    }

    // --- First-run setup: default phone app, default SMS app, runtime permissions ---

    private val roles get() = getSystemService(RoleManager::class.java)

    private fun missingPermissions(): List<String> = buildList {
        add(Manifest.permission.READ_CONTACTS)
        add(Manifest.permission.READ_CALL_LOG)
        add(Manifest.permission.CALL_PHONE)
        add(Manifest.permission.READ_PHONE_STATE)
        add(Manifest.permission.POST_NOTIFICATIONS)
        add(Manifest.permission.RECORD_AUDIO)
    }.filter { ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED }

    private fun refreshSetup() {
        val banner = findViewById<View>(R.id.setupBanner)
        val text = findViewById<TextView>(R.id.setupText)
        val msg = when {
            !roles.isRoleHeld(RoleManager.ROLE_DIALER) -> R.string.setup_dialer
            !roles.isRoleHeld(RoleManager.ROLE_SMS) -> R.string.setup_sms
            missingPermissions().isNotEmpty() -> R.string.setup_permissions
            else -> null
        }
        banner.visibility = if (msg == null) View.GONE else View.VISIBLE
        if (msg != null) text.setText(msg)
    }

    private fun nextSetupStep() {
        when {
            !roles.isRoleHeld(RoleManager.ROLE_DIALER) -> roleLauncher.launch(roles.createRequestRoleIntent(RoleManager.ROLE_DIALER))
            !roles.isRoleHeld(RoleManager.ROLE_SMS) -> roleLauncher.launch(roles.createRequestRoleIntent(RoleManager.ROLE_SMS))
            else -> permLauncher.launch(missingPermissions().toTypedArray())
        }
    }
}
