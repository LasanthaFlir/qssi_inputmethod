package com.example.qnnmoonshine

import android.Manifest
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity

/**
 * Minimal recognizer settings screen used by system Voice Input settings.
 * Lets users quickly initialize/enable the voice-to-text service.
 */
class SettingsActivity : AppCompatActivity() {
    private lateinit var tvStatus: TextView
    private val requestMicPerm = registerForActivityResult(
        androidx.activity.result.contract.ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            initModels()
        } else {
            toast(getString(R.string.settings_mic_permission_required))
            updateIdleStatus()
        }
    }

    private val serviceReceiver = object : BroadcastReceiver() {
        override fun onReceive(c: Context?, i: Intent?) {
            when (i?.action) {
                TranscriptionService.ACTION_READY -> {
                    tvStatus.text = getString(R.string.settings_status_ready)
                }
                TranscriptionService.ACTION_STATUS -> {
                    tvStatus.text = i.getStringExtra(TranscriptionService.EXTRA_TEXT)
                        ?: getString(R.string.settings_status_idle)
                }
                TranscriptionService.ACTION_ERROR -> {
                    val err = i.getStringExtra(TranscriptionService.EXTRA_TEXT)
                        ?: getString(R.string.settings_status_error)
                    tvStatus.text = err
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        title = getString(R.string.settings_title)
        setContentView(R.layout.activity_settings)

        tvStatus = findViewById(R.id.tvSettingsStatus)
        updateIdleStatus()

        findViewById<android.widget.Button>(R.id.btnEnableVoiceService).setOnClickListener {
            if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                initModels()
            } else {
                requestMicPerm.launch(Manifest.permission.RECORD_AUDIO)
            }
        }
    }

    override fun onStart() {
        super.onStart()
        val f = IntentFilter().apply {
            addAction(TranscriptionService.ACTION_READY)
            addAction(TranscriptionService.ACTION_STATUS)
            addAction(TranscriptionService.ACTION_ERROR)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(serviceReceiver, f, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("UnspecifiedRegisterReceiverFlag")
            registerReceiver(serviceReceiver, f)
        }
    }

    override fun onStop() {
        super.onStop()
        try { unregisterReceiver(serviceReceiver) } catch (_: Exception) {}
    }

    private fun initModels() {
        tvStatus.text = getString(R.string.settings_status_loading)
        val intent = Intent(this, TranscriptionService::class.java)
            .setAction(TranscriptionService.ACTION_INIT)
        startService(intent)
    }

    private fun updateIdleStatus() {
        tvStatus.text = getString(R.string.settings_status_idle)
    }

    private fun toast(msg: String) {
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }
}
