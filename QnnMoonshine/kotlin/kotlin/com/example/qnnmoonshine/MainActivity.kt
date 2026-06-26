package com.example.qnnmoonshine

import android.Manifest
import android.content.BroadcastReceiver
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.view.View
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Thin UI shell. The decoder lives in [TranscriptionService] and is shared
 * between the mic path (foreground service) and the WAV file path (bound IPC).
 */
class MainActivity : AppCompatActivity() {

    companion object {
        /** External apps can fire this to start mic transcription headlessly. */
        const val ACTION_START_MIC = "com.example.qnnmoonshine.action.ACTIVITY_START_MIC"
        const val ACTION_STOP_MIC  = "com.example.qnnmoonshine.action.ACTIVITY_STOP_MIC"
        /** External apps fire this with a URI in EXTRA_STREAM (or intent.data)
         *  to transcribe a WAV file. Result returns via the standard RESULT
         *  broadcast. */
        const val ACTION_TRANSCRIBE_FILE = "com.example.qnnmoonshine.action.TRANSCRIBE_FILE"
        /** If true, activity finishes itself once mic has started. */
        const val EXTRA_HEADLESS   = "headless"
        /** If true, render the activity with a fully transparent theme so it
         *  doesn't visually replace the caller while we're processing. */
        const val EXTRA_TRANSPARENT = "transparent"
        /** If true, show the full testing UI. */
        const val EXTRA_TEST_MODE = "test_mode"
    }

    // Views — populated in onCreate via findViewById
    private lateinit var tvStatus: TextView
    private lateinit var tvResult: TextView
    private lateinit var tvInitSubtitle: TextView
    private lateinit var btnInit: Button
    private lateinit var btnPick: Button
    private lateinit var btnMic: Button
    private lateinit var tvTranscriptionLabel: TextView
    private lateinit var svResult: android.widget.ScrollView

    private var ready = false
    private var micRunning = false
    private var pendingHeadlessStart = false
    private var pendingMicStart = false
    private var transparentMode = false
    private var testMode = false

    private var service: TranscriptionService? = null
    private var bound = false

    private val pickAudio = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri -> uri?.let { transcribeFile(it) } }

    private val requestMicPerm = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted && pendingMicStart) {
            pendingMicStart = false
            startMicService()
        } else if (!granted) {
            pendingMicStart = false
            toast("Microphone permission required to use mic transcription")
        }
    }

    private val requestNotifPerm = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { /* ignore result */ }

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName, b: IBinder) {
            service = (b as TranscriptionService.LocalBinder).getService()
            bound = true
            if (service?.isReady() == true) onReady()
        }
        override fun onServiceDisconnected(name: ComponentName) {
            service = null
            bound = false
        }
    }

    private val serviceReceiver = object : BroadcastReceiver() {
        override fun onReceive(c: Context?, intent: Intent?) {
            when (intent?.action) {
                TranscriptionService.ACTION_READY -> onReady()
                TranscriptionService.ACTION_RESULT -> {
                    val text = intent.getStringExtra(TranscriptionService.EXTRA_TEXT) ?: return
                    val prev = tvResult.text.toString()
                    tvResult.text = if (prev.isEmpty()) text else "$prev $text"
                }
                TranscriptionService.ACTION_STATUS -> {
                    val text = intent.getStringExtra(TranscriptionService.EXTRA_TEXT) ?: return
                    tvStatus.text = text
                }
                TranscriptionService.ACTION_ERROR -> {
                    val text = intent.getStringExtra(TranscriptionService.EXTRA_TEXT) ?: return
                    toast(text)
                    onMicStopped()
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        transparentMode = intent?.getBooleanExtra(EXTRA_TRANSPARENT, false) == true
        testMode = intent?.getBooleanExtra(EXTRA_TEST_MODE, false) == true
        if (transparentMode) {
            setTheme(R.style.Theme_QnnMoonshineKotlin_Transparent)
        }
        super.onCreate(savedInstanceState)

        if (transparentMode) {
            applyStripeWindow()
            supportActionBar?.hide()
            setContentView(android.widget.FrameLayout(this).apply {
                setBackgroundColor(android.graphics.Color.TRANSPARENT)
            })
        } else {
            setContentView(R.layout.activity_main)
            tvStatus       = findViewById(R.id.tvStatus)
            tvResult       = findViewById(R.id.tvResult)
            tvInitSubtitle = findViewById(R.id.tvInitSubtitle)
            btnInit        = findViewById(R.id.btnInit)
            btnPick        = findViewById(R.id.btnPick)
            btnMic         = findViewById(R.id.btnMic)
            tvTranscriptionLabel = findViewById(R.id.tvTranscriptionLabel)
            svResult = findViewById(R.id.svResult)

            btnInit.setOnClickListener { initModels() }
            btnPick.setOnClickListener {
                if (!ready) { toast("Init models first"); return@setOnClickListener }
                pickAudio.launch(arrayOf("audio/*", "audio/wav", "audio/x-wav", "*/*"))
            }
            btnMic.setOnClickListener {
                if (micRunning) stopMicService() else checkAndStartMic()
            }
            applyModeUi()
        }

        AudioDumper.init(this)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestNotifPerm.launch(Manifest.permission.POST_NOTIFICATIONS)
        }

        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestMicPerm.launch(Manifest.permission.RECORD_AUDIO)
        }

        bindService(
            Intent(this, TranscriptionService::class.java),
            connection,
            Context.BIND_AUTO_CREATE
        )

        handleLaunchIntent(intent)
    }

    override fun onDestroy() {
        if (bound) {
            try { unbindService(connection) } catch (_: Exception) {}
            bound = false
            service = null
        }
        super.onDestroy()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        testMode = intent.getBooleanExtra(EXTRA_TEST_MODE, false)
        if (intent.getBooleanExtra(EXTRA_TRANSPARENT, false)) {
            applyStripeWindow()
            supportActionBar?.hide()
            setContentView(android.widget.FrameLayout(this).apply {
                setBackgroundColor(android.graphics.Color.TRANSPARENT)
            })
        } else if (::btnInit.isInitialized) {
            applyModeUi()
        }
        handleLaunchIntent(intent)
    }

    private fun applyModeUi() {
        if (testMode) {
            title = getString(R.string.menu_test)
            btnPick.visibility = View.VISIBLE
            btnMic.visibility = View.VISIBLE
            tvTranscriptionLabel.visibility = View.VISIBLE
            svResult.visibility = View.VISIBLE
            tvInitSubtitle.visibility = if (ready) View.GONE else View.VISIBLE
            btnPick.isEnabled = ready
            btnMic.isEnabled = ready
        } else {
            title = getString(R.string.app_name)
            btnPick.visibility = View.GONE
            btnMic.visibility = View.GONE
            tvTranscriptionLabel.visibility = View.GONE
            svResult.visibility = View.GONE
            tvInitSubtitle.visibility = if (ready) View.GONE else View.VISIBLE
        }
    }

    private fun applyStripeWindow() {
        val w = window ?: return
        val px = (1 * resources.displayMetrics.density).toInt().coerceAtLeast(1)
        val params = w.attributes.apply {
            width = px
            height = android.view.ViewGroup.LayoutParams.MATCH_PARENT
            gravity = android.view.Gravity.END or android.view.Gravity.CENTER_VERTICAL
            x = 0
            y = 0
            dimAmount = 0f
            flags = flags or android.view.WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                    android.view.WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
            format = android.graphics.PixelFormat.TRANSLUCENT
        }
        w.attributes = params
        w.setBackgroundDrawableResource(android.R.color.transparent)
    }

    private fun handleLaunchIntent(intent: Intent?) {
        when (intent?.action) {
            ACTION_START_MIC -> {
                pendingHeadlessStart = intent.getBooleanExtra(EXTRA_HEADLESS, true)
                checkAndStartMic()
            }
            ACTION_STOP_MIC -> {
                stopMicService()
                if (intent.getBooleanExtra(EXTRA_HEADLESS, true)) finish()
            }
            ACTION_TRANSCRIBE_FILE -> {
                val uri = intent.data
                    ?: intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)
                if (uri == null) {
                    toast("No URI provided")
                    if (intent.getBooleanExtra(EXTRA_HEADLESS, true)) finish()
                    return
                }
                val finishAfter = intent.getBooleanExtra(EXTRA_HEADLESS, true)
                transcribeFile(uri, finishAfter)
            }
        }
    }

    override fun onStart() {
        super.onStart()
        val f = IntentFilter().apply {
            addAction(TranscriptionService.ACTION_RESULT)
            addAction(TranscriptionService.ACTION_STATUS)
            addAction(TranscriptionService.ACTION_ERROR)
            addAction(TranscriptionService.ACTION_READY)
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

    private fun onReady() {
        if (ready) return
        ready = true
        if (transparentMode) return
        tvStatus.text = getString(R.string.status_ready)
        btnInit.text = getString(R.string.btn_enable_again)
        tvInitSubtitle.visibility = View.GONE
        if (testMode) {
            btnPick.isEnabled = true
            btnMic.isEnabled = true
        }
    }

    private fun initModels() {
        tvStatus.text = getString(R.string.status_loading)
        val intent = Intent(this, TranscriptionService::class.java)
            .setAction(TranscriptionService.ACTION_INIT)
        startService(intent)
    }

    private fun checkAndStartMic() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED)
            startMicService()
        else {
            pendingMicStart = true
            requestMicPerm.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    private fun startMicService() {
        micRunning = true
        if (!transparentMode) {
            btnMic.text = getString(R.string.btn_mic_stop)
            btnPick.isEnabled = false
            tvStatus.text = "Starting service…"
            tvResult.text = ""
        }

        val intent = Intent(this, TranscriptionService::class.java)
            .setAction(TranscriptionService.ACTION_START)
        ContextCompat.startForegroundService(this, intent)

        if (pendingHeadlessStart) {
            pendingHeadlessStart = false
            Handler(Looper.getMainLooper()).postDelayed(
                { if (!isFinishing) finish() }, 750
            )
        }
    }

    private fun stopMicService() {
        val intent = Intent(this, TranscriptionService::class.java)
            .setAction(TranscriptionService.ACTION_STOP)
        startService(intent)
        onMicStopped()
    }

    private fun onMicStopped() {
        micRunning = false
        if (transparentMode) return
        if (testMode) {
            btnMic.text = getString(R.string.btn_mic_start)
            btnPick.isEnabled = ready
        }
        tvStatus.text = getString(R.string.status_ready_short)
    }

    private fun transcribeFile(uri: Uri, finishAfter: Boolean = false) {
        if (!transparentMode) {
            tvStatus.text = "Reading audio…"
            tvResult.text = ""
        }
        lifecycleScope.launch {
            var svc = service
            var waited = 0
            while ((svc == null || !svc.isReady()) && waited < 2000) {
                kotlinx.coroutines.delay(50)
                waited += 50
                svc = service
            }
            if (svc == null || !svc.isReady()) {
                toast("Service not ready — press Init Models first")
                if (!transparentMode) tvStatus.text = "Ready"
                if (finishAfter) finish()
                return@launch
            }
            val text = withContext(Dispatchers.IO) {
                android.util.Log.i("MainActivity", "Reading WAV from: $uri")
                val wavData = WavReader.read(uri, this@MainActivity)
                    ?: return@withContext "Failed to read WAV file"
                if (wavData.sampleRate != 16000)
                    return@withContext "Need 16 kHz WAV, got ${wavData.sampleRate} Hz"
                val durationSec = wavData.samples.size / 16000
                withContext(Dispatchers.Main) {
                    if (!transparentMode)
                        tvStatus.text = "Transcribing (${durationSec}s audio)…"
                }
                svc.transcribeSamples(wavData.samples)
            }
            if (!transparentMode) {
                tvStatus.text = "Done"
                tvResult.text = text
            }
            if (text.isNotBlank()) {
                val out = Intent(TranscriptionService.ACTION_RESULT)
                    .addFlags(Intent.FLAG_INCLUDE_STOPPED_PACKAGES)
                    .putExtra(TranscriptionService.EXTRA_TEXT, text)
                sendBroadcast(Intent(out).setPackage(packageName))
                sendBroadcast(Intent(out).setPackage(null))
                callingActivity?.packageName?.let { sendBroadcast(Intent(out).setPackage(it)) }
                referrer?.host?.let { sendBroadcast(Intent(out).setPackage(it)) }
            }
            if (finishAfter) {
                Handler(Looper.getMainLooper()).postDelayed(
                    { if (!isFinishing) finish() }, 500
                )
            }
        }
    }

    private fun toast(msg: String) =
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    override fun onCreateOptionsMenu(menu: android.view.Menu): Boolean {
        if (!transparentMode && !testMode) {
            menuInflater.inflate(R.menu.main_menu, menu)
            return true
        }
        return false
    }

    override fun onOptionsItemSelected(item: android.view.MenuItem): Boolean {
        return if (item.itemId == R.id.action_test) {
            startActivity(Intent(this, MainActivity::class.java).putExtra(EXTRA_TEST_MODE, true))
            true
        } else super.onOptionsItemSelected(item)
    }
}
