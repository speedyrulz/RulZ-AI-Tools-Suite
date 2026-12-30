package dev.rulz.comfyremote

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.IntentCompat
import dev.rulz.comfyremote.ui.AppRoot

class MainActivity : ComponentActivity() {
    private val vm: AppViewModel get() = (application as ComfyApp).vm

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val vm = vm
        // Not after a rotation or a restore: the intent was handled the first time.
        if (savedInstanceState == null) handle(intent)
        setContent {
            val dark = isSystemInDarkTheme()
            val context = LocalContext.current
            val colors = when {
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.S ->
                    if (dark) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
                dark -> darkColorScheme()
                else -> lightColorScheme()
            }
            MaterialTheme(colorScheme = colors) {
                AppRoot(vm)
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handle(intent)
    }

    override fun onStart() {
        super.onStart()
        vm.onVisible(true)
    }

    override fun onStop() {
        vm.onVisible(false)
        super.onStop()
    }

    override fun onDestroy() {
        // The permission to read files another app shared ends with this activity, and so does an unanswered question.
        if (isFinishing) {
            vm.clearShared()
            vm.dismissCancelAsk()
        }
        super.onDestroy()
    }

    /** A tapped notification, or files shared from another app. */
    private fun handle(intent: Intent?) {
        // Opened again from the recent apps list: the intent is an old one that was acted on then.
        if (intent == null || intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY != 0) return
        when (intent.action) {
            RunNotifications.ACTION_OPEN -> {
                intent.getStringExtra(RunNotifications.EXTRA_JOB)?.let(vm::openJob)
                intent.getStringExtra(RunNotifications.EXTRA_RUN)?.let(vm::openRun)
            }
            RunNotifications.ACTION_ASK_CANCEL -> intent.getStringExtra(RunNotifications.EXTRA_JOB)?.let(vm::askCancel)
            Intent.ACTION_SEND -> IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)?.let { vm.receiveShared(listOf(it)) }
            Intent.ACTION_SEND_MULTIPLE -> IntentCompat.getParcelableArrayListExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)?.let { vm.receiveShared(it) }
        }
    }
}
