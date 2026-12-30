package dev.rulz.comfyremote

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.net.Uri
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import dev.rulz.comfy.client.JobProgress
import dev.rulz.comfyremote.ui.asksBeforeCancel
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch

/** The runs this phone queued that are not over yet, and the one to show: the running one, else the next in line. */
data class RunActivity(
    val open: Int = 0,
    /** The workflow of [run], as its path on the server. */
    val path: String? = null,
    val run: PhoneRun? = null,
) {
    val name: String get() = path?.substringAfterLast('/')?.removeSuffix(".json") ?: "ComfyUI"
}

/** The running run a notification's Cancel opened the app to ask about. */
data class CancelAsk(val promptId: String, val name: String)

/** The question about [promptId], or null when it is none of [open] (workflow path to a run that is not over). */
internal fun cancelAskFor(open: List<Pair<String, PhoneRun>>, promptId: String?): CancelAsk? =
    open.firstOrNull { it.second.progress.promptId == promptId }?.let { (path, run) -> CancelAsk(run.progress.promptId, RunActivity(path = path).name) }

/** A button drawn to cancel at once still may only while the run is waiting; [phase] is the run's now. */
internal fun cancelsAtOnce(phase: JobProgress.Phase?): Boolean = phase == JobProgress.Phase.QUEUED

/** Builds and posts the app's notifications: the ongoing one of [RunService], and one per run that ended in the background. */
class RunNotifications(private val context: Context) {
    private val manager = context.getSystemService(NotificationManager::class.java)

    init {
        // Low importance: the progress notification never makes a sound or pops up.
        manager.createNotificationChannel(NotificationChannel(CHANNEL_PROGRESS, "Runs in progress", NotificationManager.IMPORTANCE_LOW).apply { setShowBadge(false) })
        manager.createNotificationChannel(NotificationChannel(CHANNEL_DONE, "Finished runs", NotificationManager.IMPORTANCE_DEFAULT))
    }

    /** [preview] is the latest live preview frame of the run (PLAN.md section 8, point 4). */
    fun progress(activity: RunActivity, preview: Bitmap?, connected: Boolean): Notification {
        val run = activity.run
        val progress = run?.progress
        val builder =
            NotificationCompat.Builder(context, CHANNEL_PROGRESS)
                .setSmallIcon(R.drawable.ic_stat_run)
                .setContentTitle(activity.name + if (activity.open > 1) "  ·  ${activity.open - 1} more waiting" else "")
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setCategory(NotificationCompat.CATEGORY_PROGRESS)
                .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
                .setContentIntent(open(EXTRA_RUN, activity.path))
        val text =
            when {
                run == null || progress == null -> "Following runs"
                !connected -> "Connection lost; reconnecting…"
                progress.phase == JobProgress.Phase.QUEUED -> "Waiting in the server's queue"
                else -> {
                    val node = progress.runningNode?.let { run.titles[it] ?: "node $it" }
                    val step = if (progress.step != null && progress.steps != null) "step ${progress.step} of ${progress.steps}" else null
                    listOfNotNull(node, step).joinToString(" · ").ifEmpty { "Running" }
                }
            }
        builder.setContentText(text)
        val step = progress?.step
        val steps = progress?.steps
        if (connected && progress?.phase == JobProgress.Phase.RUNNING) {
            if (step != null && steps != null && steps > 0) builder.setProgress(steps, step.coerceIn(0, steps), false) else builder.setProgress(0, 0, true)
        }
        if (preview != null && connected) builder.setLargeIcon(preview)
        if (progress != null) {
            // A running run is asked about, in the app: Android 12 and later let the button itself open it, not a service.
            val cancel = if (asksBeforeCancel(progress.phase)) open(EXTRA_JOB, progress.promptId, ACTION_ASK_CANCEL, "ask-cancel") else cancelNow(progress.promptId)
            builder.addAction(0, "Cancel", cancel)
        }
        return builder.build()
    }

    private fun cancelNow(promptId: String): PendingIntent {
        // The data makes the intent of one run different from another's; extras alone do not.
        val cancel = Intent(context, RunService::class.java).setAction(ACTION_CANCEL)
            .setData(Uri.Builder().scheme("comfyremote").authority("cancel").appendPath(promptId).build())
            .putExtra(EXTRA_JOB, promptId)
        return PendingIntent.getService(context, 1, cancel, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
    }

    /** A run ended while the app was not on screen. [picture] is its first image, when it made one. */
    fun done(name: String, run: PhoneRun, picture: Bitmap?) {
        val progress = run.progress
        val failed = progress.phase != JobProgress.Phase.SUCCEEDED
        val start = progress.startedAtMs
        val end = progress.finishedAtMs
        val took = if (start != null && end != null) " in " + android.text.format.DateUtils.formatElapsedTime((end - start) / 1000) else ""
        val builder =
            NotificationCompat.Builder(context, CHANNEL_DONE)
                .setSmallIcon(R.drawable.ic_stat_run)
                .setContentTitle(if (failed) "$name failed" else "$name finished")
                .setContentText(if (failed) progress.error?.message ?: "The run did not finish." else "Run ${run.number}$took")
                .setAutoCancel(true)
                .setContentIntent(open(EXTRA_JOB, progress.promptId))
        if (failed) builder.setStyle(NotificationCompat.BigTextStyle().bigText(progress.error?.message ?: "The run did not finish."))
        if (picture != null) {
            builder.setLargeIcon(picture)
            builder.setStyle(NotificationCompat.BigPictureStyle().bigPicture(picture).bigLargeIcon(null as Bitmap?))
        }
        // Without the notification permission this does nothing, which is what the user chose.
        runCatching { manager.notify(progress.promptId.hashCode(), builder.build()) }
    }

    fun update(notification: Notification) = runCatching { manager.notify(ONGOING_ID, notification) }

    /** Opens the app on a run screen ([EXTRA_RUN]) or a job ([EXTRA_JOB]), or on the question whether to cancel one. */
    private fun open(extra: String, value: String?, action: String = ACTION_OPEN, kind: String = extra): PendingIntent {
        val intent =
            Intent(context, MainActivity::class.java).setAction(action)
                // Extras are not part of what makes two pending intents different; the data is.
                .setData(Uri.Builder().scheme("comfyremote").authority(kind).appendPath(value.orEmpty()).build())
                .putExtra(extra, value)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
        return PendingIntent.getActivity(context, 0, intent, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
    }

    companion object {
        const val CHANNEL_PROGRESS = "runs"
        const val CHANNEL_DONE = "done"
        const val ONGOING_ID = 1
        const val ACTION_OPEN = "dev.rulz.comfyremote.OPEN"
        const val ACTION_CANCEL = "dev.rulz.comfyremote.CANCEL"
        const val ACTION_ASK_CANCEL = "dev.rulz.comfyremote.ASK_CANCEL"
        const val EXTRA_RUN = "run"
        const val EXTRA_JOB = "job"
    }
}

/**
 * Keeps the app's process, and with it the socket, alive while runs queued from this phone are not
 * over, and shows their progress in a notification (PLAN.md section 10). The job itself runs on the
 * server whatever the phone does; this is only for following it with the screen off.
 *
 * It holds no state of its own: everything comes from the [AppViewModel] that [ComfyApp] keeps. It
 * stops when no run is open, when the user turns background following off, when the server has
 * been unreachable for [OFFLINE_LIMIT_MS], or when the system's time limit for this kind of service
 * is reached. A run that ends after that is filled in from the server when the app is opened.
 */
class RunService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var inForeground = false
    private var stopping = false
    /** Stopped for a reason other than "nothing left to follow"; the view model then does not start it again. */
    private var gaveUp = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        val vm = (application as ComfyApp).vm
        vm.serviceAlive(true)
        if (!foreground(vm)) return
        scope.launch {
            val link = vm.server.map { (it.socket == SocketState.Connected) to it.background }.distinctUntilChanged()
            // Only what to show is combined here. The notification itself is built below, once per
            // update that is posted: building one for every progress event and preview frame, most
            // of them dropped by conflate, made two pending intents (system calls) each time.
            combine(vm.activity, vm.notePreview, link) { activity, preview, (connected, enabled) ->
                if (activity.open == 0 || !enabled) null else Triple(activity, preview, connected)
            }.conflate().collect { shown ->
                if (stopping) return@collect
                if (shown == null) {
                    finish()
                    return@collect
                }
                val (activity, preview, connected) = shown
                vm.notifications.update(vm.notifications.progress(activity, preview, connected))
                delay(UPDATE_MS) // the system drops updates that come faster than a few per second
            }
        }
        scope.launch {
            vm.server.map { it.socket == SocketState.Connected }.distinctUntilChanged().collectLatest { connected ->
                if (!connected) {
                    delay(OFFLINE_LIMIT_MS)
                    finish(giveUp = true)
                }
            }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val vm = (application as ComfyApp).vm
        // Every start must be answered with startForeground, also the ones that only carry an action.
        if (stopping || !foreground(vm)) return START_NOT_STICKY
        if (intent?.action == RunNotifications.ACTION_CANCEL) intent.getStringExtra(RunNotifications.EXTRA_JOB)?.let(vm::cancelFromNotification)
        if (vm.activity.value.open == 0) finish()
        return START_NOT_STICKY
    }

    private fun foreground(vm: AppViewModel): Boolean {
        if (inForeground) return true
        return try {
            val connected = vm.server.value.socket == SocketState.Connected
            ServiceCompat.startForeground(
                this, RunNotifications.ONGOING_ID, vm.notifications.progress(vm.activity.value, vm.notePreview.value, connected),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
            )
            inForeground = true
            true
        } catch (e: Exception) {
            // Android refuses a foreground start from the background; the run is then followed only while the app is open.
            finish(giveUp = true)
            false
        }
    }

    /** Android 15 and later limit this kind of service to six hours a day. */
    override fun onTimeout(startId: Int, fgsType: Int) = finish(giveUp = true)

    private fun finish(giveUp: Boolean = false) {
        if (giveUp) gaveUp = true
        // Nothing may post the notification again between here and onDestroy.
        stopping = true
        if (inForeground) ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        inForeground = false
        stopSelf()
    }

    override fun onDestroy() {
        scope.cancel()
        (application as ComfyApp).vm.serviceAlive(false, retry = !gaveUp)
        super.onDestroy()
    }

    private companion object {
        const val UPDATE_MS = 1_000L
        const val OFFLINE_LIMIT_MS = 15 * 60_000L
    }
}
