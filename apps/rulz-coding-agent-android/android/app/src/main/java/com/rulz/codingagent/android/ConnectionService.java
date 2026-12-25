package com.rulz.codingagent.android;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.net.Uri;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;
import androidx.core.app.NotificationCompat;
import androidx.core.app.NotificationManagerCompat;
import com.getcapacitor.JSObject;
import java.util.Objects;
import java.util.UUID;

/**
 * Keeps the app's process (and so its connection to the computer) alive while the app is in the
 * background, so it can tell the owner when a task finishes or needs them. Android requires the
 * ongoing notification this shows; it also shows what the agent is doing right now.
 */
public class ConnectionService extends Service {

    static final String CHANNEL = "status";
    static final String CHANNEL_WAITING = "waiting";
    static final String CHANNEL_FINISHED = "finished";
    static final int NOTIFICATION_ID = 7420;
    /** A task can't keep the phone awake longer than this. */
    private static final long MAX_BUSY_MS = 3 * 60 * 60 * 1000L;

    private static ConnectionService running;
    private static boolean busy;
    private static String title = "Connected";
    private static String text = "";
    /** working, waiting, paused, idle or offline: for the tile and the widget. */
    private static String state = "idle";
    private static String project = "";
    /** The computer the status is about (the one that needs the owner most): tapping the notification, tile or widget opens it. */
    private static String computerId = "";
    /** The computer a tap on the notification opens: `computerId`, except while it says how a press on Stop for another one goes. */
    private static String tapComputerId = "";
    /** That computer's running task: the notification's timer, bar and Stop button. Null when none runs (or nobody knows). */
    private static Task task;

    /** The running task the notification shows. */
    private static final class Task {
        final String computerId;
        final String projectPath;
        final String taskId;
        /** By this phone's clock; 0 when not known. */
        final long startedAt;
        /** The agent's checklist; `total` 0 when it keeps none. */
        final int done;
        final int total;
        final boolean canStop;

        Task(JSObject o) {
            computerId = o.optString("computerId", "");
            projectPath = o.optString("projectPath", "");
            taskId = o.optString("taskId", "");
            startedAt = o.optLong("startedAt", 0);
            done = o.optInt("done", 0);
            total = o.optInt("total", 0);
            canStop = o.optBoolean("canStop", false) && !computerId.isEmpty() && !projectPath.isEmpty() && !taskId.isEmpty();
        }
    }

    private PowerManager.WakeLock wakeLock;
    private boolean destroyed;

    static void createChannels(Context context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return;
        NotificationManager nm = context.getSystemService(NotificationManager.class);
        // 0.2.0 showed a silent "connection" channel at the lowest importance, which can't be raised.
        nm.deleteNotificationChannel("connection");
        NotificationChannel connection = new NotificationChannel(CHANNEL, "What the agent is doing", NotificationManager.IMPORTANCE_LOW);
        connection.setDescription("What the agent is doing, while RulZ Agent stays connected in the background");
        connection.setShowBadge(false);
        nm.createNotificationChannel(connection);
        // Same ids as earlier versions used, so the owner's choices for them are kept.
        NotificationChannel waiting = new NotificationChannel(CHANNEL_WAITING, "Waiting for you", NotificationManager.IMPORTANCE_HIGH);
        waiting.setDescription("Permission requests, questions and pauses");
        waiting.enableVibration(true);
        nm.createNotificationChannel(waiting);
        NotificationChannel finished = new NotificationChannel(CHANNEL_FINISHED, "Task finished", NotificationManager.IMPORTANCE_DEFAULT);
        finished.setDescription("A task finished on your computer");
        nm.createNotificationChannel(finished);
    }

    /**
     * The intent that opens the app (`what` tells it where to go) on one computer's notification: rulzagent://open/<what>?c=<computer id>, so the
     * app chooses that computer first. Different computers give different PendingIntents (the data URI differs).
     */
    static Intent openIntent(Context context, String what, String computerId) {
        Uri.Builder uri = new Uri.Builder().scheme("rulzagent").authority("open").appendPath(what);
        if (computerId != null && !computerId.isEmpty()) uri.appendQueryParameter("c", computerId);
        // A one-time mark with the time it was made (<id>.<ms>): the app counts a tap as the owner's own try only the
        // first time it sees it and only shortly after it was made, so the same intent handed over again (the
        // activity restored from Recents) never tries a refused computer. The status (ongoing notification, tile,
        // widget) never tries one, so it has none.
        if (!"status".equals(what)) uri.appendQueryParameter("tap", java.util.UUID.randomUUID().toString() + "." + System.currentTimeMillis());
        return new Intent(context, MainActivity.class)
            .setAction(Intent.ACTION_VIEW)
            .setData(uri.build())
            .setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
    }

    /** Opens the app; `what` tells it where to go, on which computer (see openIntent). */
    static PendingIntent openApp(Context context, String what, String computerId, int requestCode) {
        return PendingIntent.getActivity(context, requestCode, openIntent(context, what, computerId), PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
    }

    /**
     * What the tile and the widget show, read at once so they never mix two computers: { state, project, computer id }
     * (the id "" when not known: a tap then opens the app as it is), or null while the background connection isn't running.
     */
    static synchronized String[] agentState() {
        if (running == null || running.destroyed) return null;
        return new String[] { state, project, computerId };
    }

    /** Tells the tile and the widget that the state changed (or that the connection stopped). */
    static void refreshSurfaces(Context context) {
        try {
            AgentWidgetProvider.refresh(context);
            AgentTileService.refresh(context);
        } catch (RuntimeException e) {
            // They are extras: never let them break the connection.
        }
    }

    private static Notification build(Context context) {
        // Caller holds ConnectionService.class. A press on Stop that the web part hasn't taken yet has the first word.
        String shownTitle = pressToken == null ? title : pressTitle;
        String shownText = pressToken == null ? text : pressText;
        NotificationCompat.Builder n = new NotificationCompat.Builder(context, CHANNEL)
            .setSmallIcon(R.drawable.ic_stat_rulz)
            .setColor(0xFFED000D)
            .setContentTitle(shownTitle)
            .setContentText(shownText)
            .setStyle(new NotificationCompat.BigTextStyle().bigText(shownText))
            .setContentIntent(openApp(context, "status", tapComputerId, 0))
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setCategory(NotificationCompat.CATEGORY_SERVICE);
        if (pressToken == null && task != null) {
            // Android counts the time itself: nothing is posted for a passing second.
            if (task.startedAt > 0) n.setWhen(task.startedAt).setShowWhen(true).setUsesChronometer(true);
            if (task.total > 0) n.setProgress(task.total, task.done, false);
            if (task.canStop) n.addAction(TaskAction.stopButton(context, task.computerId, task.projectPath, task.taskId));
        }
        markStop();
        return n.build();
    }

    // ---------- Stop ----------

    /** A press this soon after the button appeared, or moved to another task, is ignored: a tap meant for something else. */
    private static final long STOP_GUARD_MS = 1000;
    /** How long the web part gets to take a press over. A later one it doesn't send any more (STOP_CONFIRM_MS in src/lib/taskPress.ts). */
    private static final long STOP_TIMEOUT_MS = 8000;
    /** How long the notification then says that there was no answer. */
    private static final long STOP_NOTICE_MS = 6000;

    private static final Handler main = new Handler(Looper.getMainLooper());
    /** The task the Stop button shown now is for ("" without one), and since when (SystemClock.elapsedRealtime). */
    private static String stopShown = "";
    private static long stopSince;
    /** A press the web part hasn't taken over yet, and what the notification says about it meanwhile. */
    private static String pressToken;
    private static String pressTitle = "";
    private static String pressText = "";

    private static String stopKey(String computerId, String projectPath, String taskId) {
        return computerId + "\n" + projectPath + "\n" + taskId;
    }

    /** Called with every post: the second starts again only when the button appears or its task changes. */
    private static void markStop() {
        String now = pressToken == null && task != null && task.canStop ? stopKey(task.computerId, task.projectPath, task.taskId) : "";
        if (now.equals(stopShown)) return;
        stopShown = now;
        stopSince = SystemClock.elapsedRealtime();
    }

    /** Stop was pressed (NotificationActionReceiver): handed to the web part, if it is for the task shown now. */
    static void stopPressed(Context context, Uri data) {
        KeepAlivePlugin plugin = KeepAlivePlugin.live();
        String token = UUID.randomUUID().toString();
        JSObject event = new JSObject();
        synchronized (ConnectionService.class) {
            // Without the app or its service this notification is going away.
            if (plugin == null || running == null || running.destroyed) return;
            String computer = TaskAction.param(data, "c");
            String path = TaskAction.param(data, "p");
            String id = TaskAction.param(data, "t");
            // An old button (its task ended, or another one shows now, or a press is on its way), or one that just appeared under the finger.
            if (!stopShown.equals(stopKey(computer, path, id)) || SystemClock.elapsedRealtime() - stopSince < STOP_GUARD_MS) return;
            pressToken = token;
            pressTitle = "Stopping…";
            pressText = "Telling your computer.";
            post();
            main.postDelayed(() -> stopUnanswered(token), STOP_TIMEOUT_MS);
            event.put("kind", "stop");
            event.put("token", token);
            event.put("computerId", computer);
            event.put("projectPath", path);
            event.put("taskId", id);
            event.put("at", System.currentTimeMillis());
        }
        plugin.sendTaskAction(event, () -> stopUnanswered(token));
    }

    /** The web part didn't take the press over: said for a moment, then the normal status comes back. */
    private static synchronized void stopUnanswered(String token) {
        if (!token.equals(pressToken) || !"Stopping…".equals(pressTitle)) return;
        pressTitle = "Couldn't stop it from here";
        pressText = "No answer from the app yet. Open it to check.";
        post();
        main.postDelayed(() -> endPress(token), STOP_NOTICE_MS);
    }

    private static synchronized void endPress(String token) {
        if (!token.equals(pressToken)) return;
        pressToken = null;
        post();
    }

    /** Shows the notification as it is now, while the service runs. */
    private static void post() {
        // Caller holds ConnectionService.class.
        if (running == null || running.destroyed) return;
        try {
            NotificationManagerCompat.from(running).notify(NOTIFICATION_ID, build(running));
        } catch (SecurityException e) {
            // No permission to show notifications; the service keeps running anyway.
        }
    }

    /** Whether the background connection runs now (notification buttons are offered only then). */
    static synchronized boolean isRunning() {
        return running != null && !running.destroyed;
    }

    /**
     * Changes what the ongoing notification says. Works while the app is in the background. `o`: { title, text, state,
     * project, computerId, tapComputerId?, task?, pressed? }; `task` is the running one (see Task), `pressed` the last press
     * on Stop the web part took: from then on its own text says how that goes.
     */
    static synchronized boolean update(Context context, JSObject o) {
        String newState = o.optString("state", "idle");
        String newProject = o.optString("project", "");
        String computer = o.optString("computerId", "");
        // The tile and the widget show only these: a new sentence in the notification changes nothing there.
        boolean surfacesChanged = !Objects.equals(state, newState) || !Objects.equals(project, newProject) || !computerId.equals(computer);
        // Kept even while the service isn't running: the next start shows it.
        title = o.optString("title", "Connected");
        text = o.optString("text", "");
        state = newState;
        project = newProject;
        computerId = computer;
        tapComputerId = o.optString("tapComputerId", computer);
        JSObject t = o.getJSObject("task");
        task = t == null ? null : new Task(t);
        if (pressToken != null && pressToken.equals(o.optString("pressed", ""))) pressToken = null;
        if (running == null || running.destroyed) return false;
        post();
        if (surfacesChanged) refreshSurfaces(context.getApplicationContext());
        return true;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
      synchronized (ConnectionService.class) {
        if (destroyed) return START_NOT_STICKY;
        createChannels(this);
        Notification notification = build(this);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        } else {
            startForeground(NOTIFICATION_ID, notification);
        }
        running = this;
        applyBusy();
        refreshSurfaces(getApplicationContext());
        return START_NOT_STICKY;
      }
    }

    /** While a task runs on the computer, the phone stays awake so its messages arrive right away. */
    static synchronized void setBusy(boolean value) {
        busy = value;
        if (running != null) running.applyBusy();
    }

    private void applyBusy() {
        // Caller holds ConnectionService.class.
        if (destroyed || running != this) return;
        if (busy) {
            if (wakeLock == null) {
                PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "RulZAgent:task");
                wakeLock.setReferenceCounted(false);
            }
            wakeLock.acquire(MAX_BUSY_MS);
        } else if (wakeLock != null && wakeLock.isHeld()) {
            wakeLock.release();
        }
    }

    @Override
    public void onDestroy() {
        synchronized (ConnectionService.class) {
            destroyed = true;
            if (running == this) {
                running = null;
                busy = false;
                // Its Stop button went with it: the next one is a new one.
                stopShown = "";
                pressToken = null;
            }
            if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
            wakeLock = null;
        }
        // Outside the lock above: WaitingNotification takes its own lock and may ask isRunning().
        WaitingNotification.backgroundStopped(getApplicationContext());
        TaskAction.backgroundStopped(getApplicationContext());
        // Back to "Open the app to connect" (isRunning() is false by now).
        refreshSurfaces(getApplicationContext());
        super.onDestroy();
    }

    @Override
    public void onTaskRemoved(Intent rootIntent) {
        setBusy(false);
        stopSelf();
        super.onTaskRemoved(rootIntent);
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
