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
import android.os.IBinder;
import android.os.PowerManager;
import androidx.core.app.NotificationCompat;
import androidx.core.app.NotificationManagerCompat;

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
    static final String EXTRA_TITLE = "title";
    static final String EXTRA_TEXT = "text";
    static final String EXTRA_STATE = "state";
    static final String EXTRA_PROJECT = "project";
    static final String EXTRA_COMPUTER = "computerId";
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

    /** The intent that opens the app; `what` tells it where to go (rulzagent://open/<what>). */
    static Intent openIntent(Context context, String what) {
        return openIntent(context, what, null);
    }

    /**
     * The intent that opens the app on one computer's notification: rulzagent://open/<what>?c=<computer id>, so the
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

    /** Opens the app; `what` tells it where to go (rulzagent://open/<what>). */
    static PendingIntent openApp(Context context, String what, int requestCode) {
        return openApp(context, what, null, requestCode);
    }

    /** Opens the app on a computer (see openIntent). */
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
    private static void refreshSurfaces(Context context) {
        try {
            AgentWidgetProvider.refresh(context);
            AgentTileService.refresh(context);
        } catch (RuntimeException e) {
            // They are extras: never let them break the connection.
        }
    }

    private static Notification build(Context context) {
        return new NotificationCompat.Builder(context, CHANNEL)
            .setSmallIcon(R.drawable.ic_stat_rulz)
            .setColor(0xFFED000D)
            .setContentTitle(title)
            .setContentText(text)
            .setStyle(new NotificationCompat.BigTextStyle().bigText(text))
            .setContentIntent(openApp(context, "status", computerId, 0))
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .build();
    }

    /** Whether the background connection runs now (notification buttons are offered only then). */
    static synchronized boolean isRunning() {
        return running != null && !running.destroyed;
    }

    /** Changes what the ongoing notification says. Works while the app is in the background. */
    static synchronized boolean update(Context context, String newTitle, String newText, String newState, String newProject, String newComputerId) {
        // Kept even while the service isn't running: the next start shows it.
        title = newTitle;
        text = newText;
        state = newState;
        project = newProject;
        computerId = newComputerId == null ? "" : newComputerId;
        if (running == null || running.destroyed) return false;
        try {
            NotificationManagerCompat.from(context).notify(NOTIFICATION_ID, build(running));
        } catch (SecurityException e) {
            // No permission to show notifications; the service keeps running anyway.
        }
        refreshSurfaces(context.getApplicationContext());
        return true;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
      synchronized (ConnectionService.class) {
        if (destroyed) return START_NOT_STICKY;
        if (intent != null && intent.hasExtra(EXTRA_TITLE)) title = intent.getStringExtra(EXTRA_TITLE);
        if (intent != null && intent.hasExtra(EXTRA_TEXT)) text = intent.getStringExtra(EXTRA_TEXT);
        if (intent != null && intent.hasExtra(EXTRA_STATE)) state = intent.getStringExtra(EXTRA_STATE);
        if (intent != null && intent.hasExtra(EXTRA_PROJECT)) project = intent.getStringExtra(EXTRA_PROJECT);
        if (intent != null && intent.hasExtra(EXTRA_COMPUTER)) {
            String c = intent.getStringExtra(EXTRA_COMPUTER);
            computerId = c == null ? "" : c;
        }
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
            if (running == this) { running = null; busy = false; }
            if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
            wakeLock = null;
        }
        // Outside the lock above: WaitingNotification takes its own lock and may ask isRunning().
        WaitingNotification.backgroundStopped(getApplicationContext());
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
