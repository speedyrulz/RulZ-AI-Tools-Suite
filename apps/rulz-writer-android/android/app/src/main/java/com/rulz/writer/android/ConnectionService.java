package com.rulz.writer.android;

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
import android.os.SystemClock;
import androidx.core.app.NotificationCompat;
import androidx.core.app.NotificationManagerCompat;

/**
 * Keeps the app's process (and so its connection to the computer) alive while the app is in the
 * background, so it can tell the owner when a job finishes. Android requires the
 * ongoing notification this shows; it also shows what is going on right now.
 */
public class ConnectionService extends Service {

    static final String CHANNEL = "status";
    static final String CHANNEL_WAITING = "waiting";
    static final String CHANNEL_FINISHED = "finished";
    static final int NOTIFICATION_ID = 7421;
    static final String EXTRA_TITLE = "title";
    static final String EXTRA_TEXT = "text";
    /** A job can't keep the phone awake longer than this. */
    private static final long MAX_BUSY_MS = 3 * 60 * 60 * 1000L;
    /** After the connection drops during a job, the phone stays awake this long at most. */
    private static final long MAX_DROPPED_MS = 10 * 60 * 1000L;
    /** Those minutes start anew only after the connection has held this long: a flapping one doesn't renew them. */
    private static final long STEADY_MS = 2 * 60 * 1000L;

    private static ConnectionService running;
    private static boolean busy;
    private static boolean connected = true;
    /** When the connection first dropped during what runs now (elapsedRealtime); 0 = it hasn't. */
    private static long droppedAt;
    private static long connectedAt;
    private static String title = "Connected";
    private static String text = "";
    private PowerManager.WakeLock wakeLock;
    private boolean destroyed;

    static void createChannels(Context context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return;
        NotificationManager nm = context.getSystemService(NotificationManager.class);
        // 0.2.0 showed a silent "connection" channel at the lowest importance, which can't be raised.
        nm.deleteNotificationChannel("connection");
        NotificationChannel connection = new NotificationChannel(CHANNEL, "Connection", NotificationManager.IMPORTANCE_LOW);
        connection.setDescription("What RulZ Writer is doing, while it stays connected in the background");
        connection.setShowBadge(false);
        nm.createNotificationChannel(connection);
        // Same ids as earlier versions used, so the owner's choices for them are kept.
        NotificationChannel waiting = new NotificationChannel(CHANNEL_WAITING, "Waiting for you", NotificationManager.IMPORTANCE_HIGH);
        waiting.setDescription("Needs your attention");
        waiting.enableVibration(true);
        nm.createNotificationChannel(waiting);
        NotificationChannel finished = new NotificationChannel(CHANNEL_FINISHED, "Job finished", NotificationManager.IMPORTANCE_DEFAULT);
        finished.setDescription("A job finished on your computer");
        nm.createNotificationChannel(finished);
    }

    /** Opens the app; `what` tells it where to go (rulzwriter://open/<what>). */
    static PendingIntent openApp(Context context, String what, int requestCode) {
        Intent open = new Intent(context, MainActivity.class)
            .setAction(Intent.ACTION_VIEW)
            .setData(Uri.parse("rulzwriter://open/" + what))
            .setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        return PendingIntent.getActivity(context, requestCode, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
    }

    /**
     * What the lock screen shows when the phone is set to hide sensitive notification content: no story,
     * project or computer names, no text from the story. With "show all content" Android shows the full one.
     */
    static Notification lockScreenVersion(Context context, String channel, String title) {
        return new NotificationCompat.Builder(context, channel)
            .setSmallIcon(R.drawable.ic_stat_rulz)
            .setColor(0xFFED000D)
            .setContentTitle(title)
            .build();
    }

    private static Notification build(Context context) {
        return new NotificationCompat.Builder(context, CHANNEL)
            .setVisibility(NotificationCompat.VISIBILITY_PRIVATE)
            .setPublicVersion(lockScreenVersion(context, CHANNEL, "RulZ Writer is connected"))
            .setSmallIcon(R.drawable.ic_stat_rulz)
            .setColor(0xFFED000D)
            .setContentTitle(title)
            .setContentText(text)
            .setStyle(new NotificationCompat.BigTextStyle().bigText(text))
            .setContentIntent(openApp(context, "project", 0))
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .build();
    }

    /** Changes what the ongoing notification says. Works while the app is in the background. */
    static synchronized boolean update(Context context, String newTitle, String newText) {
        // Kept even while the service isn't running: the next start shows it.
        title = newTitle;
        text = newText;
        if (running == null || running.destroyed) return false;
        try {
            NotificationManagerCompat.from(context).notify(NOTIFICATION_ID, build(running));
        } catch (SecurityException e) {
            // No permission to show notifications; the service keeps running anyway.
        }
        return true;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
      synchronized (ConnectionService.class) {
        if (destroyed) return START_NOT_STICKY;
        if (intent != null && intent.hasExtra(EXTRA_TITLE)) title = intent.getStringExtra(EXTRA_TITLE);
        if (intent != null && intent.hasExtra(EXTRA_TEXT)) text = intent.getStringExtra(EXTRA_TEXT);
        createChannels(this);
        Notification notification = build(this);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        } else {
            startForeground(NOTIFICATION_ID, notification);
        }
        running = this;
        applyBusy();
        return START_NOT_STICKY;
      }
    }

    /**
     * While a job runs on the computer, the phone stays awake so its messages arrive right away. With the connection
     * down it stays awake only MAX_DROPPED_MS from the first drop, enforced by the wake lock's own time limit: the page
     * may not run again to let go of it.
     */
    static synchronized void setBusy(boolean value, boolean linked) {
        long now = SystemClock.elapsedRealtime();
        if (!value) droppedAt = 0;
        else if (!linked && (droppedAt == 0 || (connected && now - connectedAt >= STEADY_MS))) droppedAt = now;
        if (linked && !connected) connectedAt = now;
        busy = value;
        connected = linked;
        if (running != null) running.applyBusy();
    }

    private void applyBusy() {
        // Caller holds ConnectionService.class.
        if (destroyed || running != this) return;
        long hold = 0;
        if (busy) hold = connected ? MAX_BUSY_MS : droppedAt + MAX_DROPPED_MS - SystemClock.elapsedRealtime();
        if (hold > 0) {
            if (wakeLock == null) {
                PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "RulZWriter:job");
                wakeLock.setReferenceCounted(false);
            }
            wakeLock.acquire(hold);
        } else if (wakeLock != null && wakeLock.isHeld()) {
            wakeLock.release();
        }
    }

    @Override
    public void onDestroy() {
        synchronized (ConnectionService.class) {
            destroyed = true;
            if (running == this) { running = null; busy = false; connected = true; droppedAt = 0; }
            if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
            wakeLock = null;
        }
        super.onDestroy();
    }

    @Override
    public void onTaskRemoved(Intent rootIntent) {
        setBusy(false, true);
        stopSelf();
        super.onTaskRemoved(rootIntent);
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
