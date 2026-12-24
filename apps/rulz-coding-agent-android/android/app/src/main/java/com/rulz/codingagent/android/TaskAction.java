package com.rulz.codingagent.android;

import android.app.Notification;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.service.notification.StatusBarNotification;
import androidx.core.app.NotificationCompat;
import androidx.core.app.NotificationManagerCompat;
import androidx.core.app.RemoteInput;
import com.getcapacitor.JSObject;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.UUID;

/**
 * The buttons that act on a task: Stop on the ongoing notification (what it does there is in ConnectionService), and
 * Reply on a finished task's notification, which starts the next task in the same project.
 *
 * A reply is handed to the web part (KeepAlivePlugin's "taskAction" event), which checks it, sends it at most once and
 * says how it went (KeepAlive.replyDone). Meanwhile, and until the owner is done with it, its notification is written here:
 * what was typed stays on it whenever it wasn't surely sent, and only a newer finished notification takes its place (the
 * reply then moves aside, to an id of its own). The typed text is never on the lock screen and never logged.
 */
final class TaskAction {

    static final String ACTION_STOP = "com.rulz.codingagent.android.TASK_STOP";
    static final String ACTION_REPLY = "com.rulz.codingagent.android.TASK_REPLY";
    static final String EVENT = "taskAction";
    static final String KEY_TEXT = "text";

    private static final int RC_STOP = 120;
    private static final int RC_REPLY = 121;
    private static final int RC_OPEN_REPLY = 122;

    /** How long the web part gets to say how a reply went. Nothing is sent as late as this (REPLY_SEND_BY_MS in src/lib/taskPress.ts). */
    private static final long REPLY_TIMEOUT_MS = 60_000;
    /** "Started" and "Added to the queue" go by themselves. */
    private static final long SUCCESS_MS = 10_000;
    /** "Started" quotes at most this much of the request. */
    private static final int SHOWN_CHARS = 200;
    /** Android may not list a notification yet this soon after it was posted. */
    private static final long JUST_POSTED_MS = 1500;
    /** A reply whose notification's id a newer one took goes on under an id this much higher, or twice, up to MAX_ASIDE times (nothing else uses those, see alertIds in src/lib/alerts.ts). */
    private static final int ASIDE = 100;
    private static final int MAX_ASIDE = 8;

    // What was typed, and what it is about, kept on its notification itself: all that is left when Android ends the app
    // (see restore). The lock screen's version of the notification has none of it.
    private static final String EXTRA_RUN = "rulz.run";
    private static final String EXTRA_TEXT = "rulz.text";
    private static final String EXTRA_TITLE = "rulz.title";
    private static final String EXTRA_BODY = "rulz.body";
    private static final String EXTRA_COMPUTER = "rulz.computer";
    private static final String EXTRA_PROJECT = "rulz.project";
    private static final String EXTRA_TASK = "rulz.task";
    private static final String EXTRA_SENDING = "rulz.sending";
    private static final String EXTRA_CAN_REPLY = "rulz.canReply";
    /** This run of the app: what it posted itself is in `entries`, or was given up. */
    private static final String RUN = UUID.randomUUID().toString();

    /** One notification about a finished task, or about the reply to it. */
    private static final class Entry {
        int id;
        final String computerId;
        final String projectPath;
        final String taskId;
        String title;
        String body;
        /** What the owner typed; null before a reply and once it surely arrived. */
        String text;
        /** The reply it is about, for its result. */
        String token;
        boolean sending;
        boolean canReply;
        /** The reply surely arrived: said for a moment. */
        boolean success;
        long postedAt;

        Entry(int id, String computerId, String projectPath, String taskId, String title, String body) {
            this.id = id;
            this.computerId = computerId;
            this.projectPath = projectPath;
            this.taskId = taskId;
            this.title = title;
            this.body = body;
        }

        boolean isAbout(Uri data) {
            return !taskId.isEmpty() && taskId.equals(param(data, "t")) && computerId.equals(param(data, "c"));
        }
    }

    private static final Handler main = new Handler(Looper.getMainLooper());
    private static final HashMap<Integer, Entry> entries = new HashMap<>();

    private TaskAction() {}

    // ---------- The buttons ----------

    /** Intents that differ only in their extras are the same PendingIntent to Android, so what a button is about goes in its data URI. */
    private static Uri.Builder about(String what, String computerId, String projectPath, String taskId) {
        return new Uri.Builder()
            .scheme("rulzagent-action")
            .authority(what)
            .appendQueryParameter("c", computerId)
            .appendQueryParameter("p", projectPath)
            .appendQueryParameter("t", taskId);
    }

    static String param(Uri data, String key) {
        String v = data == null ? null : data.getQueryParameter(key);
        return v == null ? "" : v;
    }

    /** One tap, without unlocking first. */
    static NotificationCompat.Action stopButton(Context context, String computerId, String projectPath, String taskId) {
        Intent intent = new Intent(context, NotificationActionReceiver.class).setAction(ACTION_STOP).setData(about("stop", computerId, projectPath, taskId).build());
        PendingIntent pi = PendingIntent.getBroadcast(context, RC_STOP, intent, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        return new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Stop", pi).build();
    }

    private static NotificationCompat.Action replyButton(Context context, Entry e) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            // Android 7 to 11 can't ask for unlocking first: Reply opens the app instead.
            return new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Reply", ConnectionService.openApp(context, "project", e.computerId, RC_OPEN_REPLY)).build();
        }
        Uri data = about("reply", e.computerId, e.projectPath, e.taskId).appendQueryParameter("n", String.valueOf(e.id)).build();
        Intent intent = new Intent(context, NotificationActionReceiver.class).setAction(ACTION_REPLY).setData(data);
        // Mutable, because Android puts the typed text in it; it can only go to this app's own receiver.
        PendingIntent pi = PendingIntent.getBroadcast(context, RC_REPLY, intent, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_MUTABLE);
        return new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Reply", pi)
            .addRemoteInput(new RemoteInput.Builder(KEY_TEXT).setLabel("Your next request").build())
            .setAllowGeneratedReplies(false)
            .setSemanticAction(NotificationCompat.Action.SEMANTIC_ACTION_REPLY)
            .setAuthenticationRequired(true)
            .build();
    }

    // ---------- Finished notifications (KeepAlivePlugin.notify / cancel) ----------

    /**
     * Shows a notification on the "Task finished" channel (or the test one). `reply` ({ computerId, projectPath, taskId }):
     * with Reply, while the background connection runs. It always takes its id: a reply still under it moves aside.
     */
    static synchronized void show(Context context, int id, JSObject reply, String title, String body, NotificationCompat.Builder n) {
        // Also right after a restart: a reply from before it must not be written over.
        if (!entries.containsKey(id)) restore(context);
        moveAside(context, id);
        Entry e = new Entry(id, str(reply, "computerId"), str(reply, "projectPath"), str(reply, "taskId"), title, body);
        e.canReply = !e.computerId.isEmpty() && !e.projectPath.isEmpty() && !e.taskId.isEmpty() && ConnectionService.isRunning();
        e.postedAt = SystemClock.elapsedRealtime();
        entries.put(id, e);
        if (e.canReply) n.addAction(replyButton(context, e));
        NotificationManagerCompat.from(context).notify(id, n.build());
    }

    private static String str(JSObject o, String key) {
        return o == null ? "" : o.optString(key, "");
    }

    private static void moveAside(Context context, int id) {
        Entry old = entries.remove(id);
        // Nothing typed on it, or read and swiped away.
        if (old == null || old.text == null || (!old.sending && !isThere(context, old))) return;
        old.id = freeAside(context, id);
        entries.put(old.id, old);
        post(context, old);
    }

    /** Where a reply goes that has to make place: never over another one that still shows what was typed. */
    private static int freeAside(Context context, int id) {
        for (int i = 1; i < MAX_ASIDE; i++) {
            Entry e = entries.get(id + i * ASIDE);
            if (e == null || (!e.sending && (e.text == null || !isThere(context, e)))) return id + i * ASIDE;
        }
        return id + MAX_ASIDE * ASIDE;
    }

    /** Removes it, with the replies that moved aside from it (a forgotten computer); a result that still comes shows nothing. */
    static synchronized void cancel(Context context, int id) {
        for (int i = 0; i <= MAX_ASIDE; i++) {
            int at = id + i * ASIDE;
            if (entries.remove(at) != null || i == 0) NotificationManagerCompat.from(context).cancel(at);
        }
    }

    // ---------- A reply (NotificationActionReceiver) ----------

    static void replied(Context context, Uri data, String text) {
        int id;
        try {
            id = Integer.parseInt(param(data, "n"));
        } catch (NumberFormatException e) {
            return;
        }
        KeepAlivePlugin plugin = KeepAlivePlugin.live();
        String token = UUID.randomUUID().toString();
        JSObject event = new JSObject();
        synchronized (TaskAction.class) {
            if (!entries.containsKey(id)) restore(context);
            Entry e = entries.get(id);
            if (e == null || !e.isAbout(data)) {
                // Posted before the app was last started, or a newer one took its id while the owner was typing: that one stays.
                int at = e == null ? id : freeAside(context, id);
                e = new Entry(at, param(data, "c"), param(data, "p"), param(data, "t"), "Not sent", "Your request was empty.");
                e.canReply = true;
                entries.put(at, e);
            } else if (!e.canReply) {
                // Its reply is on its way or done already: never a second time.
                return;
            }
            if (text == null || text.trim().isEmpty()) {
                // Nothing to send; showing it again ends Android's "sending" spinner on the reply box.
                post(context, e);
                return;
            }
            e.text = text.trim();
            e.token = token;
            if (plugin == null || !ConnectionService.isRunning()) {
                e.canReply = false;
                e.title = "Not sent";
                e.body = plugin == null ? "Android closed the app. Open it and send this there." : "Stay connected in the background is off. Open the app and send this there.";
                post(context, e);
                return;
            }
            e.sending = true;
            e.canReply = false;
            e.title = "Sending…";
            e.body = "";
            post(context, e);
            main.postDelayed(() -> timedOut(context, token), REPLY_TIMEOUT_MS);
            event.put("kind", "reply");
            event.put("token", token);
            event.put("computerId", e.computerId);
            event.put("projectPath", e.projectPath);
            event.put("taskId", e.taskId);
            event.put("text", e.text);
            event.put("at", System.currentTimeMillis());
        }
        plugin.sendTaskAction(event, () -> done(context, token, false, false, "Not sent", "The app isn't ready yet. Open it and send this there."));
    }

    /**
     * How a reply went (KeepAlive.replyDone). It can come again for the same reply: one that wasn't sure may turn out.
     * `retry`: it surely did nothing, so Reply is offered again.
     */
    static synchronized void done(Context context, String token, boolean ok, boolean retry, String title, String body) {
        Entry e = null;
        for (Entry x : entries.values()) if (token.equals(x.token)) e = x;
        if (e == null) return;
        boolean there = isThere(context, e);
        boolean wasSending = e.sending;
        e.sending = false;
        e.canReply = !ok && retry;
        e.title = title;
        // "Started" says what: it isn't sent back here, as Capacitor logs such calls in a test build.
        e.body = ok && body.isEmpty() && e.text != null ? clip(e.text) : body;
        e.success = ok;
        if (ok) {
            // Kept without the text, so this notification's Reply never counts again.
            e.text = null;
            e.token = null;
            if (there) post(context, e);
            // Swiped away: it stays away.
            else NotificationManagerCompat.from(context).cancel(e.id);
        } else if (there || wasSending) {
            // Also when it was swiped away while sending: the owner must not think it was sent, nor lose what they typed.
            // Once they saw how it went, swiping it away is for good.
            post(context, e);
        }
    }

    private static String clip(String text) {
        return text.length() <= SHOWN_CHARS ? text : text.substring(0, SHOWN_CHARS - 1) + "…";
    }

    private static synchronized void timedOut(Context context, String token) {
        for (Entry e : entries.values()) {
            if (!token.equals(e.token) || !e.sending) continue;
            done(context, token, false, false, "Not sure it arrived", "No answer from the app yet. Open it to check.");
            return;
        }
    }

    /** The app's web part is going away (KeepAlivePlugin.handleOnDestroy): nobody will say how a reply went. */
    static synchronized void appClosed(Context context) {
        for (Entry e : new ArrayList<>(entries.values())) {
            if (e.sending) done(context, e.token, false, false, "Not sure it arrived", "The app was closed while sending. Open it to check.");
        }
    }

    /** The app starts (KeepAlivePlugin.load): see restore. */
    static synchronized void afterRestart(Context context) {
        restore(context);
    }

    /**
     * Takes over the replies that still show from a run of the app that Android ended, so nothing writes over what was
     * typed. They stay as they are, with their Reply button if they had one: it was only there because nothing had been
     * sent, and pressing it says so if it can't be sent now either. Only a "Sending…" changes: nobody knows how it went.
     */
    private static void restore(Context context) {
        try {
            for (StatusBarNotification n : context.getSystemService(NotificationManager.class).getActiveNotifications()) {
                Bundle x = n.getNotification().extras;
                String text = x == null ? null : x.getString(EXTRA_TEXT);
                if (text == null || RUN.equals(x.getString(EXTRA_RUN)) || entries.containsKey(n.getId())) continue;
                Entry e = new Entry(n.getId(), x.getString(EXTRA_COMPUTER, ""), x.getString(EXTRA_PROJECT, ""), x.getString(EXTRA_TASK, ""), x.getString(EXTRA_TITLE, ""), x.getString(EXTRA_BODY, ""));
                e.text = text;
                e.canReply = x.getBoolean(EXTRA_CAN_REPLY);
                entries.put(e.id, e);
                if (!x.getBoolean(EXTRA_SENDING)) continue;
                e.canReply = false;
                e.title = "Not sure it arrived";
                e.body = "The app was closed while sending. Open it to check.";
                post(context, e);
            }
        } catch (RuntimeException e) {
            // They stay as they are, with the text on them.
        }
    }

    /** The background connection stopped: Reply must not stay on what is still there. Never brings one back. */
    static synchronized void backgroundStopped(Context context) {
        for (Entry e : entries.values()) {
            if (!e.canReply) continue;
            e.canReply = false;
            if (isThere(context, e)) post(context, e);
        }
    }

    /** Whether the owner still sees it. When Android can't tell, it counts as seen. */
    private static boolean isThere(Context context, Entry e) {
        if (SystemClock.elapsedRealtime() - e.postedAt < JUST_POSTED_MS) return true;
        try {
            for (StatusBarNotification n : context.getSystemService(NotificationManager.class).getActiveNotifications()) {
                if (n.getId() == e.id) return true;
            }
            return false;
        } catch (RuntimeException x) {
            return true;
        }
    }

    /** Shows the entry as it is now, silently. */
    private static void post(Context context, Entry e) {
        String full = e.text == null ? e.body : e.body.isEmpty() ? e.text : e.body + "\n\n" + e.text;
        NotificationCompat.Builder n = new NotificationCompat.Builder(context, ConnectionService.CHANNEL_FINISHED)
            .setSmallIcon(R.drawable.ic_stat_rulz)
            .setColor(0xFFED000D)
            .setContentTitle(e.title)
            .setContentText(e.body.isEmpty() ? full : e.body)
            .setStyle(new NotificationCompat.BigTextStyle().bigText(full))
            .setContentIntent(ConnectionService.openApp(context, "project", e.computerId, e.id))
            // With typed text on it, opening the app must not take the only copy away: it goes when it is swiped away.
            .setAutoCancel(e.text == null)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setPriority(NotificationCompat.PRIORITY_DEFAULT)
            .setCategory(NotificationCompat.CATEGORY_STATUS);
        // The lock screen shows the title only, never what was typed ("Started" quotes it too).
        if (e.text != null || e.success) {
            Notification locked = new NotificationCompat.Builder(context, ConnectionService.CHANNEL_FINISHED)
                .setSmallIcon(R.drawable.ic_stat_rulz)
                .setColor(0xFFED000D)
                .setContentTitle(e.title)
                .build();
            n.setVisibility(NotificationCompat.VISIBILITY_PRIVATE).setPublicVersion(locked);
        }
        boolean reply = e.canReply && ConnectionService.isRunning();
        if (e.text != null) {
            Bundle x = new Bundle();
            x.putString(EXTRA_RUN, RUN);
            x.putString(EXTRA_TEXT, e.text);
            x.putString(EXTRA_TITLE, e.title);
            x.putString(EXTRA_BODY, e.body);
            x.putString(EXTRA_COMPUTER, e.computerId);
            x.putString(EXTRA_PROJECT, e.projectPath);
            x.putString(EXTRA_TASK, e.taskId);
            x.putBoolean(EXTRA_SENDING, e.sending);
            x.putBoolean(EXTRA_CAN_REPLY, e.canReply);
            n.addExtras(x);
        }
        if (e.success) n.setTimeoutAfter(SUCCESS_MS);
        if (reply) n.addAction(replyButton(context, e));
        e.postedAt = SystemClock.elapsedRealtime();
        try {
            NotificationManagerCompat.from(context).notify(e.id, n.build());
        } catch (SecurityException x) {
            // No permission to show notifications any more; nothing else can tell the owner.
        }
    }
}
