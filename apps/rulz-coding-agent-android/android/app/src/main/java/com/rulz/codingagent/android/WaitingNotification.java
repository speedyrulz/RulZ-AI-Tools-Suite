package com.rulz.codingagent.android;

import android.app.Notification;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import androidx.core.app.NotificationCompat;
import androidx.core.app.NotificationManagerCompat;
import androidx.core.app.RemoteInput;
import com.getcapacitor.JSObject;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.UUID;

/**
 * The "waiting for you" notification (a permission request, a question, a pause) and answering it from its
 * buttons. Every change to that notification goes through here, so exactly one side writes it: the app's
 * web part (notify/cancel from alerts.ts), or, while a button press is being answered, this class until the
 * web part reports back with actionDone (or the time runs out).
 *
 * A press is handed to the web part, which holds the connection to the computer: KeepAlivePlugin's
 * "notificationAction" event. If the web part is gone, the notification says so instead.
 */
final class WaitingNotification {

    /** Same as WAITING_ID in src/lib/alerts.ts. */
    static final int WAITING_ID = 1;
    /** An Allow press this soon after the notification appeared is ignored: a tap meant for something else. */
    static final long ALLOW_GUARD_MS = 1000;
    /** How long the web part gets to answer before the notification says it didn't. */
    static final long ANSWER_TIMEOUT_MS = 8000;
    static final String KEY_REPLY = "reply";
    static final String EVENT = "notificationAction";

    private static final String KIND_APPROVAL = "approval";
    private static final String KIND_QUESTION = "question";
    private static final String KIND_STUCK = "stuck";

    // Request codes of the buttons' PendingIntents (each also carries its prompt and decision in its data URI).
    private static final int RC_ALLOW = 101;
    private static final int RC_DENY = 102;
    private static final int RC_REPLY = 103;
    private static final int RC_CONTINUE = 104;
    private static final int RC_STOP = 105;
    private static final int RC_OPEN_APPROVAL = 106;
    private static final int RC_OPEN_REPLY = 107;
    private static final int RC_OPEN_CONTINUE = 108;
    private static final int MAX_KEPT = 16;

    /** What the notification shows now. */
    private enum Showing { NONE, APP, BUTTONS, SENDING, FALLBACK }

    /** A waiting notification with buttons, as the web part asked for it. */
    static final class Buttons {
        final String computerId;
        final String projectPath;
        final String promptId;
        final String kind;
        /** Approval: Allow acts from the notification (no risk warning, a short one-line command; checked in src/lib/notificationAnswer.ts). */
        final boolean allowHere;
        /** Approval with allowHere: the whole command Allow runs, shown in the collapsed (heads-up) row. Otherwise empty. */
        final String command;
        final String title;
        final String body;

        private Buttons(String computerId, String projectPath, String promptId, String kind, boolean allowHere, String command, String title, String body) {
            this.computerId = computerId;
            this.projectPath = projectPath;
            this.promptId = promptId;
            this.kind = kind;
            this.allowHere = allowHere;
            this.command = command;
            this.title = title;
            this.body = body;
        }

        /** From KeepAlive.notify's `buttons`, or null if anything is missing. */
        static Buttons from(JSObject o, String title, String body) {
            if (o == null) return null;
            String computerId = o.getString("computerId", "");
            String projectPath = o.getString("projectPath", "");
            String promptId = o.getString("promptId", "");
            String kind = o.getString("kind", "");
            if (computerId.isEmpty() || projectPath.isEmpty() || promptId.isEmpty()) return null;
            if (!KIND_APPROVAL.equals(kind) && !KIND_QUESTION.equals(kind) && !KIND_STUCK.equals(kind)) return null;
            boolean allowHere = KIND_APPROVAL.equals(kind) && Boolean.TRUE.equals(o.getBoolean("allowHere", false));
            String command = allowHere ? o.getString("command", "") : "";
            return new Buttons(computerId, projectPath, promptId, kind, allowHere, command, title, body);
        }
    }

    private static final class Press {
        final String promptId;
        boolean timedOut;
        Runnable timer;

        Press(String promptId) {
            this.promptId = promptId;
        }
    }

    private static final Handler main = new Handler(Looper.getMainLooper());
    private static Showing showing = Showing.NONE;
    /** BUTTONS: the prompt shown. */
    private static Buttons current;
    /** SENDING, FALLBACK: the press it is about. */
    private static String showingToken;
    /** When each prompt's notification was posted by the web part (SystemClock.elapsedRealtime). */
    private static final LinkedHashMap<String, Long> postedAt = new LinkedHashMap<>();
    private static final LinkedHashMap<String, Press> presses = new LinkedHashMap<>();

    private WaitingNotification() {}

    // ---------- Writes from the web part (KeepAlivePlugin.notify / cancel) ----------

    /** The prompt of the press being sent now, or null. */
    private static String sendingPrompt() {
        // Caller holds the lock.
        if (showing != Showing.SENDING || showingToken == null) return null;
        Press p = presses.get(showingToken);
        return p == null ? null : p.promptId;
    }

    /** Shows a prompt with its buttons. The prompt being sent from the notification is not shown again over "Sending". */
    static synchronized void show(Context context, Buttons b) {
        if (b.promptId.equals(sendingPrompt())) return;
        showingToken = null;
        // Checked here too, under this lock: the background connection may have just stopped (see backgroundStopped).
        if (!ConnectionService.isRunning()) {
            current = null;
            showing = Showing.APP;
            NotificationManagerCompat.from(context).notify(WAITING_ID, buildPlain(context, b, false));
            return;
        }
        postedAt.remove(b.promptId);
        postedAt.put(b.promptId, SystemClock.elapsedRealtime());
        trim(postedAt);
        current = b;
        showing = Showing.BUTTONS;
        NotificationManagerCompat.from(context).notify(WAITING_ID, buildButtons(context, b, false));
    }

    /** Shows a waiting notification without buttons (tap to open, as before 0.16.0). */
    static synchronized void showPlain(Context context, Notification n) {
        current = null;
        showing = Showing.APP;
        showingToken = null;
        NotificationManagerCompat.from(context).notify(WAITING_ID, n);
    }

    /** Removes the notification, except while a press is being sent: it stays until actionDone (or the time runs out). */
    static synchronized void cancel(Context context) {
        if (showing == Showing.SENDING) return;
        current = null;
        showing = Showing.NONE;
        showingToken = null;
        NotificationManagerCompat.from(context).cancel(WAITING_ID);
    }

    // ---------- A button press (NotificationActionReceiver) ----------

    static void press(Context context, Uri data, String text) {
        String computerId = param(data, "c");
        String projectPath = param(data, "p");
        String promptId = param(data, "id");
        String kind = param(data, "k");
        String decision = param(data, "d");
        KeepAlivePlugin plugin = KeepAlivePlugin.live();
        JSObject event;
        String token;
        synchronized (WaitingNotification.class) {
            // First: is the press for the prompt shown with buttons now? An old press must never hide what is
            // shown (newer buttons, "Sending", or a notice about another press).
            if (current == null || !current.promptId.equals(promptId) || showing != Showing.BUTTONS) {
                // Nothing of ours is shown (as in a fresh process after Android closed the app, where the old
                // notification outlived it): say why the press did nothing. Otherwise ignore it: a plain
                // waiting notification (APP) may be a newer prompt, and must stay.
                if (showing == Showing.NONE) {
                    fallback(context, null, plugin == null ? "The app was closed by Android." : "Open the app to answer this one.");
                }
                return;
            }
            if (plugin == null) {
                fallback(context, null, "The app was closed by Android.");
                return;
            }
            if (!ConnectionService.isRunning()) {
                fallback(context, null, "Stay connected in the background is off.");
                return;
            }
            if ("allow".equals(decision)) {
                if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S || !current.allowHere) {
                    fallback(context, null, "Open the app to allow this one.");
                    return;
                }
                Long at = postedAt.get(promptId);
                if (at != null && SystemClock.elapsedRealtime() - at < ALLOW_GUARD_MS) {
                    reshow(context);
                    return;
                }
            }
            // Reply and Keep going need the phone unlocked, which Android can require only from Android 12; below
            // that their buttons open the app, so a press of either can't be one of ours.
            if (("reply".equals(decision) || "continue".equals(decision)) && Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
                fallback(context, null, "Open the app to answer this one.");
                return;
            }
            if ("reply".equals(decision) && (text == null || text.trim().isEmpty())) {
                // Nothing to send; showing it again also ends Android's "sending" spinner on the reply box.
                reshow(context);
                return;
            }
            token = UUID.randomUUID().toString();
            final String pressToken = token;
            Press p = new Press(promptId);
            p.timer = () -> timedOut(context, pressToken);
            presses.put(token, p);
            trimPresses();
            showing = Showing.SENDING;
            showingToken = token;
            notifySafely(context, buildNotice(context, "Sending your answer\u2026", "RulZ Agent is sending it to your computer."));
            main.postDelayed(p.timer, ANSWER_TIMEOUT_MS);
            event = new JSObject();
            event.put("token", token);
            event.put("computerId", computerId);
            event.put("projectPath", projectPath);
            event.put("promptId", promptId);
            event.put("kind", kind);
            event.put("decision", decision);
            event.put("text", text == null ? "" : text);
        }
        // On the plugin thread (see KeepAlivePlugin.sendAction); a failure there ends the press with NOT_READY.
        plugin.sendAction(context, token, event);
    }

    static final String NOT_READY = "The app isn't ready to answer yet.";

    // ---------- How it went ----------

    /** The web part's answer to a press (KeepAlive.actionDone). */
    static synchronized void done(Context context, String token, boolean ok, String message) {
        Press p = presses.remove(token);
        if (p == null) return;
        main.removeCallbacks(p.timer);
        boolean mine = token.equals(showingToken);
        String reason = message == null || message.trim().isEmpty() ? "Your computer didn't take the answer." : message;
        if (!p.timedOut) {
            if (showing != Showing.SENDING || !mine) return;
            if (ok) cancelLocked(context);
            else fallback(context, token, reason);
        } else if (showing == Showing.FALLBACK && mine) {
            // A late result still counts: success removes the "no answer yet" notice, a failure puts its real reason there (silently).
            if (ok) cancelLocked(context);
            else fallback(context, token, reason);
        }
    }

    private static synchronized void timedOut(Context context, String token) {
        Press p = presses.get(token);
        if (p == null || p.timedOut) return;
        p.timedOut = true;
        if (showing == Showing.SENDING && token.equals(showingToken)) fallback(context, token, "No answer from the app yet.");
    }

    /** The app's web part is going away (KeepAlivePlugin.handleOnDestroy): a press it was answering won't be. */
    static synchronized void appClosed(Context context) {
        for (Press p : presses.values()) {
            main.removeCallbacks(p.timer);
            p.timedOut = true;
        }
        if (showing == Showing.SENDING) fallback(context, showingToken, "The app was closed by Android.");
    }

    /**
     * The background connection stopped (Stay connected turned off, or Android stopped it): buttons must not stay.
     * A prompt shown with buttons is shown again silently without them (tap to open).
     */
    static synchronized void backgroundStopped(Context context) {
        if (showing != Showing.BUTTONS || current == null) return;
        Buttons b = current;
        current = null;
        showing = Showing.APP;
        showingToken = null;
        notifySafely(context, buildPlain(context, b, true));
    }

    /** The prompt's notification without buttons: tap to open the app. */
    private static Notification buildPlain(Context context, Buttons b, boolean quiet) {
        NotificationCompat.Builder n = base(context, b.title, b.body)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setPublicVersion(publicVersion(context, b.title));
        if (quiet) n.setOnlyAlertOnce(true).setSilent(true);
        return n.build();
    }

    // ---------- Building ----------

    private static void reshow(Context context) {
        // Caller holds the lock; showing stays BUTTONS, and the post time is kept (it guards Allow).
        if (current != null) notifySafely(context, buildButtons(context, current, true));
    }

    private static void fallback(Context context, String token, String reason) {
        // Caller holds the lock.
        current = null;
        showing = Showing.FALLBACK;
        showingToken = token;
        notifySafely(context, buildNotice(context, "Couldn't answer from here", reason));
    }

    private static void cancelLocked(Context context) {
        current = null;
        showing = Showing.NONE;
        showingToken = null;
        NotificationManagerCompat.from(context).cancel(WAITING_ID);
    }

    private static void notifySafely(Context context, Notification n) {
        try {
            NotificationManagerCompat.from(context).notify(WAITING_ID, n);
        } catch (SecurityException e) {
            // No permission to show notifications any more; nothing else can tell the owner.
        }
    }

    private static NotificationCompat.Builder base(Context context, String title, String text) {
        return new NotificationCompat.Builder(context, ConnectionService.CHANNEL_WAITING)
            .setSmallIcon(R.drawable.ic_stat_rulz)
            .setColor(0xFFED000D)
            .setContentTitle(title)
            .setContentText(text)
            .setStyle(new NotificationCompat.BigTextStyle().bigText(text))
            .setContentIntent(ConnectionService.openApp(context, "project", WAITING_ID))
            .setAutoCancel(true)
            .setCategory(NotificationCompat.CATEGORY_REMINDER)
            .setVisibility(NotificationCompat.VISIBILITY_PRIVATE);
    }

    /** What the lock screen shows: the title only, no command, question or buttons. */
    private static Notification publicVersion(Context context, String title) {
        return new NotificationCompat.Builder(context, ConnectionService.CHANNEL_WAITING)
            .setSmallIcon(R.drawable.ic_stat_rulz)
            .setColor(0xFFED000D)
            .setContentTitle(title)
            .build();
    }

    private static Notification buildButtons(Context context, Buttons b, boolean quiet) {
        NotificationCompat.Builder n = base(context, b.title, b.body)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setPublicVersion(publicVersion(context, b.title));
        // The collapsed (heads-up) row shows only the content text: while Allow acts from here, that is the
        // command it runs. The expanded text keeps the action, the risk and the command.
        if (allowActsHere(b) && !b.command.isEmpty()) n.setContentText(b.command);
        if (quiet) n.setOnlyAlertOnce(true).setSilent(true);
        boolean unlockable = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S;
        switch (b.kind) {
            case KIND_APPROVAL:
                n.addAction(allowAction(context, b));
                n.addAction(action(context, b, "deny", "Don't allow", RC_DENY));
                break;
            case KIND_QUESTION:
                if (unlockable) {
                    RemoteInput input = new RemoteInput.Builder(KEY_REPLY).setLabel("Your answer").build();
                    int flags = PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_MUTABLE;
                    n.addAction(new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Reply", answerIntent(context, b, "reply", RC_REPLY, flags))
                        .addRemoteInput(input)
                        .setAllowGeneratedReplies(false)
                        .setSemanticAction(NotificationCompat.Action.SEMANTIC_ACTION_REPLY)
                        .setAuthenticationRequired(true)
                        .build());
                } else {
                    // Android 7 to 11 can't ask for unlocking first: Reply opens the app instead.
                    n.addAction(new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Reply", ConnectionService.openApp(context, "question", RC_OPEN_REPLY)).build());
                }
                break;
            case KIND_STUCK:
                if (unlockable) {
                    PendingIntent pi = answerIntent(context, b, "continue", RC_CONTINUE, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
                    n.addAction(new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Keep going", pi).setAuthenticationRequired(true).build());
                } else {
                    n.addAction(new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Keep going", ConnectionService.openApp(context, "stuck", RC_OPEN_CONTINUE)).build());
                }
                n.addAction(action(context, b, "stop", "Stop", RC_STOP));
                break;
            default:
                break;
        }
        return n.build();
    }

    /** Allow acts from the notification (after unlocking) only on Android 12+ and for a short, plain command. */
    private static boolean allowActsHere(Buttons b) {
        return KIND_APPROVAL.equals(b.kind) && b.allowHere && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S;
    }

    /** Allow, acting from the notification when allowActsHere; otherwise it opens the app's approval sheet. */
    private static NotificationCompat.Action allowAction(Context context, Buttons b) {
        if (allowActsHere(b)) {
            PendingIntent pi = answerIntent(context, b, "allow", RC_ALLOW, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
            return new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Allow", pi)
                .setAuthenticationRequired(true)
                .build();
        }
        return new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Allow", ConnectionService.openApp(context, "approval", RC_OPEN_APPROVAL)).build();
    }

    private static NotificationCompat.Action action(Context context, Buttons b, String decision, String label, int requestCode) {
        PendingIntent pi = answerIntent(context, b, decision, requestCode, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        return new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, label, pi).build();
    }

    /**
     * Intents that differ only in their extras are the same PendingIntent to Android, so each button's
     * computer, project, prompt and decision go in its data URI.
     */
    private static PendingIntent answerIntent(Context context, Buttons b, String decision, int requestCode, int flags) {
        Uri data = new Uri.Builder()
            .scheme("rulzagent-action")
            .authority("answer")
            .appendQueryParameter("c", b.computerId)
            .appendQueryParameter("p", b.projectPath)
            .appendQueryParameter("id", b.promptId)
            .appendQueryParameter("k", b.kind)
            .appendQueryParameter("d", decision)
            .build();
        Intent intent = new Intent(context, NotificationActionReceiver.class)
            .setAction(NotificationActionReceiver.ACTION)
            .setData(data);
        return PendingIntent.getBroadcast(context, requestCode, intent, flags);
    }

    private static NotificationCompat.Builder noticeBuilder(Context context, String title, String text) {
        return base(context, title, text)
            .setPriority(NotificationCompat.PRIORITY_DEFAULT)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setPublicVersion(publicVersion(context, title));
    }

    private static Notification buildNotice(Context context, String title, String text) {
        return noticeBuilder(context, title, text).build();
    }

    private static String param(Uri data, String key) {
        String v = data == null ? null : data.getQueryParameter(key);
        return v == null ? "" : v;
    }

    private static void trim(LinkedHashMap<String, Long> map) {
        Iterator<String> it = map.keySet().iterator();
        while (map.size() > MAX_KEPT && it.hasNext()) {
            it.next();
            it.remove();
        }
    }

    private static void trimPresses() {
        Iterator<Press> it = presses.values().iterator();
        while (presses.size() > MAX_KEPT && it.hasNext()) {
            main.removeCallbacks(it.next().timer);
            it.remove();
        }
    }
}
