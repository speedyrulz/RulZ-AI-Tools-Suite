package com.rulz.codingagent.android;

import android.app.Notification;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.service.notification.StatusBarNotification;
import androidx.core.app.NotificationCompat;
import androidx.core.app.NotificationManagerCompat;
import androidx.core.app.RemoteInput;
import com.getcapacitor.JSObject;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.UUID;

/**
 * The "waiting for you" notifications (a permission request, a question, a pause) and answering them from their
 * buttons. Every saved computer has its own (its id comes from the computer's slot, see isWaitingId), and each is
 * tracked on its own here. Every change to one of them goes through here, so exactly one side writes it: the app's
 * web part (notify/cancel from alerts.ts), or, while a button press on it is being answered, this class until the
 * web part reports back with actionDone (or the time runs out).
 *
 * A press is handed to the web part, which holds the connections to the computers: KeepAlivePlugin's
 * "notificationAction" event. If the web part is gone, the notification says so instead.
 */
final class WaitingNotification {

    /** The first computer's waiting notification. Same as WAITING_ID in src/lib/alerts.ts. */
    static final int WAITING_ID = 1;
    /** Each computer's notifications use their own block of ids (slot n: n * SLOT_SPAN + ...). Same as SLOT_SPAN in src/lib/alerts.ts. */
    private static final int SLOT_SPAN = 1000;
    /** An Allow press this soon after the notification appeared is ignored: a tap meant for something else. */
    static final long ALLOW_GUARD_MS = 1000;
    /** How long the web part gets to answer before the notification says it didn't. */
    static final long ANSWER_TIMEOUT_MS = 8000;
    /** Android may not list a notification yet this soon after it was posted. */
    private static final long JUST_POSTED_MS = 1500;
    static final String KEY_REPLY = "reply";
    static final String EVENT = "notificationAction";

    private static final String KIND_APPROVAL = "approval";
    private static final String KIND_QUESTION = "question";
    private static final String KIND_STUCK = "stuck";

    // Request codes of the buttons' PendingIntents (each also carries its computer, prompt and decision in its data URI).
    private static final int RC_ALLOW = 101;
    private static final int RC_DENY = 102;
    private static final int RC_REPLY = 103;
    private static final int RC_CONTINUE = 104;
    private static final int RC_STOP = 105;
    private static final int RC_OPEN_APPROVAL = 106;
    private static final int RC_OPEN_REPLY = 107;
    private static final int RC_OPEN_CONTINUE = 108;
    private static final int MAX_KEPT = 16;

    /** Whether an id is a computer's waiting notification. Same rule as isWaitingId in src/lib/alerts.ts. */
    static boolean isWaitingId(int id) {
        return id == WAITING_ID || (id > SLOT_SPAN && id % SLOT_SPAN == WAITING_ID);
    }

    /** What a waiting notification shows now. */
    private enum Showing { NONE, APP, BUTTONS, SENDING, FALLBACK }

    /** How a reminder went. SENDING: a press on it is being sent (ask again later). GONE: it no longer shows that prompt. */
    enum Reminded { SOUNDED, SENDING, GONE }

    /** A waiting notification with buttons, as the web part asked for it. */
    static final class Buttons {
        /** The notification's id (one per computer). */
        final int id;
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

        private Buttons(int id, String computerId, String projectPath, String promptId, String kind, boolean allowHere, String command, String title, String body) {
            this.id = id;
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
        static Buttons from(int id, JSObject o, String title, String body) {
            if (o == null || !isWaitingId(id)) return null;
            String computerId = o.getString("computerId", "");
            String projectPath = o.getString("projectPath", "");
            String promptId = o.getString("promptId", "");
            String kind = o.getString("kind", "");
            if (computerId.isEmpty() || projectPath.isEmpty() || promptId.isEmpty()) return null;
            if (!KIND_APPROVAL.equals(kind) && !KIND_QUESTION.equals(kind) && !KIND_STUCK.equals(kind)) return null;
            boolean allowHere = KIND_APPROVAL.equals(kind) && Boolean.TRUE.equals(o.getBoolean("allowHere", false));
            String command = allowHere ? o.getString("command", "") : "";
            return new Buttons(id, computerId, projectPath, promptId, kind, allowHere, command, title, body);
        }

        /** A waiting notification without buttons: only what it says and which prompt it is about. */
        static Buttons plain(int id, String computerId, String promptId, String title, String body) {
            return new Buttons(id, computerId, "", promptId, "", false, "", title, body);
        }
    }

    /** One computer's waiting notification. */
    private static final class Slot {
        final int id;
        Showing showing = Showing.NONE;
        /** BUTTONS: the prompt shown. */
        Buttons current;
        /** The prompt the notification is about, however it shows now (also after a press on it failed); null when not known. For remind. */
        Buttons about;
        /** SENDING, FALLBACK: the press it is about. */
        String showingToken;
        /** The computer it was last shown for: tapping it opens that computer. */
        String computerId = "";

        Slot(int id) {
            this.id = id;
        }
    }

    private static final class Press {
        final int id;
        final String promptId;
        boolean timedOut;
        Runnable timer;

        Press(int id, String promptId) {
            this.id = id;
            this.promptId = promptId;
        }
    }

    private static final Handler main = new Handler(Looper.getMainLooper());
    private static final HashMap<Integer, Slot> slots = new HashMap<>();
    /** When each prompt's notification was posted by the web part (SystemClock.elapsedRealtime), by "id/prompt". */
    private static final LinkedHashMap<String, Long> postedAt = new LinkedHashMap<>();
    private static final LinkedHashMap<String, Press> presses = new LinkedHashMap<>();

    private WaitingNotification() {}

    private static Slot slot(int id) {
        // Caller holds the lock.
        Slot s = slots.get(id);
        if (s == null) {
            s = new Slot(id);
            slots.put(id, s);
        }
        return s;
    }

    private static String postedKey(int id, String promptId) {
        return id + "/" + promptId;
    }

    // ---------- Writes from the web part (KeepAlivePlugin.notify / cancel) ----------

    /** The prompt of the press being sent now on this notification, or null. */
    private static String sendingPrompt(Slot s) {
        // Caller holds the lock.
        if (s.showing != Showing.SENDING || s.showingToken == null) return null;
        Press p = presses.get(s.showingToken);
        return p == null ? null : p.promptId;
    }

    /** Shows a prompt with its buttons. The prompt being sent from the notification is not shown again over "Sending". */
    static synchronized void show(Context context, Buttons b) {
        Slot s = slot(b.id);
        if (b.promptId.equals(sendingPrompt(s))) return;
        s.showingToken = null;
        s.computerId = b.computerId;
        s.about = b;
        // Checked here too, under this lock: the background connection may have just stopped (see backgroundStopped).
        if (!ConnectionService.isRunning()) {
            s.current = null;
            s.showing = Showing.APP;
            NotificationManagerCompat.from(context).notify(s.id, buildPlain(context, b, false));
            return;
        }
        markPosted(b);
        s.current = b;
        s.showing = Showing.BUTTONS;
        NotificationManagerCompat.from(context).notify(s.id, buildButtons(context, b, false));
    }

    /** Starts the time in which Allow and Keep going do nothing (ALLOW_GUARD_MS) again. Always before the post it is for. */
    private static void markPosted(Buttons b) {
        // Caller holds the lock.
        String key = postedKey(b.id, b.promptId);
        postedAt.remove(key);
        postedAt.put(key, SystemClock.elapsedRealtime());
        trim(postedAt);
    }

    /** Shows a waiting notification without buttons (tap to open, as before 0.18.0). `about`: what it says and its prompt. */
    static synchronized void showPlain(Context context, Buttons about, Notification n) {
        Slot s = slot(about.id);
        s.current = null;
        s.about = about.promptId.isEmpty() ? null : about;
        s.showing = Showing.APP;
        s.showingToken = null;
        s.computerId = about.computerId;
        NotificationManagerCompat.from(context).notify(about.id, n);
    }

    /**
     * Sounds the prompt's notification again. Only one that is still there: swiped away or tapped, it stays away.
     * With buttons it keeps them (while the background connection runs), and Allow waits its second again. The notice of
     * a press that failed becomes the plain notification: the question is still open, and only the app can answer it now.
     *
     * Posting the same id again sounds, vibrates and pops up again on every Android version, as long as the new one is
     * neither "only alert once" nor silent. Below Android 8, where there are no channels, it has to ask for the sound itself.
     */
    static synchronized Reminded remind(Context context, int id, String promptId) {
        Slot s = slots.get(id);
        if (s == null || s.about == null || !s.about.promptId.equals(promptId)) return Reminded.GONE;
        if (s.showing == Showing.SENDING) return Reminded.SENDING;
        if (s.showing == Showing.NONE || !listed(context, id)) return Reminded.GONE;
        boolean buttons = s.showing == Showing.BUTTONS && s.current != null && ConnectionService.isRunning();
        Notification n;
        if (buttons) {
            markPosted(s.current);
            n = buildButtons(context, s.current, false);
        } else {
            s.current = null;
            s.showing = Showing.APP;
            s.showingToken = null;
            n = buildPlain(context, s.about, false);
        }
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) n.defaults |= Notification.DEFAULT_ALL;
        NotificationManagerCompat.from(context).notify(id, n);
        return Reminded.SOUNDED;
    }

    /** Whether Android lists the notification now. When it can't tell: no (a reminder must never bring one back). */
    private static boolean listed(Context context, int id) {
        try {
            for (StatusBarNotification n : context.getSystemService(NotificationManager.class).getActiveNotifications()) {
                if (n.getId() == id) return true;
            }
        } catch (RuntimeException e) {
            // Counts as gone.
        }
        return false;
    }

    /**
     * Removes the notification, except while a press is being sent: it stays until actionDone (or the time runs
     * out). `force` (a forgotten computer): removed anyway, and a later actionDone or time-out for it does nothing.
     * Either way nothing is kept about it (a fresh entry is the same as NONE).
     */
    static synchronized void cancel(Context context, int id, boolean force) {
        Slot s = slots.get(id);
        if (s != null && s.showing == Showing.SENDING && !force) return;
        slots.remove(id);
        NotificationManagerCompat.from(context).cancel(id);
    }

    // ---------- A button press (NotificationActionReceiver) ----------

    static void press(Context context, Uri data, String text) {
        String computerId = param(data, "c");
        String projectPath = param(data, "p");
        String promptId = param(data, "id");
        String kind = param(data, "k");
        String decision = param(data, "d");
        // Buttons from before 0.23.0 don't say which notification they are on: the first computer's.
        int id = WAITING_ID;
        try {
            String n = param(data, "n");
            if (!n.isEmpty()) id = Integer.parseInt(n);
        } catch (NumberFormatException e) {
            id = WAITING_ID;
        }
        if (!isWaitingId(id)) id = WAITING_ID;
        KeepAlivePlugin plugin = KeepAlivePlugin.live();
        JSObject event;
        String token;
        synchronized (WaitingNotification.class) {
            Slot s = slot(id);
            if (s.computerId.isEmpty()) s.computerId = computerId;
            // First: is the press for the prompt shown with buttons now? An old press must never hide what is
            // shown (newer buttons, "Sending", or a notice about another press).
            if (s.current == null || !s.current.promptId.equals(promptId) || s.showing != Showing.BUTTONS) {
                // Nothing of ours is shown (as in a fresh process after Android closed the app, where the old
                // notification outlived it): say why the press did nothing. Otherwise ignore it: a plain
                // waiting notification (APP) may be a newer prompt, and must stay.
                if (s.showing == Showing.NONE) {
                    fallback(context, s, null, plugin == null ? "The app was closed by Android." : "Open the app to answer this one.");
                }
                return;
            }
            if (plugin == null) {
                fallback(context, s, null, "The app was closed by Android.");
                return;
            }
            if (!ConnectionService.isRunning()) {
                fallback(context, s, null, "Stay connected in the background is off.");
                return;
            }
            if ("allow".equals(decision)) {
                if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S || !s.current.allowHere) {
                    fallback(context, s, null, "Open the app to allow this one.");
                    return;
                }
            }
            // A tap meant for something else as it popped up (or sounded again) must not let the agent go on.
            Long at = "allow".equals(decision) || "continue".equals(decision) ? postedAt.get(postedKey(id, promptId)) : null;
            if (at != null && SystemClock.elapsedRealtime() - at < ALLOW_GUARD_MS) {
                reshow(context, s);
                return;
            }
            // Reply and Keep going need the phone unlocked, which Android can require only from Android 12; below
            // that their buttons open the app, so a press of either can't be one of ours.
            if (("reply".equals(decision) || "continue".equals(decision)) && Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
                fallback(context, s, null, "Open the app to answer this one.");
                return;
            }
            if ("reply".equals(decision) && (text == null || text.trim().isEmpty())) {
                // Nothing to send; showing it again also ends Android's "sending" spinner on the reply box.
                reshow(context, s);
                return;
            }
            token = UUID.randomUUID().toString();
            final String pressToken = token;
            Press p = new Press(id, promptId);
            p.timer = () -> timedOut(context, pressToken);
            presses.put(token, p);
            trimPresses();
            s.showing = Showing.SENDING;
            s.showingToken = token;
            notifySafely(context, s.id, buildNotice(context, s, "Sending your answer…", "RulZ Agent is sending it to your computer."));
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

    /**
     * The web part's answer to a press (KeepAlive.actionDone). `unknown`: the answer went out but wasn't confirmed
     * (the app switched computers meanwhile): said as such, not as a failure; the computer's next state settles it.
     */
    static synchronized void done(Context context, String token, boolean ok, String message, boolean unknown) {
        Press p = presses.remove(token);
        if (p == null) return;
        main.removeCallbacks(p.timer);
        // Gone (removed, or its computer forgotten while the press was sent): nothing to show the result on.
        Slot s = slots.get(p.id);
        if (s == null) return;
        boolean mine = token.equals(s.showingToken);
        String reason = message == null || message.trim().isEmpty() ? "Your computer didn't take the answer." : message;
        String title = unknown ? "Answer sent, not confirmed" : "Couldn't answer from here";
        if (!p.timedOut) {
            if (s.showing != Showing.SENDING || !mine) return;
            if (ok) cancelLocked(context, s);
            else fallback(context, s, token, title, reason);
        } else if (s.showing == Showing.FALLBACK && mine) {
            // A late result still counts: success removes the "no answer yet" notice, a failure puts its real reason there (silently).
            if (ok) cancelLocked(context, s);
            else fallback(context, s, token, title, reason);
        }
    }

    private static synchronized void timedOut(Context context, String token) {
        Press p = presses.get(token);
        if (p == null || p.timedOut) return;
        p.timedOut = true;
        Slot s = slots.get(p.id);
        if (s != null && s.showing == Showing.SENDING && token.equals(s.showingToken)) fallback(context, s, token, "No answer from the app yet.");
    }

    /** The app's web part is going away (KeepAlivePlugin.handleOnDestroy): a press it was answering won't be. */
    static synchronized void appClosed(Context context) {
        for (Press p : presses.values()) {
            main.removeCallbacks(p.timer);
            p.timedOut = true;
        }
        for (Slot s : slots.values()) {
            if (s.showing == Showing.SENDING) fallback(context, s, s.showingToken, "The app was closed by Android.");
        }
    }

    /**
     * The background connection stopped (Stay connected turned off, or Android stopped it): buttons must not stay.
     * A prompt shown with buttons is shown again silently without them (tap to open), unless it is gone already
     * (swiped away or tapped): then it must not come back.
     */
    static synchronized void backgroundStopped(Context context) {
        for (Iterator<Slot> it = slots.values().iterator(); it.hasNext(); ) {
            Slot s = it.next();
            if (s.showing != Showing.BUTTONS || s.current == null) continue;
            Buttons b = s.current;
            s.current = null;
            if (!stillShown(context, b)) {
                s.showing = Showing.NONE;
                it.remove();
                continue;
            }
            s.showing = Showing.APP;
            s.showingToken = null;
            notifySafely(context, s.id, buildPlain(context, b, true));
        }
    }

    /** Whether the owner still sees this prompt's notification. When Android can't tell, it counts as shown. */
    private static boolean stillShown(Context context, Buttons b) {
        // Posting takes a moment: one posted just now may not be listed yet, and its buttons must not stay.
        Long at = postedAt.get(postedKey(b.id, b.promptId));
        if (at != null && SystemClock.elapsedRealtime() - at < JUST_POSTED_MS) return true;
        try {
            for (StatusBarNotification n : context.getSystemService(NotificationManager.class).getActiveNotifications()) {
                if (n.getId() == b.id) return true;
            }
            return false;
        } catch (RuntimeException e) {
            return true;
        }
    }

    /** The prompt's notification without buttons: tap to open the app. */
    private static Notification buildPlain(Context context, Buttons b, boolean quiet) {
        NotificationCompat.Builder n = base(context, b.id, b.computerId, b.title, b.body)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setPublicVersion(publicVersion(context, b.title));
        if (quiet) n.setOnlyAlertOnce(true).setSilent(true);
        return n.build();
    }

    // ---------- Building ----------

    private static void reshow(Context context, Slot s) {
        // Caller holds the lock; showing stays BUTTONS, and the post time is kept (it guards Allow).
        if (s.current != null) notifySafely(context, s.id, buildButtons(context, s.current, true));
    }

    private static void fallback(Context context, Slot s, String token, String reason) {
        fallback(context, s, token, "Couldn't answer from here", reason);
    }

    private static void fallback(Context context, Slot s, String token, String title, String reason) {
        // Caller holds the lock.
        s.current = null;
        s.showing = Showing.FALLBACK;
        s.showingToken = token;
        notifySafely(context, s.id, buildNotice(context, s, title, reason));
    }

    private static void cancelLocked(Context context, Slot s) {
        // Nothing shown, nothing kept (its computer too): a fresh entry is the same as NONE.
        slots.remove(s.id);
        s.current = null;
        s.about = null;
        s.showing = Showing.NONE;
        s.showingToken = null;
        s.computerId = "";
        NotificationManagerCompat.from(context).cancel(s.id);
    }

    private static void notifySafely(Context context, int id, Notification n) {
        try {
            NotificationManagerCompat.from(context).notify(id, n);
        } catch (SecurityException e) {
            // No permission to show notifications any more; nothing else can tell the owner.
        }
    }

    private static NotificationCompat.Builder base(Context context, int id, String computerId, String title, String text) {
        return new NotificationCompat.Builder(context, ConnectionService.CHANNEL_WAITING)
            .setSmallIcon(R.drawable.ic_stat_rulz)
            .setColor(0xFFED000D)
            .setContentTitle(title)
            .setContentText(text)
            .setStyle(new NotificationCompat.BigTextStyle().bigText(text))
            .setContentIntent(ConnectionService.openApp(context, "project", computerId, id))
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
        NotificationCompat.Builder n = base(context, b.id, b.computerId, b.title, b.body)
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
                    n.addAction(new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Reply", ConnectionService.openApp(context, "question", b.computerId, RC_OPEN_REPLY)).build());
                }
                break;
            case KIND_STUCK:
                if (unlockable) {
                    PendingIntent pi = answerIntent(context, b, "continue", RC_CONTINUE, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
                    n.addAction(new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Keep going", pi).setAuthenticationRequired(true).build());
                } else {
                    n.addAction(new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Keep going", ConnectionService.openApp(context, "stuck", b.computerId, RC_OPEN_CONTINUE)).build());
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
        return new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, "Allow", ConnectionService.openApp(context, "approval", b.computerId, RC_OPEN_APPROVAL)).build();
    }

    private static NotificationCompat.Action action(Context context, Buttons b, String decision, String label, int requestCode) {
        PendingIntent pi = answerIntent(context, b, decision, requestCode, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        return new NotificationCompat.Action.Builder(R.drawable.ic_stat_rulz, label, pi).build();
    }

    /**
     * Intents that differ only in their extras are the same PendingIntent to Android, so each button's
     * notification, computer, project, prompt and decision go in its data URI.
     */
    private static PendingIntent answerIntent(Context context, Buttons b, String decision, int requestCode, int flags) {
        Uri data = new Uri.Builder()
            .scheme("rulzagent-action")
            .authority("answer")
            .appendQueryParameter("n", String.valueOf(b.id))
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

    private static NotificationCompat.Builder noticeBuilder(Context context, Slot s, String title, String text) {
        return base(context, s.id, s.computerId, title, text)
            .setPriority(NotificationCompat.PRIORITY_DEFAULT)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setPublicVersion(publicVersion(context, title));
    }

    private static Notification buildNotice(Context context, Slot s, String title, String text) {
        return noticeBuilder(context, s, title, text).build();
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
