package com.rulz.codingagent.android;

import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.PowerManager;
import android.provider.Settings;
import androidx.core.app.NotificationCompat;
import androidx.core.app.NotificationManagerCompat;
import androidx.core.content.ContextCompat;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

/**
 * The background connection (ConnectionService), the app's notifications, and the Android settings
 * pages they depend on. Notifications are posted here directly: they must work while the app is in
 * the background, where nothing may be asked of the owner first.
 */
@CapacitorPlugin(name = "KeepAlive")
public class KeepAlivePlugin extends Plugin {

    /** The live instance, while the app's web part (and so its connection to the computer) exists. */
    private static volatile KeepAlivePlugin live;

    static KeepAlivePlugin live() {
        return live;
    }

    @Override
    public void load() {
        live = this;
        ConnectionService.createChannels(getContext());
        // Android may have closed the app while the tile and the widget showed a task: correct them right away.
        ConnectionService.refreshSurfaces(getContext().getApplicationContext());
        TaskAction.afterRestart(getContext().getApplicationContext());
    }

    @Override
    protected void handleOnDestroy() {
        if (live == this) live = null;
        WaitingNotification.appClosed(getContext());
        TaskAction.appClosed(getContext());
        ConnectionService.setBusy(false);
        getContext().stopService(new Intent(getContext(), ConnectionService.class));
        super.handleOnDestroy();
    }

    /** Starts the background connection, showing the same as update. Only allowed while the app is on screen. */
    @PluginMethod
    public void start(PluginCall call) {
        // Kept there, not in the intent: an update that comes before the service runs is newer, and its Stop button must
        // never stand under an older text.
        ConnectionService.update(getContext(), call.getData());
        try {
            ContextCompat.startForegroundService(getContext(), new Intent(getContext(), ConnectionService.class));
            call.resolve();
        } catch (Exception e) {
            // Android doesn't allow starting it while the app is in the background; the app tries again when it's opened.
            call.reject("Couldn't stay connected in the background: " + e.getMessage());
        }
    }

    /** Changes what the ongoing notification says (see ConnectionService.update). Works in the background. */
    @PluginMethod
    public void update(PluginCall call) {
        boolean running = ConnectionService.update(getContext(), call.getData());
        JSObject result = new JSObject();
        result.put("running", running);
        call.resolve(result);
    }

    /** { busy }: a task is running on the computer. Works in the background. */
    @PluginMethod
    public void setBusy(PluginCall call) {
        ConnectionService.setBusy(Boolean.TRUE.equals(call.getBoolean("busy", false)));
        call.resolve();
    }

    @PluginMethod
    public void stop(PluginCall call) {
        getContext().stopService(new Intent(getContext(), ConnectionService.class));
        call.resolve();
    }

    /**
     * Hands a notification button press to the web part, which answers it and calls actionDone. Capacitor
     * changes a plugin's listeners on its plugin thread (addListener / removeListener calls run there), so the
     * listeners are read and notified there too, never from the receiver's main thread. If the web part isn't
     * listening, or anything fails, the press ends at once with WaitingNotification.NOT_READY.
     */
    void sendAction(Context context, String token, JSObject press) {
        send(WaitingNotification.EVENT, press, () -> WaitingNotification.done(context, token, false, WaitingNotification.NOT_READY, false));
    }

    /** The same for Stop on the ongoing notification and Reply on a finished one. `fail`: ends the press when it can't be handed over. */
    void sendTaskAction(JSObject press, Runnable fail) {
        send(TaskAction.EVENT, press, fail);
    }

    private void send(String event, JSObject press, Runnable fail) {
        try {
            getBridge().execute(() -> {
                try {
                    if (!hasListeners(event)) fail.run();
                    else notifyListeners(event, press);
                } catch (RuntimeException e) {
                    fail.run();
                }
            });
        } catch (RuntimeException e) {
            fail.run();
        }
    }

    /** { token, ok, message }: how answering a notification button press went. */
    @PluginMethod
    public void actionDone(PluginCall call) {
        WaitingNotification.done(getContext(), call.getString("token", ""), Boolean.TRUE.equals(call.getBoolean("ok", false)), call.getString("message", ""), Boolean.TRUE.equals(call.getBoolean("unknown", false)));
        call.resolve();
    }

    /** { token, ok, retry, title, message }: how a reply on a finished notification went; can come again for the same one. */
    @PluginMethod
    public void replyDone(PluginCall call) {
        TaskAction.done(getContext(), call.getString("token", ""), Boolean.TRUE.equals(call.getBoolean("ok", false)), Boolean.TRUE.equals(call.getBoolean("retry", false)), call.getString("title", ""), call.getString("message", ""));
        call.resolve();
    }

    /**
     * Shows a notification now: { id, channel: 'waiting' | 'finished', title, body, buttons?, reply?, computerId?,
     * promptId? }. `buttons` (a computer's waiting notification only, see WaitingNotification.isWaitingId) adds answer
     * buttons, and `reply` (a finished task's, see TaskAction.show) adds Reply, both while the background connection runs.
     * `computerId`: tapping the notification opens the app on that computer. `promptId`: the prompt a waiting
     * notification is about, so remind can tell it is still the same one.
     */
    @PluginMethod
    public void notify(PluginCall call) {
        String problem = notificationProblem(call.getString("channel", ConnectionService.CHANNEL_FINISHED));
        if (problem != null) {
            call.reject(problem);
            return;
        }
        int id = call.getInt("id", 0);
        String channel = call.getString("channel", ConnectionService.CHANNEL_FINISHED);
        boolean waiting = ConnectionService.CHANNEL_WAITING.equals(channel);
        String body = call.getString("body", "");
        // The computer the notification is about: tapping it opens that one.
        String computerId = call.getString("computerId", "");
        NotificationCompat.Builder b = new NotificationCompat.Builder(getContext(), channel)
            .setSmallIcon(R.drawable.ic_stat_rulz)
            .setColor(0xFFED000D)
            .setContentTitle(call.getString("title", ""))
            .setContentText(body)
            .setStyle(new NotificationCompat.BigTextStyle().bigText(body))
            .setContentIntent(ConnectionService.openApp(getContext(), "project", computerId, id))
            .setAutoCancel(true)
            .setPriority(waiting ? NotificationCompat.PRIORITY_HIGH : NotificationCompat.PRIORITY_DEFAULT)
            .setCategory(waiting ? NotificationCompat.CATEGORY_REMINDER : NotificationCompat.CATEGORY_STATUS);
        try {
            if (waiting && WaitingNotification.isWaitingId(id)) {
                WaitingNotification.Buttons buttons = WaitingNotification.Buttons.from(id, call.getObject("buttons"), call.getString("title", ""), body);
                if (buttons != null && ConnectionService.isRunning()) WaitingNotification.show(getContext(), buttons);
                else WaitingNotification.showPlain(getContext(), WaitingNotification.Buttons.plain(id, computerId, call.getString("promptId", ""), call.getString("title", ""), body), b.build());
            } else {
                TaskAction.show(getContext(), id, call.getObject("reply"), call.getString("title", ""), body, b);
            }
            call.resolve();
        } catch (SecurityException e) {
            call.reject("Android didn't allow the notification: " + e.getMessage());
        }
    }

    /**
     * { id, promptId }: sounds a waiting notification again, if it still shows that prompt. Resolves { sounded, sending };
     * `sending`: not now, a button press on it is being sent. Neither: it is gone, or can't show, and there is nothing to remind of.
     */
    @PluginMethod
    public void remind(PluginCall call) {
        WaitingNotification.Reminded r = WaitingNotification.Reminded.GONE;
        try {
            if (notificationProblem(ConnectionService.CHANNEL_WAITING) == null) {
                r = WaitingNotification.remind(getContext(), call.getInt("id", 0), call.getString("promptId", ""));
            }
        } catch (SecurityException e) {
            // No permission to show notifications any more.
        }
        JSObject result = new JSObject();
        result.put("sounded", r == WaitingNotification.Reminded.SOUNDED);
        result.put("sending", r == WaitingNotification.Reminded.SENDING);
        call.resolve(result);
    }

    /** { id } */
    @PluginMethod
    public void cancel(PluginCall call) {
        int id = call.getInt("id", 0);
        // force: a forgotten computer's notification goes even while a button press on it is being sent.
        if (WaitingNotification.isWaitingId(id)) WaitingNotification.cancel(getContext(), id, Boolean.TRUE.equals(call.getBoolean("force", false)));
        else TaskAction.cancel(getContext(), id);
        call.resolve();
    }

    /** { allowed, problem }: whether notifications can show at all, and if not, why. */
    @PluginMethod
    public void notificationStatus(PluginCall call) {
        String problem = notificationProblem(ConnectionService.CHANNEL_WAITING);
        if (problem == null) problem = notificationProblem(ConnectionService.CHANNEL_FINISHED);
        JSObject result = new JSObject();
        result.put("allowed", NotificationManagerCompat.from(getContext()).areNotificationsEnabled());
        result.put("problem", problem);
        call.resolve(result);
    }

    /** Why a notification on this channel wouldn't show, in plain words, or null. */
    private String notificationProblem(String channelId) {
        if (!NotificationManagerCompat.from(getContext()).areNotificationsEnabled()) {
            return "Notifications are turned off for RulZ Agent in Android's settings.";
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationChannel channel = getContext().getSystemService(NotificationManager.class).getNotificationChannel(channelId);
            if (channel != null && channel.getImportance() == NotificationManager.IMPORTANCE_NONE) {
                return "\"" + channel.getName() + "\" notifications are turned off in Android's settings.";
            }
        }
        return null;
    }

    /** Whether Android lets the app run without battery limits. */
    @PluginMethod
    public void batteryStatus(PluginCall call) {
        PowerManager pm = (PowerManager) getContext().getSystemService(android.content.Context.POWER_SERVICE);
        JSObject result = new JSObject();
        result.put("unrestricted", pm.isIgnoringBatteryOptimizations(getContext().getPackageName()));
        call.resolve(result);
    }

    @PluginMethod
    public void openBatterySettings(PluginCall call) {
        open(new Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS), call);
    }

    @PluginMethod
    public void openNotificationSettings(PluginCall call) {
        Intent intent;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            intent = new Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, getContext().getPackageName());
        } else {
            intent = new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:" + getContext().getPackageName()));
        }
        open(intent, call);
    }

    private void open(Intent intent, PluginCall call) {
        try {
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            getContext().startActivity(intent);
            call.resolve();
        } catch (Exception e) {
            call.reject("Couldn't open Android settings: " + e.getMessage());
        }
    }
}
