package com.rulz.codingagent.android;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.os.Bundle;
import androidx.core.app.RemoteInput;

/**
 * A button on the "waiting for you" notification was pressed (Allow, Don't allow, Reply, Keep going, Stop), Stop on the
 * ongoing one, or Reply on a finished task's.
 * Not exported: only this app's own notification buttons reach it. The work is quick (hand the press to the
 * app's web part, or say why it can't be answered), so it runs here without goAsync().
 */
public class NotificationActionReceiver extends BroadcastReceiver {

    static final String ACTION = "com.rulz.codingagent.android.NOTIFICATION_ANSWER";

    @Override
    public void onReceive(Context context, Intent intent) {
        if (intent == null || intent.getAction() == null || intent.getData() == null) return;
        Context app = context.getApplicationContext();
        switch (intent.getAction()) {
            case ACTION:
                WaitingNotification.press(app, intent.getData(), typed(intent, WaitingNotification.KEY_REPLY));
                break;
            case TaskAction.ACTION_STOP:
                ConnectionService.stopPressed(app, intent.getData());
                break;
            case TaskAction.ACTION_REPLY:
                TaskAction.replied(app, intent.getData(), typed(intent, TaskAction.KEY_TEXT));
                break;
            default:
                break;
        }
    }

    /** What the owner typed into the notification, or null. */
    private static String typed(Intent intent, String key) {
        Bundle results = RemoteInput.getResultsFromIntent(intent);
        CharSequence reply = results == null ? null : results.getCharSequence(key);
        return reply == null ? null : reply.toString();
    }
}
