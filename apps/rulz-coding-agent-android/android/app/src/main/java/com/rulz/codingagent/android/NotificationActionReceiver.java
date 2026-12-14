package com.rulz.codingagent.android;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.os.Bundle;
import androidx.core.app.RemoteInput;

/**
 * A button on the "waiting for you" notification was pressed (Allow, Don't allow, Reply, Keep going, Stop).
 * Not exported: only this app's own notification buttons reach it. The work is quick (hand the press to the
 * app's web part, or say why it can't be answered), so it runs here without goAsync().
 */
public class NotificationActionReceiver extends BroadcastReceiver {

    static final String ACTION = "com.rulz.codingagent.android.NOTIFICATION_ANSWER";

    @Override
    public void onReceive(Context context, Intent intent) {
        if (intent == null || !ACTION.equals(intent.getAction()) || intent.getData() == null) return;
        String text = null;
        Bundle results = RemoteInput.getResultsFromIntent(intent);
        if (results != null) {
            CharSequence reply = results.getCharSequence(WaitingNotification.KEY_REPLY);
            if (reply != null) text = reply.toString();
        }
        WaitingNotification.press(context.getApplicationContext(), intent.getData(), text);
    }
}
