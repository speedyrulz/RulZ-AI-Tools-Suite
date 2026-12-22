package com.rulz.codingagent.android;

import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {

    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(KeepAlivePlugin.class);
        registerPlugin(SharePlugin.class);
        // Before super.onCreate: the bridge reads the intent there (launch link, share).
        if (isReplay(getIntent(), savedInstanceState != null)) setIntent(new Intent(this, MainActivity.class).setAction(Intent.ACTION_MAIN));
        super.onCreate(savedInstanceState);
    }

    /**
     * Whether the intent is an old share or rulzagent: link handed over once more: Android restored the activity
     * (after closing the app in the background it uses the intent the app was first started with, and only the saved
     * state tells), or it was reopened from Recents. A new share or tap at that moment is not lost: it comes
     * separately, through onNewIntent.
     */
    static boolean isReplay(Intent intent, boolean restored) {
        if (intent == null) return false;
        if (!restored && (intent.getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) == 0) return false;
        String action = intent.getAction();
        if (Intent.ACTION_SEND.equals(action) || Intent.ACTION_SEND_MULTIPLE.equals(action)) return true;
        Uri data = intent.getData();
        return data != null && "rulzagent".equalsIgnoreCase(data.getScheme());
    }
}
