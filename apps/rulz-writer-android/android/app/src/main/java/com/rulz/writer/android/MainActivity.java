package com.rulz.writer.android;

import android.content.Intent;
import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {

    /** Android handed the activity back after the app was closed in the background: its first intent was handled already. */
    private boolean restored;

    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(KeepAlivePlugin.class);
        registerPlugin(CapturePlugin.class);
        registerPlugin(TtsPlugin.class);
        restored = savedInstanceState != null;
        super.onCreate(savedInstanceState);
    }

    /**
     * Text shared into the app, while it is running (the activity is singleTask) and also when it is started by the
     * share: Capacitor's onCreate passes the starting intent through here.
     */
    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        if (restored) {
            restored = false;
            return;
        }
        CapturePlugin.offer(intent);
    }
}
