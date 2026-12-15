package com.rulz.writer.android;

import android.content.Intent;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

/**
 * Quick capture: text shared from another app (the Share sheet) is kept here until the web side asks for it.
 * MainActivity hands every new intent to offer(), also on a cold start, before the web side has loaded.
 */
@CapacitorPlugin(name = "Capture")
public class CapturePlugin extends Plugin {

    private static boolean pending;
    private static String pendingText = "";
    private static String pendingSubject = "";
    private static CapturePlugin instance;

    @Override
    public void load() {
        synchronized (CapturePlugin.class) {
            instance = this;
        }
    }

    @Override
    protected void handleOnDestroy() {
        synchronized (CapturePlugin.class) {
            if (instance == this) instance = null;
        }
        super.handleOnDestroy();
    }

    /** Keeps the shared text of a SEND intent (text/plain) and tells the web side, if it is running. Other intents are ignored. */
    static void offer(Intent intent) {
        if (intent == null || !Intent.ACTION_SEND.equals(intent.getAction())) return;
        String type = intent.getType();
        if (type == null || !type.startsWith("text/")) return;
        String text;
        String subject;
        try {
            CharSequence t = intent.getCharSequenceExtra(Intent.EXTRA_TEXT);
            CharSequence s = intent.getCharSequenceExtra(Intent.EXTRA_SUBJECT);
            text = t == null ? "" : t.toString();
            subject = s == null ? "" : s.toString();
        } catch (RuntimeException e) {
            return;
        }
        if (text.isEmpty() && subject.isEmpty()) return;
        CapturePlugin running;
        synchronized (CapturePlugin.class) {
            // A second share before the first was picked up is added under it, so neither is lost.
            if (pending) {
                pendingText = pendingText.isEmpty() ? text : pendingText + "\n\n" + text;
                if (pendingSubject.isEmpty()) pendingSubject = subject;
            } else {
                pendingText = text;
                pendingSubject = subject;
            }
            pending = true;
            running = instance;
        }
        // The same share must not be handled again if Android hands the activity the same intent later.
        intent.setAction(Intent.ACTION_MAIN);
        if (running != null) running.notifyListeners("share", new JSObject());
    }

    /** { pending, text, subject }: the shared text not handled yet. Asking clears it. */
    @PluginMethod
    public void getPending(PluginCall call) {
        JSObject result = new JSObject();
        synchronized (CapturePlugin.class) {
            result.put("pending", pending);
            result.put("text", pendingText);
            result.put("subject", pendingSubject);
            pending = false;
            pendingText = "";
            pendingSubject = "";
        }
        call.resolve(result);
    }
}
