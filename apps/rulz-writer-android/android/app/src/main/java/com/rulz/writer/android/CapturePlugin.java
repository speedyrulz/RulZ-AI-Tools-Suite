package com.rulz.writer.android;

import android.content.Intent;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.util.ArrayDeque;

/**
 * Quick capture: text shared from another app (the Share sheet) is kept here until the web side asks for it.
 * MainActivity hands every new intent to offer(), also on a cold start, before the web side has loaded.
 * Shares that arrive before the web side asks are kept one by one, oldest first: each becomes a note of its own.
 */
@CapacitorPlugin(name = "Capture")
public class CapturePlugin extends Plugin {

    /** The shares not handed to the web side yet, oldest first: { text, subject }. */
    private static final ArrayDeque<String[]> pending = new ArrayDeque<>();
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
            // A second share before the first was picked up waits behind it, as a share of its own.
            pending.addLast(new String[] { text, subject });
            running = instance;
        }
        // The same share must not be handled again if Android hands the activity the same intent later.
        intent.setAction(Intent.ACTION_MAIN);
        if (running != null) running.notifyListeners("share", new JSObject());
    }

    /** { pending, items: [{ text, subject }] }: every share not handled yet, oldest first. Asking clears them. */
    @PluginMethod
    public void getPending(PluginCall call) {
        JSArray items = new JSArray();
        synchronized (CapturePlugin.class) {
            while (!pending.isEmpty()) {
                String[] share = pending.pollFirst();
                JSObject item = new JSObject();
                item.put("text", share[0]);
                item.put("subject", share[1]);
                items.put(item);
            }
        }
        JSObject result = new JSObject();
        result.put("pending", items.length() > 0);
        result.put("items", items);
        call.resolve(result);
    }
}
