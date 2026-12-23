package com.rulz.writer.android;

import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Handler;
import android.os.Looper;
import android.os.Parcelable;
import android.widget.Toast;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.io.ByteArrayOutputStream;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;

/**
 * Quick capture: text shared from another app (the Share sheet) is kept here until the web side asks for it.
 * MainActivity hands every new intent to offer(), also on a cold start, before the web side has loaded.
 * Shares that arrive before the web side asks are kept one by one, oldest first: each becomes a note of its own.
 */
@CapacitorPlugin(name = "Capture")
public class CapturePlugin extends Plugin {

    /** The largest shared file that becomes a note, in bytes. */
    private static final int MAX_FILE_BYTES = 1024 * 1024;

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

    /**
     * Keeps the shared text of a SEND intent (text/plain) and tells the web side, if it is running. Other intents are
     * ignored. A shared text file comes without the text itself, only with its address: it is read in the background.
     */
    static void offer(Context context, Intent intent) {
        if (intent == null || !Intent.ACTION_SEND.equals(intent.getAction())) return;
        String type = intent.getType();
        if (type == null || !type.startsWith("text/")) return;
        String text;
        String subject;
        Uri file = null;
        try {
            CharSequence t = intent.getCharSequenceExtra(Intent.EXTRA_TEXT);
            CharSequence s = intent.getCharSequenceExtra(Intent.EXTRA_SUBJECT);
            text = t == null ? "" : t.toString();
            subject = s == null ? "" : s.toString();
            if (text.isEmpty()) {
                Parcelable stream = intent.getParcelableExtra(Intent.EXTRA_STREAM);
                if (stream instanceof Uri) file = (Uri) stream;
            }
        } catch (RuntimeException e) {
            return;
        }
        if (text.isEmpty() && subject.isEmpty() && file == null) return;
        // The same share must not be handled again if Android hands the activity the same intent later.
        intent.setAction(Intent.ACTION_MAIN);
        if (file == null) {
            keep(text, subject);
            return;
        }
        final Context app = context.getApplicationContext();
        final Uri from = file;
        new Thread(() -> {
            try {
                keep(readTextFile(app, from), subject);
            } catch (IOException | RuntimeException e) {
                // Also a file that may not be read (SecurityException).
                new Handler(Looper.getMainLooper()).post(() ->
                    Toast.makeText(app, "This file could not be read. A quick note takes a plain text file (UTF-8) of up to 1 MB.", Toast.LENGTH_LONG).show()
                );
            }
        }, "shared-file").start();
    }

    /** Puts one share behind the ones already waiting and tells the web side, if it is running. */
    private static void keep(String text, String subject) {
        CapturePlugin running;
        synchronized (CapturePlugin.class) {
            // A second share before the first was picked up waits behind it, as a share of its own.
            pending.addLast(new String[] { text, subject });
            running = instance;
        }
        if (running != null) running.notifyListeners("share", new JSObject());
    }

    /** The text of a shared file. Throws when it can't be read, is too large, is empty or is not UTF-8 text. */
    private static String readTextFile(Context app, Uri file) throws IOException {
        // Any app can send a share. Only another app's content is read: a file path, or this app's own provider, would
        // be opened with this app's rights instead of the sender's.
        String authority = file.getAuthority();
        if (!"content".equals(file.getScheme()) || authority == null) throw new FileNotFoundException();
        // Android also accepts "user@authority".
        String provider = authority.substring(authority.lastIndexOf('@') + 1);
        String own = app.getPackageName();
        if (provider.equals(own) || provider.startsWith(own + ".")) throw new FileNotFoundException();
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (InputStream in = app.getContentResolver().openInputStream(file)) {
            if (in == null) throw new FileNotFoundException();
            byte[] part = new byte[16 * 1024];
            for (int n = in.read(part); n != -1; n = in.read(part)) {
                if (bytes.size() + n > MAX_FILE_BYTES) throw new IOException("too large");
                bytes.write(part, 0, n);
            }
        }
        // A new decoder refuses what is not UTF-8, so another encoding is reported instead of becoming a garbled note.
        String text = StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(bytes.toByteArray())).toString();
        if (text.startsWith("\uFEFF")) text = text.substring(1);
        if (text.trim().isEmpty()) throw new IOException("empty");
        return text;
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
