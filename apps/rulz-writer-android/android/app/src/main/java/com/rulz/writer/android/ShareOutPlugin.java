package com.rulz.writer.android;

import android.app.Activity;
import android.content.ClipData;
import android.content.ComponentName;
import android.content.Intent;
import android.net.Uri;
import androidx.core.content.FileProvider;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;

/**
 * Hands a text or a file to another app through Android's share sheet. A file is written to cache/exports/ and lent out
 * by the app's FileProvider, which serves that folder only (res/xml/file_paths.xml). A call resolves once the share sheet
 * is open, which says nothing about whether anything was sent.
 */
@CapacitorPlugin(name = "ShareOut")
public class ShareOutPlugin extends Plugin {

    /** An exported file is kept this long, for an app that reads it late; the next export after that removes it. */
    private static final long KEEP_MS = 24L * 60 * 60 * 1000;

    /** { title, name, mime, text }: writes the text as a UTF-8 file of that name and shares the file. */
    @PluginMethod
    public void shareFile(PluginCall call) {
        final String title = call.getString("title", "");
        final String name = call.getString("name", "");
        final String mime = call.getString("mime", "text/plain");
        final String text = call.getString("text");
        if (text == null || name.isEmpty() || name.startsWith(".") || name.indexOf('/') >= 0 || name.indexOf('\\') >= 0 || name.indexOf('\0') >= 0) {
            call.reject("The file to share has no usable name or no text.");
            return;
        }
        new Thread(() -> {
            final Uri uri;
            try {
                File exports = new File(getContext().getCacheDir(), "exports");
                removeOld(exports);
                // A folder of its own for each export, so a file still being read is never written over.
                File folder = new File(exports, Long.toString(System.currentTimeMillis()));
                if (!folder.isDirectory() && !folder.mkdirs()) throw new IOException("The folder could not be made.");
                File file = new File(folder, name);
                try (OutputStream out = new FileOutputStream(file)) {
                    out.write(text.getBytes(StandardCharsets.UTF_8));
                }
                uri = FileProvider.getUriForFile(getContext(), getContext().getPackageName() + ".fileprovider", file);
            } catch (IOException | RuntimeException e) {
                call.reject("The file could not be written: " + e.getMessage());
                return;
            }
            Intent send = new Intent(Intent.ACTION_SEND);
            send.setType(mime);
            send.putExtra(Intent.EXTRA_STREAM, uri);
            send.putExtra(Intent.EXTRA_SUBJECT, title);
            // The ClipData carries the permission to read the file to the app that is chosen, and to the sheet's preview.
            send.setClipData(ClipData.newRawUri(name, uri));
            send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            open(call, send, title, true);
        }, "share-out").start();
    }

    /** { title, text }: shares the text itself. */
    @PluginMethod
    public void shareText(PluginCall call) {
        String title = call.getString("title", "");
        String text = call.getString("text");
        if (text == null) {
            call.reject("There is no text to share.");
            return;
        }
        Intent send = new Intent(Intent.ACTION_SEND);
        send.setType("text/plain");
        send.putExtra(Intent.EXTRA_TEXT, text);
        send.putExtra(Intent.EXTRA_SUBJECT, title);
        open(call, send, title, false);
    }

    /** Opens the share sheet from the activity. `file`: this app is left out, since it can't take back its own file. */
    private void open(PluginCall call, Intent send, String title, boolean file) {
        final Activity activity = getActivity();
        if (activity == null) {
            call.reject("The share sheet could not be opened.");
            return;
        }
        activity.runOnUiThread(() -> {
            try {
                Intent chooser = Intent.createChooser(send, title);
                if (file) {
                    chooser.putExtra(Intent.EXTRA_EXCLUDE_COMPONENTS, new ComponentName[] { new ComponentName(activity, MainActivity.class) });
                }
                activity.startActivity(chooser);
                call.resolve();
            } catch (RuntimeException e) {
                call.reject("The share sheet could not be opened: " + e.getMessage());
            }
        });
    }

    /** Removes the exports older than a day. */
    private static void removeOld(File exports) {
        File[] folders = exports.listFiles();
        if (folders == null) return;
        long before = System.currentTimeMillis() - KEEP_MS;
        for (File folder : folders) {
            if (folder.lastModified() >= before) continue;
            File[] files = folder.listFiles();
            if (files != null) {
                for (File f : files) f.delete();
            }
            folder.delete();
        }
    }
}
