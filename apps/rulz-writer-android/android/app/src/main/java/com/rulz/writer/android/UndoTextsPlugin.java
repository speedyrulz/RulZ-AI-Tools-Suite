package com.rulz.writer.android;

import android.system.ErrnoException;
import android.system.Os;
import android.system.OsConstants;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.io.File;
import java.io.FileDescriptor;
import java.io.IOException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Keeps the texts that Undo of a "Replace all" puts back (src/lib/undoTexts.ts), a file each in files/undo-texts/. The app's
 * settings (Preferences) are one file that Android writes whole on every change; there, a whole book of these texts was
 * written again with every unsent change of the text. Android never clears this folder by itself: it goes only with the app or
 * with its data, like the settings.
 */
@CapacitorPlugin(name = "UndoTexts")
public class UndoTextsPlugin extends Plugin {

    private interface Work {
        JSObject run(TextFiles files) throws IOException;
    }

    /** One at a time, in the order they were asked for, and off the thread that all plugins share. */
    private final ExecutorService worker = Executors.newSingleThreadExecutor();

    /** { name, text }: resolves once the text is on the storage and was read back. */
    @PluginMethod
    public void put(PluginCall call) {
        final String name = call.getString("name");
        final String text = call.getString("text");
        run(call, (files) -> {
            if (text == null) throw new IOException("There is no text to keep.");
            files.put(name, text);
            return new JSObject();
        });
    }

    /** { name }: gives { text }, without `text` when there is none of that name. */
    @PluginMethod
    public void get(PluginCall call) {
        final String name = call.getString("name");
        run(call, (files) -> {
            JSObject found = new JSObject();
            String text = files.get(name);
            if (text != null) found.put("text", text);
            return found;
        });
    }

    /** Gives { names } of all texts that are kept. */
    @PluginMethod
    public void names(PluginCall call) {
        run(call, (files) -> new JSObject().put("names", new JSArray(files.names())));
    }

    /** { name }: forgets the text. */
    @PluginMethod
    public void remove(PluginCall call) {
        final String name = call.getString("name");
        run(call, (files) -> {
            files.remove(name);
            return new JSObject();
        });
    }

    private void run(PluginCall call, Work work) {
        try {
            final TextFiles files = new TextFiles(new File(getContext().getFilesDir(), "undo-texts"), UndoTextsPlugin::syncFolder);
            worker.execute(() -> {
                try {
                    call.resolve(work.run(files));
                } catch (Throwable e) {
                    // Also when memory runs out: a call without an answer would hold up the replace.
                    call.reject("The texts to undo with could not be reached: " + e.getMessage());
                }
            });
        } catch (RuntimeException e) {
            call.reject("The texts to undo with could not be reached: " + e.getMessage());
        }
    }

    private static void syncFolder(File folder) throws IOException {
        try {
            FileDescriptor fd = Os.open(folder.getPath(), OsConstants.O_RDONLY, 0);
            try {
                Os.fsync(fd);
            } finally {
                Os.close(fd);
            }
        } catch (ErrnoException e) {
            throw new IOException(e.getMessage(), e);
        }
    }

    @Override
    protected void handleOnDestroy() {
        // What was asked for is still done.
        worker.shutdown();
        super.handleOnDestroy();
    }
}
