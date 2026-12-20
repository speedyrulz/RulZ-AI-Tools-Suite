package com.rulz.codingagent.android;

import android.content.ClipData;
import android.content.ContentResolver;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import android.util.Base64;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Share into the agent: a link or text, or PDFs, handed over by Android's share sheet (SEND / SEND_MULTIPLE).
 * Keeps the shared item until the web part takes it, and reads a shared PDF in pieces (readChunk) so a big file
 * is never held whole in memory or sent through the bridge in one call. Only content: addresses are accepted.
 */
@CapacitorPlugin(name = "Share")
public class SharePlugin extends Plugin {

    /** Marks an intent whose share was already taken (a restored or re-delivered intent must not share twice). */
    private static final String HANDLED = "com.rulz.codingagent.android.SHARE_HANDLED";
    private static final int MAX_FILES = 50;
    private static final int MAX_TEXT = 100_000;
    /** One bridge call never carries more than this many bytes of a file. */
    private static final int MAX_CHUNK = 1024 * 1024;
    /** Shared file addresses kept at once; the oldest are forgotten beyond this. */
    private static final int MAX_KEPT = 120;

    private final Object lock = new Object();
    private JSObject pending;
    private long counter = 0;
    private final Map<String, Uri> uris = new LinkedHashMap<>();
    /** Reads the name and size of shared PDFs off the main thread (content providers can block). */
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Handler main = new Handler(Looper.getMainLooper());

    @Override
    public void load() {
        // The share the app was started with.
        if (getActivity() != null) handle(getActivity().getIntent(), false);
    }

    @Override
    protected void handleOnNewIntent(Intent intent) {
        super.handleOnNewIntent(intent);
        // The app was already running: the share arrives as a new intent (launchMode singleTask).
        handle(intent, true);
    }

    @Override
    protected void handleOnDestroy() {
        worker.shutdownNow();
        synchronized (lock) {
            uris.clear();
            pending = null;
        }
        super.handleOnDestroy();
    }

    private void handle(Intent intent, boolean notify) {
        if (intent == null || intent.getBooleanExtra(HANDLED, false)) return;
        String action = intent.getAction();
        if (!Intent.ACTION_SEND.equals(action) && !Intent.ACTION_SEND_MULTIPLE.equals(action)) return;
        // Reopened from the recent apps list: the same intent again, not a new share.
        if ((intent.getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) != 0) return;
        intent.putExtra(HANDLED, true);

        String type = intent.getType();
        JSObject item = null;
        if (type != null && type.equals("application/pdf")) {
            // The intent is read here, on the main thread; the provider queries run on the worker.
            final List<Uri> found = urisOf(intent);
            try {
                worker.execute(() -> {
                    JSObject pdfs = pdfItem(found);
                    if (pdfs != null) main.post(() -> publish(pdfs));
                });
            } catch (java.util.concurrent.RejectedExecutionException ignored) {
                // Destroyed meanwhile.
            }
            return;
        }
        if (type != null && type.startsWith("text/")) {
            CharSequence text = intent.getCharSequenceExtra(Intent.EXTRA_TEXT);
            if (text != null) {
                String s = text.toString().trim();
                if (s.length() > MAX_TEXT) s = s.substring(0, MAX_TEXT);
                if (!s.isEmpty()) {
                    item = new JSObject();
                    item.put("kind", "text");
                    item.put("text", s);
                }
            }
        }
        if (item == null) return;
        publish(item);
    }

    /** Keeps the share and announces it; the event is retained until a listener takes it, so timing never matters. Main thread. */
    private void publish(JSObject item) {
        synchronized (lock) {
            pending = item;
        }
        notifyListeners("shared", new JSObject(), true);
    }

    /** The content addresses an intent carries (main thread: reads the intent only). */
    private static List<Uri> urisOf(Intent intent) {
        List<Uri> found = new ArrayList<>();
        if (Intent.ACTION_SEND.equals(intent.getAction())) {
            Uri one = streamOf(intent);
            if (one != null) found.add(one);
        } else {
            List<Uri> many = streamsOf(intent);
            if (many != null) found.addAll(many);
        }
        if (found.isEmpty()) {
            ClipData clip = intent.getClipData();
            if (clip != null) {
                for (int i = 0; i < clip.getItemCount(); i++) {
                    Uri u = clip.getItemAt(i).getUri();
                    if (u != null) found.add(u);
                }
            }
        }
        return found;
    }

    /** The PDFs of a share: content: addresses only, named and sized through OpenableColumns. Runs on the worker. */
    private JSObject pdfItem(List<Uri> found) {
        ContentResolver resolver = getContext().getContentResolver();
        JSArray files = new JSArray();
        int taken = 0;
        for (Uri uri : found) {
            // Never a file: address (that would read this phone's own files on another app's say-so).
            if (uri == null || !"content".equals(uri.getScheme())) continue;
            if (taken >= MAX_FILES) break;
            String name = null;
            long size = -1;
            try (Cursor c = resolver.query(uri, new String[] { OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE }, null, null, null)) {
                if (c != null && c.moveToFirst()) {
                    int n = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                    int z = c.getColumnIndex(OpenableColumns.SIZE);
                    if (n >= 0 && !c.isNull(n)) name = c.getString(n);
                    if (z >= 0 && !c.isNull(z)) size = c.getLong(z);
                }
            } catch (Exception ignored) {
                // The provider did not answer: tried below with the file itself.
            }
            if (size < 0) size = lengthOf(resolver, uri);
            if (name == null || name.isEmpty()) name = "shared.pdf";
            String id;
            synchronized (lock) {
                id = "s" + (++counter);
                uris.put(id, uri);
                while (uris.size() > MAX_KEPT) {
                    String oldest = uris.keySet().iterator().next();
                    uris.remove(oldest);
                }
            }
            JSObject f = new JSObject();
            f.put("id", id);
            f.put("name", name);
            f.put("size", size < 0 ? 0 : size);
            f.put("type", "application/pdf");
            files.put(f);
            taken++;
        }
        if (taken == 0) return null;
        JSObject item = new JSObject();
        item.put("kind", "pdfs");
        item.put("files", files);
        return item;
    }

    @SuppressWarnings("deprecation")
    private static Uri streamOf(Intent intent) {
        try {
            if (Build.VERSION.SDK_INT >= 33) return intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri.class);
            Object o = intent.getParcelableExtra(Intent.EXTRA_STREAM);
            return o instanceof Uri ? (Uri) o : null;
        } catch (Exception e) {
            return null;
        }
    }

    @SuppressWarnings("deprecation")
    private static List<Uri> streamsOf(Intent intent) {
        try {
            if (Build.VERSION.SDK_INT >= 33) return intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM, Uri.class);
            return intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM);
        } catch (Exception e) {
            return null;
        }
    }

    private static long lengthOf(ContentResolver resolver, Uri uri) {
        try (ParcelFileDescriptor pfd = resolver.openFileDescriptor(uri, "r")) {
            return pfd == null ? -1 : pfd.getStatSize();
        } catch (Exception e) {
            return -1;
        }
    }

    /** The shared item, once: { item: { kind: 'text', text } | { kind: 'pdfs', files: [{ id, name, size, type }] } | null }. */
    @PluginMethod
    public void takePending(PluginCall call) {
        JSObject item;
        synchronized (lock) {
            item = pending;
            pending = null;
        }
        JSObject out = new JSObject();
        out.put("item", item == null ? JSObject.NULL : item);
        call.resolve(out);
    }

    /** { id, offset, length }: up to 1 MB of a shared PDF from `offset`, as { data: base64, bytes }. Runs off the main thread. */
    @PluginMethod
    public void readChunk(PluginCall call) {
        String id = call.getString("id");
        Integer offset = call.getInt("offset");
        Integer length = call.getInt("length");
        if (id == null || offset == null || length == null || offset < 0 || length <= 0) {
            call.reject("Bad request.");
            return;
        }
        Uri uri;
        synchronized (lock) {
            uri = uris.get(id);
        }
        if (uri == null) {
            call.reject("This shared file is no longer available. Share it again.");
            return;
        }
        int want = Math.min(length, MAX_CHUNK);
        byte[] buf = new byte[want];
        int got;
        try {
            got = read(getContext(), uri, offset, buf);
        } catch (Exception e) {
            call.reject("The shared file could not be read: " + (e.getMessage() == null ? "unknown error" : e.getMessage()));
            return;
        }
        JSObject out = new JSObject();
        out.put("data", got <= 0 ? "" : Base64.encodeToString(buf, 0, got, Base64.NO_WRAP));
        out.put("bytes", Math.max(got, 0));
        call.resolve(out);
    }

    /** Reads into buf from `offset`: by seeking when the provider allows it, else by skipping ahead. Returns the bytes read (0 at the end). */
    private static int read(Context context, Uri uri, long offset, byte[] buf) throws IOException {
        ContentResolver resolver = context.getContentResolver();
        try (ParcelFileDescriptor pfd = resolver.openFileDescriptor(uri, "r")) {
            if (pfd != null) {
                try (FileInputStream in = new FileInputStream(pfd.getFileDescriptor())) {
                    in.getChannel().position(offset);
                    return fill(in, buf);
                } catch (IOException seekFailed) {
                    // Not seekable (a pipe): fall through to reading from the start.
                }
            }
        } catch (java.io.FileNotFoundException ignored) {
            // Falls through to openInputStream, which may still work.
        }
        try (InputStream in = resolver.openInputStream(uri)) {
            if (in == null) throw new IOException("no data");
            long left = offset;
            while (left > 0) {
                long skipped = in.skip(left);
                if (skipped <= 0) {
                    if (in.read() < 0) return 0;
                    skipped = 1;
                }
                left -= skipped;
            }
            return fill(in, buf);
        }
    }

    private static int fill(InputStream in, byte[] buf) throws IOException {
        int total = 0;
        while (total < buf.length) {
            int n = in.read(buf, total, buf.length - total);
            if (n < 0) break;
            total += n;
        }
        return total;
    }

    /** { ids }: forget shared files (done with them, or dropped). */
    @PluginMethod
    public void release(PluginCall call) {
        JSArray ids = call.getArray("ids");
        if (ids != null) {
            synchronized (lock) {
                for (int i = 0; i < ids.length(); i++) {
                    try {
                        uris.remove(ids.getString(i));
                    } catch (Exception ignored) {
                        // Not a string.
                    }
                }
            }
        }
        call.resolve();
    }
}
