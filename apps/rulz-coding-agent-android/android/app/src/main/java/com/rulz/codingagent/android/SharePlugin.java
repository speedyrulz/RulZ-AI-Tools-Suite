package com.rulz.codingagent.android;

import android.content.ClipData;
import android.content.ContentResolver;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ProviderInfo;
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
import java.io.InputStreamReader;
import java.io.PushbackInputStream;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.function.Supplier;

/**
 * Share into the agent: a link or text (also a text file), or PDFs and pictures, handed over by Android's share sheet
 * (SEND / SEND_MULTIPLE). Keeps the shared item until the web part takes it, and reads a shared file in pieces (readChunk)
 * so a big one is never sent through the bridge in one call. Only content: addresses of other apps are accepted. What a
 * file really is, and whether it can go, the web part decides by its first bytes (src/lib/pdfUpload.ts): the types here
 * are only what the other app says.
 */
@CapacitorPlugin(name = "Share")
public class SharePlugin extends Plugin {

    /** Marks an intent whose share was already taken (a restored or re-delivered intent must not share twice). */
    private static final String HANDLED = "com.rulz.codingagent.android.SHARE_HANDLED";
    private static final int MAX_FILES = 50;
    private static final int MAX_TEXT = 100_000;
    /** The biggest file that can go (a PDF, MAX_PDF_ATTACH_BYTES in src/shared/pdf.ts; a picture less): counting a file's bytes stops just past it. */
    private static final long MAX_FILE_BYTES = 50L * 1024 * 1024;
    /** One bridge call never carries more than this many bytes of a file. */
    private static final int MAX_CHUNK = 1024 * 1024;
    /** Shared file addresses kept at once; the oldest are forgotten beyond this. */
    private static final int MAX_KEPT = 120;

    private final Object lock = new Object();
    private JSObject pending;
    private long counter = 0;
    private final Map<String, Uri> uris = new LinkedHashMap<>();
    /** Reads the name and size of shared files, and shared text files, off the main thread (content providers can block). */
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    /**
     * Reads the pieces of a shared file (readChunk). Not on Capacitor's plugin thread, which every plugin shares: a cloud file
     * still being downloaded would hold up notification answers. Not on the worker either, so a new share isn't held up.
     */
    private final ExecutorService reader = Executors.newSingleThreadExecutor();
    private final Handler main = new Handler(Looper.getMainLooper());
    /** The last share that could not be read: Capacitor hands over the intent the app was started with twice. */
    private Intent unreadable = null;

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
        reader.shutdownNow();
        synchronized (lock) {
            uris.clear();
            pending = null;
        }
        super.handleOnDestroy();
    }

    private void handle(Intent intent, boolean notify) {
        // A failed read leaves the intent half empty: a second try would only give a wrong message.
        if (intent == null || intent == unreadable) return;
        String action = intent.getAction();
        if (!Intent.ACTION_SEND.equals(action) && !Intent.ACTION_SEND_MULTIPLE.equals(action)) return;
        // Reopened from the recent apps list: the same intent again, not a new share.
        if ((intent.getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) != 0) return;
        try {
            take(intent);
        } catch (RuntimeException e) {
            // Up to Android 12, reading any extra fails when the other app put in one of a class only it knows.
            unreadable = intent;
            publish(errorItem("What was shared could not be read. Share it again, or copy it instead."));
        }
    }

    private void take(Intent intent) {
        if (intent.getBooleanExtra(HANDLED, false)) return;
        intent.putExtra(HANDLED, true);

        String type = intent.getType();
        if (type == null) return;
        final String kind = type.toLowerCase(Locale.ROOT);
        // The intent is read here, on the main thread; the provider queries run on the worker.
        final List<Uri> found = urisOf(intent);
        // Text comes in the intent itself. Next to a picture or a PDF it is only a caption: then the file is what was shared.
        if (kind.startsWith("text/") || found.isEmpty()) {
            String s = textOf(intent);
            if (!s.isEmpty()) {
                publish(textItem(s));
                return;
            }
        }
        // No text in the intent itself: a text file (a .txt or a log from a file manager). Several files together are
        // never put in the message box: the web part names the ones that can't go.
        if (kind.startsWith("text/") && found.size() <= 1) publishLater(() -> textFileItem(found));
        else publishLater(() -> filesItem(found, kind));
    }

    /** The text an intent carries (several pieces, one per line), at most MAX_TEXT characters; empty when there is none. */
    private static String textOf(Intent intent) {
        CharSequence one = intent.getCharSequenceExtra(Intent.EXTRA_TEXT);
        String s = one == null ? "" : one.toString();
        if (one == null && Intent.ACTION_SEND_MULTIPLE.equals(intent.getAction())) {
            List<CharSequence> many = intent.getCharSequenceArrayListExtra(Intent.EXTRA_TEXT);
            StringBuilder all = new StringBuilder();
            if (many != null) {
                for (Object piece : many) {
                    if (piece == null || all.length() > MAX_TEXT) continue;
                    if (all.length() > 0) all.append('\n');
                    all.append(piece);
                }
            }
            s = all.toString();
        }
        s = s.trim();
        return s.length() > MAX_TEXT ? s.substring(0, MAX_TEXT) : s;
    }

    /**
     * Whether a shared address may be read: content: only (a file: address would read this phone's own files on another
     * app's say-so), and for the same reason never one of this app's own providers, which only this app can open.
     */
    private boolean allowed(Uri uri) {
        if (uri == null || !"content".equals(uri.getScheme())) return false;
        String authority = uri.getAuthority();
        if (authority == null) return false;
        // "10@name" is the provider `name` of another user of the phone.
        authority = authority.substring(authority.lastIndexOf('@') + 1);
        ProviderInfo info = getContext().getPackageManager().resolveContentProvider(authority, 0);
        return info == null || !getContext().getPackageName().equals(info.packageName);
    }

    /** Makes the item on the worker, then publishes it on the main thread. */
    private void publishLater(Supplier<JSObject> make) {
        try {
            worker.execute(() -> {
                JSObject item = make.get();
                main.post(() -> publish(item));
            });
        } catch (RejectedExecutionException ignored) {
            // Destroyed meanwhile.
        }
    }

    private static JSObject textItem(String text) {
        JSObject item = new JSObject();
        item.put("kind", "text");
        item.put("text", text);
        return item;
    }

    /** Nothing to add: the web part only shows the sentence. */
    private static JSObject errorItem(String text) {
        JSObject item = new JSObject();
        item.put("kind", "error");
        item.put("text", text);
        return item;
    }

    /** The text of a shared text file (UTF-8, or UTF-16 with its mark; at most MAX_TEXT characters): content: addresses only. Runs on the worker. */
    private JSObject textFileItem(List<Uri> found) {
        Uri uri = null;
        for (Uri u : found) {
            if (allowed(u)) {
                uri = u;
                break;
            }
        }
        if (uri == null) return errorItem("There was no text in what was shared.");
        StringBuilder text = new StringBuilder();
        try (InputStream in = getContext().getContentResolver().openInputStream(uri)) {
            if (in == null) throw new IOException("no data");
            // Windows PowerShell writes its logs as UTF-16, which starts with one of these two marks.
            PushbackInputStream start = new PushbackInputStream(in, 2);
            int a = start.read();
            int b = a < 0 ? -1 : start.read();
            if (b >= 0) start.unread(b);
            if (a >= 0) start.unread(a);
            boolean utf16 = (a == 0xFF && b == 0xFE) || (a == 0xFE && b == 0xFF);
            Reader r = new InputStreamReader(start, utf16 ? StandardCharsets.UTF_16 : StandardCharsets.UTF_8);
            char[] buf = new char[8192];
            // One more than the limit, for a byte order mark.
            while (text.length() <= MAX_TEXT) {
                int n = r.read(buf, 0, Math.min(buf.length, MAX_TEXT + 1 - text.length()));
                if (n < 0) break;
                text.append(buf, 0, n);
            }
        } catch (IOException | RuntimeException e) {
            return errorItem("The shared text file could not be read from this phone. Share it again.");
        }
        // A picture or a program that another app calls text: its bytes don't belong in the message box.
        if (text.indexOf("\0") >= 0) return errorItem("The shared file is not a text file.");
        if (text.length() > 0 && text.charAt(0) == '\uFEFF') text.deleteCharAt(0);
        if (text.length() > MAX_TEXT) text.setLength(MAX_TEXT);
        String s = text.toString().trim();
        return s.isEmpty() ? errorItem("The shared text file is empty.") : textItem(s);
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
            // Before Android 13 nothing checks what another app put in the list.
            List<?> many = streamsOf(intent);
            if (many != null) {
                for (Object one : many) if (one instanceof Uri) found.add((Uri) one);
            }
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

    /** The files of a share (`shared`: the type of the whole share), named and sized through OpenableColumns. Runs on the worker. */
    private JSObject filesItem(List<Uri> found, String shared) {
        ContentResolver resolver = getContext().getContentResolver();
        JSArray files = new JSArray();
        int taken = 0;
        for (Uri uri : found) {
            if (!allowed(uri)) continue;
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
            // Some apps say no size, or 0 for one they don't know: from the file itself, then by counting its bytes
            // (a file handed over as a stream has no length).
            if (size <= 0) size = lengthOf(resolver, uri);
            if (size <= 0) size = countBytes(resolver, uri);
            String type = typeOf(resolver, uri, shared);
            if (name == null || name.isEmpty()) name = type.startsWith("image/") ? "shared picture" : type.equals("application/pdf") ? "shared.pdf" : "shared file";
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
            if (size < 0) f.put("unreadable", true);
            f.put("type", type);
            files.put(f);
            taken++;
        }
        if (taken == 0) return errorItem("What was shared could not be read from this phone. Share it again.");
        JSObject item = new JSObject();
        // The word is from when only PDFs could be shared: it means files.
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

    /** What the other app says a file is; else the type of the whole share when that names one ("image/*" does not); else empty. */
    private static String typeOf(ContentResolver resolver, Uri uri, String shared) {
        String type = null;
        try {
            type = resolver.getType(uri);
        } catch (Exception ignored) {
            // The provider did not answer.
        }
        if (type != null && !type.isEmpty() && !type.equals("application/octet-stream")) return type.toLowerCase(Locale.ROOT);
        return shared.equals("*/*") ? "" : shared;
    }

    private static long lengthOf(ContentResolver resolver, Uri uri) {
        try (ParcelFileDescriptor pfd = resolver.openFileDescriptor(uri, "r")) {
            return pfd == null ? -1 : pfd.getStatSize();
        } catch (Exception e) {
            return -1;
        }
    }

    /** The exact length of a file by reading it, or just past the limit when it is bigger than that; -1 when it can't be read. */
    private static long countBytes(ContentResolver resolver, Uri uri) {
        try (InputStream in = resolver.openInputStream(uri)) {
            if (in == null) return -1;
            byte[] buf = new byte[64 * 1024];
            long total = 0;
            while (total <= MAX_FILE_BYTES) {
                int n = in.read(buf);
                if (n < 0) break;
                total += n;
            }
            return total;
        } catch (Exception e) {
            return -1;
        }
    }

    /**
     * The shared item, once: { item: { kind: 'text', text } | { kind: 'pdfs', files: [{ id, name, size, type, unreadable? }] }
     * | { kind: 'error', text } | null }.
     */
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

    /** { id, offset, length }: up to 1 MB of a shared file from `offset`, as { data: base64, bytes }. Read on its own thread. */
    @PluginMethod
    public void readChunk(PluginCall call) {
        String id = call.getString("id");
        Integer offset = call.getInt("offset");
        Integer length = call.getInt("length");
        if (id == null || offset == null || length == null || offset < 0 || length <= 0) {
            call.reject("Bad request.");
            return;
        }
        final Uri uri;
        synchronized (lock) {
            uri = uris.get(id);
        }
        if (uri == null) {
            call.reject("This shared file is no longer available. Share it again.");
            return;
        }
        int want = Math.min(length, MAX_CHUNK);
        try {
            reader.execute(() -> answerChunk(call, uri, offset, want));
        } catch (RejectedExecutionException e) {
            call.reject("The app is closing.");
        }
    }

    /** Runs on the reader; always settles the call. */
    private void answerChunk(PluginCall call, Uri uri, int offset, int want) {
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
