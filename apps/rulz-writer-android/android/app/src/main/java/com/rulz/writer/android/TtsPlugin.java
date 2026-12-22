package com.rulz.writer.android;

import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.speech.tts.Voice;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import org.json.JSONException;

/**
 * Read aloud: Android's text-to-speech with the default engine and the phone's language. The engine starts the first time
 * it is needed and is released when the app is destroyed. Events: "progress" { generation, index } when a chunk starts, "done" { generation } when
 * the last chunk has been spoken, "error" { generation, message } when the engine fails (the rest of the queue is then
 * cancelled). speak() resolves with { generation }. Events from a reading that was stopped or replaced are dropped
 * (each speak call has its own number in the utterance ids).
 */
@CapacitorPlugin(name = "Tts")
public class TtsPlugin extends Plugin {

    private interface Ready {
        void run(boolean usable);
    }

    private final Object lock = new Object();
    private TextToSpeech tts;
    private boolean starting = false;
    private boolean usable = false;
    private final List<Ready> waiting = new ArrayList<>();
    /** Which speak call is current; chunks of older ones are ignored. */
    private int generation = 0;
    private int chunkCount = 0;

    @Override
    protected void handleOnDestroy() {
        synchronized (lock) {
            generation++;
            if (tts != null) {
                tts.stop();
                tts.shutdown();
                tts = null;
            }
            usable = false;
            starting = false;
            waiting.clear();
        }
        super.handleOnDestroy();
    }

    /** Runs `then` once the engine is up (at once when it already is). */
    private void whenReady(Ready then) {
        synchronized (lock) {
            if (tts != null && usable) {
                then.run(true);
                return;
            }
            waiting.add(then);
            if (starting) return;
            starting = true;
            if (tts != null) {
                tts.shutdown();
                tts = null;
            }
            tts = new TextToSpeech(getContext(), status -> onInit(status));
        }
    }

    private void onInit(int status) {
        List<Ready> run;
        boolean ok = false;
        synchronized (lock) {
            if (tts != null && status == TextToSpeech.SUCCESS) {
                ok = chooseLanguage(tts);
                if (ok) tts.setOnUtteranceProgressListener(listener);
            }
            usable = ok;
            starting = false;
            if (!ok && tts != null) {
                tts.shutdown();
                tts = null;
            }
            run = new ArrayList<>(waiting);
            waiting.clear();
        }
        for (Ready r : run) r.run(ok);
    }

    /** The phone's language, or the engine's own default; false when neither has a voice installed. */
    private static boolean chooseLanguage(TextToSpeech engine) {
        if (languageWorks(engine.setLanguage(Locale.getDefault()))) return true;
        try {
            Voice v = engine.getDefaultVoice();
            if (v != null && languageWorks(engine.setLanguage(v.getLocale()))) return true;
        } catch (RuntimeException e) {
            // Some engines throw here; treat as no voice.
        }
        return false;
    }

    private static boolean languageWorks(int result) {
        return result != TextToSpeech.LANG_MISSING_DATA && result != TextToSpeech.LANG_NOT_SUPPORTED;
    }

    private final UtteranceProgressListener listener = new UtteranceProgressListener() {
        @Override
        public void onStart(String utteranceId) {
            int[] id = parse(utteranceId);
            if (id == null) return;
            JSObject e = new JSObject();
            e.put("generation", id[0]);
            e.put("index", id[1]);
            notifyListeners("progress", e);
        }

        @Override
        public void onDone(String utteranceId) {
            int[] id = parse(utteranceId);
            if (id == null) return;
            boolean last;
            synchronized (lock) {
                last = id[1] == chunkCount - 1;
            }
            if (last) {
                JSObject e = new JSObject();
                e.put("generation", id[0]);
                notifyListeners("done", e);
            }
        }

        @Override
        public void onError(String utteranceId) {
            fail(utteranceId);
        }

        @Override
        public void onError(String utteranceId, int errorCode) {
            fail(utteranceId);
        }

        private void fail(String utteranceId) {
            int[] id = parse(utteranceId);
            if (id == null) return;
            // One failed chunk ends the whole reading: drop the rest of the engine's queue and retire this generation,
            // so the chunks still queued neither play nor send events after the Stop bar has gone.
            synchronized (lock) {
                if (id[0] != generation) return;
                generation++;
                if (tts != null) tts.stop();
            }
            JSObject e = new JSObject();
            e.put("generation", id[0]);
            e.put("message", "The voice stopped.");
            notifyListeners("error", e);
        }
    };

    /** { generation, index } of a current utterance id, or null for one from an older speak call. */
    private int[] parse(String utteranceId) {
        if (utteranceId == null) return null;
        String[] parts = utteranceId.split(":");
        if (parts.length != 2) return null;
        try {
            int g = Integer.parseInt(parts[0]);
            int i = Integer.parseInt(parts[1]);
            synchronized (lock) {
                return g == generation ? new int[] {g, i} : null;
            }
        } catch (NumberFormatException e) {
            return null;
        }
    }

    /** { available, maxLength }: whether the phone has a voice for its language, and the longest text one call may take. */
    @PluginMethod
    public void isAvailable(PluginCall call) {
        whenReady(ok -> {
            JSObject result = new JSObject();
            result.put("available", ok);
            result.put("maxLength", ok ? Math.min(TextToSpeech.getMaxSpeechInputLength(), 4000) : 0);
            call.resolve(result);
        });
    }

    /** { chunks: string[], rate }: replaces anything being read, queues the chunks in order, and resolves once they are queued. */
    @PluginMethod
    public void speak(PluginCall call) {
        final List<String> chunks = new ArrayList<>();
        try {
            JSArray array = call.getArray("chunks");
            if (array != null) {
                for (Object o : array.toList()) {
                    if (o instanceof String && !((String) o).trim().isEmpty()) chunks.add((String) o);
                }
            }
        } catch (JSONException e) {
            call.reject("The text to read was not a list of pieces.");
            return;
        }
        if (chunks.isEmpty()) {
            call.reject("There is nothing to read.");
            return;
        }
        final float rate = call.getFloat("rate", 1.0f);
        whenReady(ok -> speakNow(call, chunks, rate, ok, null));
    }

    /**
     * Queues the chunks. An engine that was updated or closed by the phone refuses them, and the connection to it never
     * comes back: it is given up and a new one is tried, once. `retryOf`: the generation the first try left behind.
     */
    private void speakNow(PluginCall call, List<String> chunks, float rate, boolean ok, Integer retryOf) {
        if (!ok) {
            call.reject("no-voice");
            return;
        }
        final int mine;
        boolean refused = false;
        synchronized (lock) {
            if (tts == null) {
                call.reject("no-voice");
                return;
            }
            if (retryOf != null && retryOf != generation) {
                // Stopped or replaced while the new engine was starting.
                call.reject("The reading was stopped.");
                return;
            }
            generation++;
            mine = generation;
            tts.stop();
            chunkCount = chunks.size();
            tts.setSpeechRate(rate > 0 ? rate : 1.0f);
            int max = Math.min(TextToSpeech.getMaxSpeechInputLength(), 4000);
            for (int i = 0; i < chunks.size() && !refused; i++) {
                String text = chunks.get(i);
                if (text.length() >= max) text = text.substring(0, max - 1);
                int r = tts.speak(text, i == 0 ? TextToSpeech.QUEUE_FLUSH : TextToSpeech.QUEUE_ADD, null, generation + ":" + i);
                refused = r != TextToSpeech.SUCCESS;
            }
            if (refused) {
                tts.stop();
                tts.shutdown();
                tts = null;
                usable = false;
                generation++;
            }
        }
        if (refused) {
            if (retryOf == null) whenReady(again -> speakNow(call, chunks, rate, again, mine + 1));
            else call.reject("Couldn't start the voice.");
            return;
        }
        JSObject result = new JSObject();
        result.put("generation", mine);
        call.resolve(result);
    }

    /** Stops reading now. */
    @PluginMethod
    public void stop(PluginCall call) {
        synchronized (lock) {
            generation++;
            if (tts != null && usable) tts.stop();
        }
        call.resolve();
    }
}
