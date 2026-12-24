package com.rulz.writer.android;

import android.app.Activity;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.media.AudioManager;
import android.os.Handler;
import android.os.Looper;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.speech.tts.Voice;
import android.view.WindowManager;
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
 *
 * While it is speaking, and only then, the screen is kept on and audio focus is held. When the focus is lost (a call,
 * another player) or the app is stopped, the voice is silenced and "interrupted" { generation } tells the app to pause.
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
    /** How many times stop (or destroy) was called: a speak that waited for the engine across one does not start. */
    private int stops = 0;
    /** The queue of the current generation is being spoken. */
    private boolean speaking = false;

    /** After the last chunk, a moment for the next part of the reading before the screen and the sound are let go. */
    private static final long NEXT_PART_MS = 3000;
    /** After a stop, so that a skip or a change of speed does not hand the sound back and take it again. */
    private static final long FOCUS_AFTER_STOP_MS = 1000;

    private final Handler main = new Handler(Looper.getMainLooper());
    /** Runs on the UI thread and follows `speaking` as it is then, so the order of the posts does not matter. */
    private final Runnable applyScreen = () -> {
        boolean on;
        synchronized (lock) {
            on = speaking;
        }
        keepScreenOn(on);
    };
    private final AudioManager.OnAudioFocusChangeListener focusListener = change -> {
        // A short sound that only asks others to be quieter (LOSS_TRANSIENT_CAN_DUCK) does not pause the reading.
        if (change == AudioManager.AUDIOFOCUS_LOSS || change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) interrupt();
    };
    private final Runnable releaseFocus = () -> {
        synchronized (lock) {
            if (speaking) return;
            abandonFocus();
            watchHeadphones(false);
        }
    };
    /** Headphones were pulled out or lost: the story must not go on out loud. */
    private final BroadcastReceiver headphones = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            interrupt();
        }
    };
    private boolean watchingHeadphones = false;

    /** Call with the lock held. */
    private void watchHeadphones(boolean on) {
        if (on == watchingHeadphones) return;
        watchingHeadphones = on;
        // (Only Android itself can send this one.)
        if (on) getContext().registerReceiver(headphones, new IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY));
        else getContext().unregisterReceiver(headphones);
    }

    private void keepScreenOn(boolean on) {
        Activity activity = getActivity();
        if (activity == null) return;
        if (on) activity.getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else activity.getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    private AudioManager audio() {
        return (AudioManager) getContext().getSystemService(Context.AUDIO_SERVICE);
    }

    /** The form for every Android the app runs on (the newer request needs Android 8). */
    @SuppressWarnings("deprecation")
    private boolean takeFocus() {
        AudioManager manager = audio();
        return manager == null
            || manager.requestAudioFocus(focusListener, AudioManager.STREAM_MUSIC, AudioManager.AUDIOFOCUS_GAIN_TRANSIENT) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED;
    }

    @SuppressWarnings("deprecation")
    private void abandonFocus() {
        AudioManager manager = audio();
        if (manager != null) manager.abandonAudioFocus(focusListener);
    }

    /** The queue was just given to the engine. Call with the lock held. */
    private void started() {
        speaking = true;
        watchHeadphones(true);
        main.removeCallbacks(applyScreen);
        main.removeCallbacks(releaseFocus);
        main.post(applyScreen);
    }

    /** Nothing is being spoken any more. Call with the lock held. */
    private void ended(long screenMs, long focusMs) {
        speaking = false;
        main.removeCallbacks(applyScreen);
        main.removeCallbacks(releaseFocus);
        main.postDelayed(applyScreen, screenMs);
        main.postDelayed(releaseFocus, focusMs);
    }

    /** Silences the voice and tells the app, which pauses and keeps the place. */
    private void interrupt() {
        final int was;
        synchronized (lock) {
            if (!speaking) return;
            was = generation++;
            if (tts != null) tts.stop();
            ended(0, 0);
        }
        JSObject e = new JSObject();
        e.put("generation", was);
        notifyListeners("interrupted", e);
    }

    /** The app is no longer on screen (another app, the phone locked). */
    @Override
    protected void handleOnStop() {
        interrupt();
        super.handleOnStop();
    }

    @Override
    protected void handleOnDestroy() {
        synchronized (lock) {
            generation++;
            stops++;
            speaking = false;
            main.removeCallbacks(applyScreen);
            main.removeCallbacks(releaseFocus);
            // handleOnDestroy is on the UI thread.
            keepScreenOn(false);
            abandonFocus();
            watchHeadphones(false);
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
                last = id[0] == generation && id[1] == chunkCount - 1;
                if (last) ended(NEXT_PART_MS, NEXT_PART_MS);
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
                ended(0, 0);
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
        final int asked;
        synchronized (lock) {
            asked = stops;
        }
        whenReady(ok -> speakNow(call, chunks, rate, ok, null, asked));
    }

    /**
     * Queues the chunks. An engine that was updated or closed by the phone refuses them, and the connection to it never
     * comes back: it is given up and a new one is tried, once. `retryOf`: the generation the first try left behind.
     */
    private void speakNow(PluginCall call, List<String> chunks, float rate, boolean ok, Integer retryOf, int asked) {
        if (!ok) {
            call.reject("no-voice");
            return;
        }
        final int mine;
        boolean refused = false;
        boolean denied = false;
        synchronized (lock) {
            if (tts == null) {
                call.reject("no-voice");
                return;
            }
            if (asked != stops || (retryOf != null && retryOf != generation)) {
                // Stopped or replaced while the new engine was starting.
                call.reject("The reading was stopped.");
                return;
            }
            generation++;
            mine = generation;
            tts.stop();
            chunkCount = chunks.size();
            // Refused during a call, for one: nothing is queued, and the app pauses.
            denied = !takeFocus();
            tts.setSpeechRate(rate > 0 ? rate : 1.0f);
            int max = Math.min(TextToSpeech.getMaxSpeechInputLength(), 4000);
            for (int i = 0; i < chunks.size() && !refused && !denied; i++) {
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
                ended(0, 0);
            } else if (denied) {
                ended(0, 0);
            } else {
                started();
            }
        }
        if (refused) {
            if (retryOf == null) whenReady(again -> speakNow(call, chunks, rate, again, mine + 1, asked));
            else call.reject("Couldn't start the voice.");
            return;
        }
        JSObject result = new JSObject();
        result.put("generation", mine);
        call.resolve(result);
        if (denied) {
            JSObject e = new JSObject();
            e.put("generation", mine);
            notifyListeners("interrupted", e);
        }
    }

    /** Stops reading now. */
    @PluginMethod
    public void stop(PluginCall call) {
        synchronized (lock) {
            generation++;
            stops++;
            if (tts != null && usable) tts.stop();
            ended(0, FOCUS_AFTER_STOP_MS);
        }
        call.resolve();
    }
}
