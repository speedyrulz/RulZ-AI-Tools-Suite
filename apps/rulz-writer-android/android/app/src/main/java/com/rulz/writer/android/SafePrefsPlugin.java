package com.rulz.writer.android;

import android.content.Context;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

/**
 * Writes a setting so that a failure is known. Capacitor's own Preferences plugin writes with apply(), which never says
 * that the file could not be written (a full phone): the owner's unsent text would seem kept, and be gone with the app.
 */
@CapacitorPlugin(name = "SafePrefs")
public class SafePrefsPlugin extends Plugin {

    /** The file Capacitor's Preferences plugin reads from (its default group). */
    private static final String FILE = "CapacitorStorage";

    /** { key, value }: resolves once it is on disk. Runs on Capacitor's plugin thread, never on the main one. */
    @PluginMethod
    public void set(PluginCall call) {
        String key = call.getString("key");
        String value = call.getString("value");
        if (key == null || value == null) {
            call.reject("Must provide key and value");
            return;
        }
        if (getContext().getSharedPreferences(FILE, Context.MODE_PRIVATE).edit().putString(key, value).commit()) call.resolve();
        else call.reject("The phone could not write it.");
    }
}
