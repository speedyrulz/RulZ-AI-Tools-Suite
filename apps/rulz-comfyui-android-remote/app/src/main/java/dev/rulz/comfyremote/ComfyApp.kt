package dev.rulz.comfyremote

import android.app.Application

/**
 * Holds the app's one [AppViewModel] for as long as the process lives, not just while the activity
 * does. The connection and the runs being followed then survive the activity being closed or
 * rebuilt, and [RunService] can keep the process alive for them (PLAN.md section 10).
 */
class ComfyApp : Application() {
    /** Made on first use, on the main thread, by the activity or the service. */
    val vm: AppViewModel by lazy(LazyThreadSafetyMode.NONE) { AppViewModel(this) }
}
