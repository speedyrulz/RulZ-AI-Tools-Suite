package dev.rulz.comfyremote.ui

import androidx.activity.compose.BackHandler
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.rulz.comfyremote.AppViewModel
import dev.rulz.comfyremote.Screen

/** A plain back stack in the view model; six screens do not need a navigation library. The view model is the one [dev.rulz.comfyremote.ComfyApp] keeps. */
@Composable
fun AppRoot(vm: AppViewModel) {
    val screens by vm.screens.collectAsStateWithLifecycle()
    val saved = rememberSaveableStateHolder()
    BackHandler(enabled = screens.size > 1) { vm.back() }
    val screen = screens.last()
    // Keeps scroll positions per screen while going back and forth.
    saved.SaveableStateProvider(screen.toString()) {
        when (screen) {
            Screen.Server -> ServerScreen(vm, canGoBack = screens.size > 1)
            Screen.Library -> LibraryScreen(vm)
            Screen.Queue -> QueueScreen(vm)
            is Screen.Run -> RunScreen(vm, screen.path)
            is Screen.Gallery -> GalleryScreen(vm, screen.workflowId)
            is Screen.Job -> JobScreen(vm, screen.id)
        }
    }
    // Over whichever screen is shown: the Cancel of the notification asks here.
    val cancelAsk by vm.cancelAsk.collectAsStateWithLifecycle()
    cancelAsk?.let { ask -> StopRunQuestion(ask.name, onStop = { vm.cancelJob(ask.promptId) }, onDismiss = vm::dismissCancelAsk) }
}
