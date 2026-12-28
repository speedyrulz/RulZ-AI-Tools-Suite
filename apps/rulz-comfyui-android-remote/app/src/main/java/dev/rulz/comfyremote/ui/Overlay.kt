package dev.rulz.comfyremote.ui

import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.MutableState
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import dev.rulz.comfyremote.GalleryState
import java.io.Serializable

/**
 * What is open in full screen over the screen or field [owner] (a result, the prompt editor), or
 * null. Saved, because turning the phone makes the activity anew and that must not close it.
 */
@Composable
internal fun <T : Serializable> rememberOverlay(owner: Any): MutableState<T?> = rememberSaveable(owner) { mutableStateOf<T?>(null) }

/**
 * Asks for the next page of the gallery while the end of the list is on screen. Also once a load
 * that was under way has finished: a page asked for during that one is not loaded, and after a
 * refresh the next page starts where it did before.
 */
@Composable
internal fun NextPage(gallery: GalleryState, load: () -> Unit) {
    LaunchedEffect(gallery.nextOffset, gallery.loading) { if (!gallery.loading) load() }
}
