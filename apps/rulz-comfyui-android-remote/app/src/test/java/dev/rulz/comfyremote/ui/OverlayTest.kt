package dev.rulz.comfyremote.ui

import androidx.compose.runtime.AbstractApplier
import androidx.compose.runtime.BroadcastFrameClock
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Composition
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.MutableState
import androidx.compose.runtime.Recomposer
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.LocalSaveableStateRegistry
import androidx.compose.runtime.saveable.SaveableStateRegistry
import androidx.compose.runtime.snapshots.Snapshot
import dev.rulz.comfyremote.GalleryState
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.yield

/** Runs composables that draw nothing, without a screen. */
class OverlayTest {
    private object NoNodes : AbstractApplier<Unit>(Unit) {
        override fun insertTopDown(index: Int, instance: Unit) {}
        override fun insertBottomUp(index: Int, instance: Unit) {}
        override fun remove(index: Int, count: Int) {}
        override fun move(from: Int, to: Int, count: Int) {}
        override fun onClear() {}
    }

    /** Shows [content] while [test] runs. [test] gets a function that lets everything that is due be composed and run. */
    private fun compose(content: @Composable () -> Unit, test: suspend (settle: suspend () -> Unit) -> Unit) = runBlocking {
        val clock = BroadcastFrameClock()
        val recomposer = Recomposer(coroutineContext + clock)
        val running = launch(clock, start = CoroutineStart.UNDISPATCHED) { recomposer.runRecomposeAndApplyChanges() }
        val composition = Composition(NoNodes, recomposer)
        composition.setContent(content)
        test {
            repeat(10) {
                Snapshot.sendApplyNotifications()
                yield()
                clock.sendFrame(0)
                yield()
            }
        }
        composition.dispose()
        recomposer.cancel()
        running.join()
    }

    /** Turning the phone makes the activity and its composition anew; only what is saved comes back. */
    @Test
    fun whatIsOpenInFullScreenSurvivesTurningThePhone() {
        lateinit var viewing: MutableState<Pair<String, Int>?>
        var saved: Map<String, List<Any?>>? = null
        fun screen(run: () -> Unit) {
            val registry = SaveableStateRegistry(saved) { true }
            compose({ CompositionLocalProvider(LocalSaveableStateRegistry provides registry) { viewing = rememberOverlay("one.json") } }) {
                run()
                saved = registry.performSave()
            }
        }
        screen {
            assertNull(viewing.value)
            viewing.value = "prompt" to 2
        }
        screen {
            assertEquals("prompt" to 2, viewing.value)
            viewing.value = null
        }
        screen { assertNull(viewing.value) }
    }

    /** A refresh of the first page leaves the next offset as it was, so its end must ask again by itself. */
    @Test
    fun theEndOfTheGalleryAsksAgainAfterARefresh() {
        val gallery = mutableStateOf(GalleryState(loaded = true, loading = true, hasMore = true, nextOffset = 60))
        var asked = 0
        compose({ NextPage(gallery.value) { asked++ } }) { settle ->
            settle()
            assertEquals(0, asked, "the refresh is still under way")
            gallery.value = gallery.value.copy(loading = false)
            settle()
            assertEquals(1, asked)
            gallery.value = gallery.value.copy(loading = true)
            settle()
            gallery.value = gallery.value.copy(loading = false, nextOffset = 120)
            settle()
            assertEquals(2, asked, "still on screen: the page after that")
        }
    }
}
