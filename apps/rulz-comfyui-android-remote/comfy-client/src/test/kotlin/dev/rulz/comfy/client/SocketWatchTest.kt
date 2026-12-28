package dev.rulz.comfy.client

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.currentTime
import kotlinx.coroutines.test.runTest

/** When a socket that says nothing is opened again. All times are virtual. */
@OptIn(ExperimentalCoroutinesApi::class)
class SocketWatchTest {
    private var status: String? = "in_progress"
    private var asked = 0
    private var run: JobProgress? = JobProgress("p", phase = JobProgress.Phase.RUNNING)

    private fun TestScope.watch() = SocketWatch({ currentTime }) { id ->
        asked++
        status?.let { JobRow(id, it) }
    }

    /** Whether [watch] asks for a new socket within [ms]. */
    private fun TestScope.deafWithin(watch: SocketWatch, ms: Long): Boolean {
        val waiting = launch { watch.untilDeaf { run } }
        advanceTimeBy(ms)
        return waiting.isCompleted.also { waiting.cancel() }
    }

    @Test
    fun aRunThatEndedOnTheServerWithoutAWordMeansTheSocketIsDeaf() = runTest {
        status = "completed"
        assertTrue(deafWithin(watch(), 30_000))
        run = JobProgress("p") // still queued as far as the phone knows
        status = "in_progress"
        assertTrue(deafWithin(watch(), 30_000))
        status = null
        assertTrue(deafWithin(watch(), 30_000), "gone from the server")
    }

    @Test
    fun aRunThatWaitsOrASlowStepIsLeftAlone() = runTest {
        assertFalse(deafWithin(watch(), 3_600_000), "running here and there; nothing was lost")
        run = JobProgress("p")
        status = "pending"
        val watch = watch().apply { lost() }
        assertFalse(deafWithin(watch, 3_600_000), "waiting behind other jobs is quiet by nature")
    }

    @Test
    fun afterADropAQuietRunningJobReopensTheSocketAFewTimesOnly() = runTest {
        val watch = watch().apply { lost() }
        assertTrue(deafWithin(watch, 30_000))
        var more = 0
        while (deafWithin(watch, 600_000)) more++
        assertEquals(3, more)
    }

    @Test
    fun aSocketThatDeliversIsNeverAskedAbout() = runTest {
        val watch = watch().apply { lost() }
        status = "completed"
        val events = launch {
            while (true) {
                watch.heard()
                delay(4_000)
            }
        }
        assertFalse(deafWithin(watch, 600_000))
        assertEquals(0, asked)
        events.cancel()
    }

    @Test
    fun withoutARunNothingIsAsked() = runTest {
        run = null
        assertFalse(deafWithin(watch().apply { lost() }, 600_000))
        assertEquals(0, asked)
    }
}
