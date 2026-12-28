package dev.rulz.comfyremote

import dev.rulz.comfy.client.ComfyHttpException
import dev.rulz.comfy.client.JobRow
import dev.rulz.comfy.client.SocketEvent
import dev.rulz.comfy.client.jsonObjectOf
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking

/** Parts of [AppViewModel] that work without Android. */
class ConnectionTest {
    /** The test job takes milliseconds, so the events that end it can come before the answer that it was queued. */
    @Test
    fun theTestJobIsFinishedEvenWhenItsEventsOvertakeTheAnswer() = FakeComfy().use { server ->
        val shown = ArrayList<String>()
        val job = TestJob { shown += it }
        server.onPrompt = { id -> job.onMessage(SocketEvent.Message("execution_success", jsonObjectOf("""{"prompt_id":"$id"}"""))) }
        val id = runBlocking { job.queue(server.api, "client") }
        assertEquals(id, job.promptId)
        assertEquals("Finished", shown.last())

        server.onPrompt = {}
        runBlocking { job.queue(server.api, "client") }
        assertTrue(shown.last().startsWith("Queued ("))
        job.onMessage(SocketEvent.Message("execution_success", jsonObjectOf("""{"prompt_id":"$id"}""")))
        assertTrue(shown.last().startsWith("Queued ("), "an event of the job before it")
    }

    @Test
    fun aFileThatIsGoneIsNotAConnectionProblem() {
        val gone = ComfyHttpException(404, "")
        assertFalse("ComfyUI" in friendlyError(gone))
        assertTrue("doesn't look like ComfyUI" in connectError(gone))
        assertEquals(friendlyError(ComfyHttpException(403, "")), connectError(ComfyHttpException(403, "")))
    }

    @Test
    fun theQueueListsEachJobOnceInRunningOrder() {
        val rows = listOf(JobRow("c", "pending", 3.0), JobRow("b", "pending", 2.0), JobRow("b", "pending", 4.0), JobRow("a", "in_progress", 1.0))
        assertEquals(listOf("a", "b", "c"), queueOrder(rows).map { it.id })
    }
}
