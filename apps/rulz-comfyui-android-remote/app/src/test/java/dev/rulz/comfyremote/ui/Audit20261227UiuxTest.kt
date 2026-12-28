package dev.rulz.comfyremote.ui

import dev.rulz.comfy.client.JobRow
import dev.rulz.comfy.client.WorkflowFile
import dev.rulz.comfyremote.LibraryState
import dev.rulz.comfyremote.QueueState
import java.math.BigDecimal
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** What the screens say when something is unknown, refused or missing (UI and UX audit, 2026-12-27). */
class Audit20261227UiuxTest {
    @Test
    fun aNumberThatCannotBeUsedSaysWhichValueRunsTake() {
        assertEquals("A whole number from 1 to 200. Until then runs use 20.", numberProblem(true, BigDecimal.ONE, BigDecimal(200), "20"))
        assertEquals("A number of at least 0.5. Until then runs use 1.0.", numberProblem(false, BigDecimal("0.5"), null, "1.0"))
        assertEquals("A whole number.", numberProblem(true, null, null, ""), "no value yet, so none is named")
    }

    @Test
    fun aFieldIsSpokenWithItsNameAndItsValue() {
        assertEquals("steps, 20", spokenField("steps", "20"))
        assertEquals("steps", spokenField("steps", ""))
    }

    @Test
    fun theQueueIsOnlyCalledEmptyWhenThatIsKnown() {
        assertEquals("Nothing running or waiting", activeHeader(QueueState()))
        assertNull(activeHeader(QueueState(loading = true)), "the first load is not over")
        assertNull(activeHeader(QueueState(error = "Timed out")), "the load failed")
        val job = JobRow(id = "a", status = "in_progress")
        assertEquals("Running and waiting (1)", activeHeader(QueueState(error = "Timed out", active = listOf(job))))
    }

    @Test
    fun aFailedFirstLoadDoesNotCallTheWorkflowListEmpty() {
        val file = WorkflowFile(path = "a.json", size = 1, modified = 1)
        assertTrue(listIsKnown(LibraryState()))
        assertFalse(listIsKnown(LibraryState(loading = true)))
        assertFalse(listIsKnown(LibraryState(error = "Timed out")))
        assertTrue(listIsKnown(LibraryState(error = "Timed out", files = listOf(file))), "a search in the list from before can still find nothing")
    }

    @Test
    fun theConnectedMarkFollowsTheConnection() {
        assertTrue(isConnectedTo("my-pc.tailnet.ts.net", "https://my-pc.tailnet.ts.net"))
        assertTrue(isConnectedTo(" https://My-PC.tailnet.ts.net/ ", "https://my-pc.tailnet.ts.net"))
        assertFalse(isConnectedTo("other.tailnet.ts.net", "https://my-pc.tailnet.ts.net"))
        assertFalse(isConnectedTo("my-pc.tailnet.ts.net", null))
    }

    @Test
    fun aPictureThatFailedToLoadIsNotNamedByACutOffWord() {
        assertEquals("Could not load", missingImageText("Result", failed = true))
        assertEquals("—", missingImageText("Result", failed = false))
        assertEquals("—", missingImageText(null, failed = false))
        assertEquals("PNG", missingImageText("out/ComfyUI_00001_.png", failed = true))
    }
}
