package dev.rulz.comfyremote

import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.PlayArrow
import dev.rulz.comfy.client.JobOutput
import dev.rulz.comfy.client.JobPreview
import dev.rulz.comfy.client.JobProgress
import dev.rulz.comfy.client.JobRow
import dev.rulz.comfyremote.ui.TileLabel
import dev.rulz.comfyremote.ui.asksBeforeCancel
import dev.rulz.comfyremote.ui.jobLabel
import dev.rulz.comfyremote.ui.mediaLabel
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Open points of the UI audit (2026-12-30): the notification's Cancel, and tiles marked with text signs. */
class OpenPoints20261230Test {
    private fun run(id: String, phase: JobProgress.Phase = JobProgress.Phase.RUNNING) = PhoneRun(1, JobProgress(id, phase = phase), emptyMap(), 1)

    @Test
    fun theNotificationsCancelAsksForARunningRunOnly() {
        assertTrue(asksBeforeCancel(JobProgress.Phase.RUNNING))
        assertFalse(asksBeforeCancel(JobProgress.Phase.QUEUED))
    }

    @Test
    fun aButtonDrawnWhileWaitingCancelsNothingOnceTheRunHasStarted() {
        assertTrue(cancelsAtOnce(JobProgress.Phase.QUEUED))
        assertFalse(cancelsAtOnce(JobProgress.Phase.RUNNING))
        assertFalse(cancelsAtOnce(JobProgress.Phase.SUCCEEDED))
        assertFalse(cancelsAtOnce(null))
    }

    @Test
    fun theQuestionNamesTheWorkflowAndGoesWhenTheRunIsOver() {
        val open = listOf("other.json" to run("a"), "people/portrait.json" to run("b"))
        assertEquals(CancelAsk("b", "portrait"), cancelAskFor(open, "b"))
        // The run ended, or its server was left: only runs that are not over are listed.
        assertNull(cancelAskFor(open.dropLast(1), "b"))
        assertNull(cancelAskFor(open, null))
    }

    private fun job(status: String, filename: String? = null, content: String? = null) =
        JobRow("j", status, previewOutput = if (filename == null && content == null) null else JobPreview(filename = filename, content = content))

    @Test
    fun videoAndSoundTilesAreSaidInWords() {
        assertEquals(TileLabel("clip.mp4", "Video, clip.mp4", Icons.Filled.PlayArrow), jobLabel(job("completed", "clip.mp4")))
        assertEquals(TileLabel("♪ take.flac", "Sound, take.flac"), jobLabel(job("completed", "take.flac")))
        // The same two on the tiles of one job's results.
        assertEquals("Video, clip.mp4", mediaLabel(JobOutput.File.Kind.VIDEO, "clip.mp4").spoken)
        assertEquals("Sound, take.flac", mediaLabel(JobOutput.File.Kind.AUDIO, "take.flac").spoken)
    }

    @Test
    fun aJobWithoutAFileSaysWhatItIs() {
        assertEquals(TileLabel("", "Failed", Icons.Filled.Close), jobLabel(job("failed")))
        assertEquals(TileLabel("—", "No picture"), jobLabel(job("completed")))
        assertEquals(TileLabel("a cat"), jobLabel(job("completed", content = "a cat")))
        assertEquals(TileLabel("model.safetensors"), jobLabel(job("completed", "model.safetensors")))
    }
}
