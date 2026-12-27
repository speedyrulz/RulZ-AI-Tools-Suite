package dev.rulz.comfy.client

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

class JobProgressTest {
    private val id = "6f1c1f3e-0000-4000-8000-000000000001"

    private fun msg(type: String, json: String) = SocketEvent.Message(type, jsonObjectOf(json))

    private fun JobProgress.feed(vararg events: SocketEvent.Message): JobProgress =
        events.foldIndexed(this) { i, state, e -> state.reduce(e, nowMs = 1000L + i) }

    @Test
    fun aRunGoesFromQueuedToSucceededWithItsOutputs() {
        val state =
            JobProgress(id).feed(
                msg("status", """{"status":{"exec_info":{"queue_remaining":2}}}"""),
                msg("execution_start", """{"prompt_id":"$id","timestamp":1}"""),
                msg("execution_cached", """{"prompt_id":"$id","nodes":["1","2"]}"""),
                msg("executing", """{"prompt_id":"$id","node":"7:3","display_node":"7"}"""),
                msg("progress", """{"prompt_id":"$id","node":"7:3","value":4,"max":20}"""),
            )
        assertEquals(JobProgress.Phase.RUNNING, state.phase)
        assertEquals(2, state.queueRemaining)
        assertEquals("7:3", state.runningNode)
        assertEquals(4 to 20, state.step to state.steps)
        assertEquals(setOf("1", "2"), state.nodesDone)
        assertEquals(1001L, state.startedAtMs)

        val done =
            state.feed(
                msg("executed", """{"prompt_id":"$id","node":"9","display_node":"9","output":{"images":[{"filename":"a_00001_.png","subfolder":"x","type":"output"}],"text":["hello"]}}"""),
                msg("execution_success", """{"prompt_id":"$id"}"""),
            )
        assertEquals(JobProgress.Phase.SUCCEEDED, done.phase)
        assertTrue(done.isFinished)
        assertEquals(
            listOf(
                JobOutput.File("9", OutputFile("a_00001_.png", "x", "output"), JobOutput.File.Kind.IMAGE, slot = "images"),
                JobOutput.Text("9", "hello"),
            ),
            done.outputs,
        )
        assertTrue("7:3" in done.nodesDone && "9" in done.nodesDone)
        assertNull(done.runningNode)
    }

    @Test
    fun otherPromptsAreIgnored() {
        val start = JobProgress(id)
        assertSame(start, start.reduce(msg("execution_start", """{"prompt_id":"someone-else"}"""), 1))
        assertSame(start, start.reduce(msg("progress", """{"prompt_id":"someone-else","value":1,"max":2}"""), 1))
    }

    @Test
    fun aFailureKeepsTheServersMessage() {
        val failed =
            JobProgress(id).feed(
                msg("execution_start", """{"prompt_id":"$id"}"""),
                msg(
                    "execution_error",
                    """{"prompt_id":"$id","node_id":"12","node_type":"VAEDecode","exception_message":"CUDA out of memory\n","exception_type":"torch.OutOfMemoryError","traceback":["a","b"]}""",
                ),
                msg("execution_success", """{"prompt_id":"$id"}"""),
            )
        assertEquals(JobProgress.Phase.FAILED, failed.phase, "nothing changes a finished run")
        assertEquals(JobError("12", "VAEDecode", "CUDA out of memory", "torch.OutOfMemoryError", listOf("a", "b")), failed.error)
    }

    @Test
    fun videoAndComparerOutputsAreRecognised() {
        val outputs =
            JobProgress.parseOutputs(
                "5",
                jsonObjectOf(
                    """{"images":[{"filename":"clip.mp4","subfolder":"","type":"output"}],"animated":[true],
                       "a_images":[{"filename":"a.png","type":"temp"}],"gifs":[{"filename":"g.webm","subfolder":"","type":"output","format":"video/webm"}]}""",
                ),
            )
        assertEquals(
            listOf(JobOutput.File.Kind.VIDEO, JobOutput.File.Kind.IMAGE, JobOutput.File.Kind.VIDEO),
            outputs.map { (it as JobOutput.File).kind },
        )
    }

    @Test
    fun historyFillsInWhatTheSocketMissed() {
        val running = JobProgress(id).feed(msg("execution_start", """{"prompt_id":"$id"}"""))
        assertSame(running, running.reconcile(jsonObjectOf("{}"), 5))
        val history =
            jsonObjectOf(
                """{"$id":{"outputs":{"9":{"images":[{"filename":"b.png","subfolder":"","type":"output"}]}},
                   "status":{"status_str":"success","completed":true,"messages":[["execution_start",{}],["execution_success",{}]]}}}""",
            )
        val done = running.reconcile(history, 5)
        assertEquals(JobProgress.Phase.SUCCEEDED, done.phase)
        assertEquals(1, done.outputs.size)

        // A run served from the cache finished without `executed` events; history has its outputs.
        val cached = running.feed(msg("execution_success", """{"prompt_id":"$id"}"""))
        assertEquals(0, cached.outputs.size)
        assertEquals(1, cached.withHistoryOutputs(history).outputs.size)

        val errored =
            jsonObjectOf(
                """{"$id":{"outputs":{},"status":{"status_str":"error","completed":false,
                   "messages":[["execution_error",{"node_id":"3","node_type":"KSampler","exception_message":"boom","traceback":[]}]]}}}""",
            )
        assertEquals("boom", running.reconcile(errored, 5).error?.message)
    }

    /** The phone may come back hours after the run ended; the server's own times say how long it took. */
    @Test
    fun aRunThatEndedWhileThePhoneWasAwayTookWhatTheServerSays() {
        val id = "p"
        fun ended(how: String) =
            jsonObjectOf(
                """{"$id":{"outputs":{},"status":{"status_str":"${if (how == "execution_success") "success" else "error"}","completed":${how == "execution_success"},
                   "messages":[["execution_start",{"timestamp":5000000}],["$how",{"timestamp":5060000}]]}}}""",
            )
        val twoHours = 7_200_000L
        for (how in listOf("execution_success", "execution_error", "execution_interrupted")) {
            val seen = JobProgress(id, phase = JobProgress.Phase.RUNNING, startedAtMs = 1_000).reconcile(ended(how), 1_000 + twoHours)
            assertEquals(60_000L, seen.finishedAtMs!! - seen.startedAtMs!!, how)
            val unseen = JobProgress(id).reconcile(ended(how), twoHours)
            assertEquals(60_000L, unseen.finishedAtMs!! - unseen.startedAtMs!!, "$how, never seen running")
        }
    }

    @Test
    fun rejectedPromptsNameTheNodeAndInput() {
        val body =
            """{"error":{"type":"prompt_outputs_failed_validation","message":"Prompt outputs failed validation","details":"","extra_info":{}},
               "node_errors":{"7:2":{"errors":[{"type":"value_not_in_list","message":"Value not in list","details":"ckpt_name: 'x' not in [...]","extra_info":{"input_name":"ckpt_name"}}],
               "dependent_outputs":["9"],"class_type":"CheckpointLoaderSimple"}}}"""
        val rejected = PromptRejectedException.from(ComfyHttpException(400, body))!!
        assertEquals("Prompt outputs failed validation", rejected.message)
        assertEquals(listOf(InputProblem("7:2", "CheckpointLoaderSimple", "ckpt_name", "Value not in list", "ckpt_name: 'x' not in [...]")), rejected.problems)
        assertNull(PromptRejectedException.from(ComfyHttpException(500, body)))
    }

    @Test
    fun jobRowsParse() {
        val list =
            ComfyJson.decodeFromString<JobList>(
                """{"jobs":[{"id":"a","status":"in_progress","priority":5,"create_time":10,"outputs_count":0,"workflow_id":"w"},
                   {"id":"b","status":"completed","create_time":9,"outputs_count":1,"preview_output":{"filename":"p.png","subfolder":"","type":"output","nodeId":"3"}}],
                   "pagination":{"total":2}}""",
            )
        assertEquals(listOf(true, false), list.jobs.map { it.isActive })
        assertEquals("p.png", list.jobs[1].previewOutput?.filename)
    }

    @Test
    fun aJobTheServerForgotIsShownAsCancelledWithTheReason() {
        val lost = JobProgress("p").lost(50)
        assertEquals(JobProgress.Phase.INTERRUPTED, lost.phase)
        assertEquals(JobProgress.LOST, lost.error?.message)
        assertEquals(50L, lost.finishedAtMs)
        val cancelled = JobProgress("p").lost(50, cancelledHere = true)
        assertEquals(JobProgress.Phase.INTERRUPTED, cancelled.phase)
        assertEquals(null, cancelled.error, "a job this phone cancelled is just cancelled")
        val done = JobProgress("p", phase = JobProgress.Phase.SUCCEEDED)
        assertEquals(done, done.lost(50), "a finished run stays as it ended")
    }

    @Test
    fun theJobListCanSayThatAQueuedJobIsRunning() {
        val running = JobProgress("p").withStatus("in_progress", 7)
        assertEquals(JobProgress.Phase.RUNNING, running.phase)
        assertEquals(7L, running.startedAtMs)
        assertEquals(JobProgress("p"), JobProgress("p").withStatus("pending", 7))
        val stepping = JobProgress("p", phase = JobProgress.Phase.RUNNING, step = 3, startedAtMs = 1)
        assertEquals(stepping, stepping.withStatus("in_progress", 7))
    }
}
