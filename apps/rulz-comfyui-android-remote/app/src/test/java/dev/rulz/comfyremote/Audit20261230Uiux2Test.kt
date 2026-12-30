package dev.rulz.comfyremote

import android.content.ContentResolver
import dev.rulz.comfy.client.ComfyApi
import dev.rulz.comfy.client.JobProgress
import dev.rulz.comfy.client.SocketEvent
import dev.rulz.comfy.client.jsonObjectOf
import dev.rulz.comfy.core.ServerAddress
import dev.rulz.comfyremote.ui.asksBeforeCancel
import dev.rulz.comfyremote.ui.galleryFooter
import dev.rulz.comfyremote.ui.messageRow
import dev.rulz.comfyremote.ui.nothingToPick
import dev.rulz.comfyremote.ui.previewFrames
import dev.rulz.comfyremote.ui.searchFiles
import dev.rulz.comfyremote.ui.switchWarning
import java.io.File
import java.nio.file.Files
import java.util.concurrent.Executors
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.JsonPrimitive
import okhttp3.Interceptor
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody

/** UI and UX audit, second pass (2026-12-30): a failed cancel, undo of a replaced form, and wording. */
class Audit20261230Uiux2Test {
    /** One Loader node. It accepts a job, then refuses to cancel it and no longer knows it. */
    private class Server : Interceptor {
        override fun intercept(chain: Interceptor.Chain): Response {
            val path = chain.request().url.encodedPath
            var code = 200
            val answer =
                when {
                    path.startsWith("/userdata/") -> graph("a.safetensors")
                    path.startsWith("/object_info/") ->
                        """{"Loader":{"input":{"required":{"name":[["a.safetensors","b.safetensors"]]}},"output":[],"output_node":true,"display_name":"Load"}}"""
                    path == "/prompt" -> """{"prompt_id":"ignored","number":1,"node_errors":{}}"""
                    path.endsWith("/cancel") -> "{}".also { code = 500 }
                    path.startsWith("/api/jobs/") -> "{}".also { code = 404 }
                    else -> "{}"
                }
            return Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(code).message("x").body(answer.toResponseBody()).build()
        }
    }

    private val session =
        Session(
            ComfyApi(ServerAddress.parse("http://127.0.0.1:1").getOrThrow(), OkHttpClient.Builder().addInterceptor(Server()).build()),
            "client", MutableSharedFlow<SocketEvent>(), MutableStateFlow(ServerSettings()),
        )
    private val dir: File = Files.createTempDirectory("uiux2").toFile()
    private val main = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    private val scope = CoroutineScope(main + SupervisorJob())

    @AfterTest
    fun stop() {
        scope.cancel()
        main.close()
        dir.deleteRecursively()
    }

    private suspend fun open(): RunController =
        withContext(main) {
            RunController(
                scope, session, "a.json", OverrideStore(File(dir, "values")), LayoutStore(File(dir, "layouts")),
                PhoneFiles(object : ContentResolver(null) {}), File(dir, "previews"),
            ) {}
        }.also { controller -> controller.until { !it.loading } }

    private suspend fun RunController.until(ready: (RunUiState) -> Boolean): RunUiState = withTimeout(15_000) { state.first(ready) }

    private fun values(state: RunUiState) = state.values.values.map { (it as JsonPrimitive).content }

    private suspend fun RunController.type(value: String) =
        withContext(main) { setValue(state.value.form!!.fields.single().key, JsonPrimitive(value)) }

    @Test
    fun aRunWhoseCancelFailedIsNotTakenForCancelled() = runBlocking {
        val controller = open()
        withContext(main) { controller.run() }
        val id = controller.until { !it.queueing && it.runs.size == 1 }.runs.single().progress.promptId
        withContext(main) { controller.cancel(id) }
        val run = controller.until { it.runs.single().progress.isFinished }.runs.single()
        assertEquals(JobProgress.Phase.INTERRUPTED, run.progress.phase)
        // The server lost it by itself; that must not pass for the cancel that failed.
        assertTrue(run.progress.error != null, "it was marked as cancelled although the cancel failed")
        assertTrue(controller.state.value.queueError.orEmpty().startsWith("Cancel failed: "))
    }

    @Test
    fun resettingAllValuesCanBeUndone() = runBlocking {
        val controller = open()
        controller.type("b.safetensors")
        withContext(main) { controller.resetAll() }
        assertEquals(emptyList(), values(controller.state.value))
        assertTrue(controller.state.value.canUndo)
        assertEquals("All values are back to the server's.", controller.state.value.info)
        withContext(main) { controller.undo() }
        assertEquals(listOf("b.safetensors"), values(controller.state.value))
        assertFalse(controller.state.value.canUndo)
        assertNull(controller.state.value.info)
    }

    @Test
    fun resettingWithNothingChangedOffersNoUndo() = runBlocking {
        val controller = open()
        withContext(main) { controller.resetAll() }
        assertFalse(controller.state.value.canUndo)
        assertNull(controller.state.value.info)
    }

    @Test
    fun reusingAPastRunsSettingsCanBeUndoneAndSaysOneValueDiffers() = runBlocking {
        val controller = open()
        controller.type("typed.safetensors")
        withContext(main) { controller.reuse(jsonObjectOf(graph("b.safetensors")), null) }
        val reused = controller.until { !it.reusing }
        assertEquals(listOf("b.safetensors"), values(reused))
        assertEquals("Loaded the settings of the run: 1 value differs from the server's file.", reused.info)
        assertTrue(reused.canUndo)
        withContext(main) { controller.undo() }
        assertEquals(listOf("typed.safetensors"), values(controller.state.value))
    }

    @Test
    fun anEditAfterwardsWithdrawsTheUndo() = runBlocking {
        val controller = open()
        controller.type("b.safetensors")
        withContext(main) { controller.resetAll() }
        controller.type("typed.safetensors")
        assertFalse(controller.state.value.canUndo, "undo would throw away what was just typed")
        withContext(main) { controller.undo() }
        assertEquals(listOf("typed.safetensors"), values(controller.state.value))
    }

    @Test
    fun aRunThatChangesNoValueKeepsTheUndo() = runBlocking {
        val controller = open()
        controller.type("b.safetensors")
        withContext(main) { controller.resetAll() }
        withContext(main) { controller.run() }
        controller.until { !it.queueing && it.runs.size == 1 }
        assertTrue(controller.state.value.canUndo)
        withContext(main) { controller.undo() }
        assertEquals(listOf("b.safetensors"), values(controller.state.value))
    }

    @Test
    fun aNewMessageIsFoundBelowTheOtherCards() {
        val state = RunUiState(loading = false, info = "All values are back.", queueError = "Refused", uploading = "Uploading", notice = "Upload failed")
        // The live card is 0, what changed is 1.
        assertEquals(1, messageRow("info", state, shared = false))
        assertEquals(2, messageRow("queueError", state, shared = false))
        assertEquals(3, messageRow("queueError", state, shared = true))
        assertEquals(4, messageRow("notice", state, shared = false))
        assertEquals(1, messageRow("notice", RunUiState(loading = false, notice = "Upload failed"), shared = false))
    }

    @Test
    fun onlyARunningJobIsAskedAboutBeforeItIsCancelled() {
        assertTrue(asksBeforeCancel("in_progress"))
        assertFalse(asksBeforeCancel("pending"))
    }

    @Test
    fun countsOfOneAreSingular() {
        assertEquals("1 preview frame", previewFrames(1))
        assertEquals("4 preview frames", previewFrames(4))
        assertEquals("Search 1 file", searchFiles(1))
        assertEquals("Search 2 files", searchFiles(2))
        assertTrue(galleryFooter(1).startsWith("1 job. "))
        assertTrue(galleryFooter(2).startsWith("2 jobs. "))
        assertEquals("Switching stops following the run in progress. It keeps running on its server.", switchWarning(1))
        assertEquals("Switching stops following the 3 runs in progress. They keep running on their server.", switchWarning(3))
    }

    @Test
    fun aListWithNothingToPickSaysWhy() {
        assertEquals("Nothing matches \"flux\".", nothingToPick(" flux ", total = 5, shown = 0))
        assertEquals("No files on the server.", nothingToPick("", total = 0, shown = 0))
        assertNull(nothingToPick("", total = 5, shown = 5))
    }

    private companion object {
        fun graph(model: String) =
            """{"id":"wf","nodes":[{"id":1,"type":"Loader","mode":0,"inputs":[],"outputs":[],"properties":{},"widgets_values":["$model"],"widgets_values_named":{"name":"$model"}}],"links":[]}"""
    }
}
