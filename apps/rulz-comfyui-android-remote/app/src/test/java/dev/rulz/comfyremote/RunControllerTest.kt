package dev.rulz.comfyremote

import android.content.ContentResolver
import dev.rulz.comfy.client.ComfyApi
import dev.rulz.comfy.client.KjPreview
import dev.rulz.comfy.client.SocketEvent
import dev.rulz.comfy.client.jsonObjectOf
import dev.rulz.comfy.core.ServerAddress
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.util.Base64
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import okhttp3.Interceptor
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody

/** The real controller with a stand-in server and one thread in the place of Android's main thread. */
class RunControllerTest {
    /** Every workflow is one Loader node; its definition lists [models]. */
    private class FakeServer : Interceptor {
        val definitionsAsked = CopyOnWriteArrayList<String>()
        @Volatile var models = listOf("a.safetensors")
        /** While set, node definitions are asked for but not answered. */
        @Volatile var hold: CountDownLatch? = null

        override fun intercept(chain: Interceptor.Chain): Response {
            val path = chain.request().url.encodedPath
            val answer =
                when {
                    path.startsWith("/userdata/") -> GRAPH
                    path.startsWith("/object_info/") -> {
                        val list = models.joinToString(",") { "\"$it\"" }
                        definitionsAsked += path.substringAfterLast('/')
                        if (hold?.await(20, TimeUnit.SECONDS) == false) throw IOException("never answered")
                        """{"Loader":{"input":{"required":{"name":[[$list]]}},"output":[],"output_node":true,"display_name":"Load"}}"""
                    }
                    path == "/prompt" -> """{"prompt_id":"ignored","number":1,"node_errors":{}}"""
                    else -> "{}"
                }
            return Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(200).message("OK").body(answer.toResponseBody()).build()
        }
    }

    private val server = FakeServer()
    private val events = MutableSharedFlow<SocketEvent>(extraBufferCapacity = 64)
    private val session =
        Session(
            ComfyApi(ServerAddress.parse("http://127.0.0.1:1").getOrThrow(), OkHttpClient.Builder().addInterceptor(server).build()),
            "client", events, MutableStateFlow(ServerSettings()),
        )
    private val dir: File = Files.createTempDirectory("controller").toFile()
    private val main = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    private val scope = CoroutineScope(main + SupervisorJob())

    @AfterTest
    fun stop() {
        server.hold?.countDown()
        scope.cancel()
        main.close()
        dir.deleteRecursively()
    }

    /** Opens the workflow [path] and does [then] before anything else can happen, as a tap does. */
    private suspend fun open(path: String, then: RunController.() -> Unit = {}): RunController =
        withContext(main) {
            RunController(
                scope, session, path, OverrideStore(File(dir, "values")), LayoutStore(File(dir, "layouts")),
                PhoneFiles(object : ContentResolver(null) {}), File(dir, "previews"),
            ) {}.also(then)
        }

    /** The screen's state as soon as [ready] holds. */
    private suspend fun RunController.until(what: String, ready: (RunUiState) -> Boolean): RunUiState =
        try {
            withTimeout(15_000) { state.first(ready) }
        } catch (e: kotlinx.coroutines.TimeoutCancellationException) {
            throw AssertionError("Never happened: $what. The state is ${state.value}")
        }

    private suspend fun RunController.loaded(): RunUiState = until("the workflow is loaded") { !it.loading }.also { assertNull(it.loadError) }

    private fun choices(state: RunUiState): List<String> = assertNotNull(state.form).fields.single().choices.map { it.toString().trim('"') }

    /** Everything the main thread had to do by now is done. */
    private suspend fun settled() = withContext(main) {}

    // region Node definitions

    @Test
    fun aSecondWorkflowWithTheSameNodesOpensWithoutWaitingForThem() = runBlocking {
        open("a.json").loaded()
        val latch = CountDownLatch(1)
        server.hold = latch
        server.models = listOf("a.safetensors", "new.safetensors")
        val second = open("b.json")
        assertEquals(listOf("a.safetensors"), choices(second.loaded()), "the server has not answered yet")
        // They are still asked for, so a model added since then shows without a reload.
        latch.countDown()
        second.until("the new model is in the list") { "new.safetensors" in choices(it) }
        assertEquals(listOf("Loader", "Loader"), server.definitionsAsked.toList())
    }

    @Test
    fun reusingAPastRunsSettingsDoesNotWaitForTheDefinitionsEither() = runBlocking {
        fun past(model: String) = jsonObjectOf(GRAPH.replace("a.safetensors", model))
        fun models(state: RunUiState) = state.values.values.map { it.toString().trim('"') }
        open("a.json").loaded()
        val latch = CountDownLatch(1)
        server.hold = latch
        // In a workflow that opens for it, and in one that is open.
        val controller = open("b.json") { reuse(past("one.safetensors"), null) }
        assertEquals(listOf("one.safetensors"), models(controller.until("the first run's values are in place") { !it.reusing }))
        withContext(main) { controller.reuse(past("two.safetensors"), null) }
        assertEquals(listOf("two.safetensors"), models(controller.until("the second run's values are in place") { !it.reusing }))
        latch.countDown()
    }

    @Test
    fun reloadShowsNothingOlderThanTheTap() = runBlocking {
        val controller = open("a.json")
        controller.loaded()
        server.models = listOf("a.safetensors", "new.safetensors")
        withContext(main) { controller.reload() }
        assertEquals(listOf("a.safetensors", "new.safetensors"), choices(controller.loaded()))
        settled()
        assertEquals(2, server.definitionsAsked.size, "one request for the opening, one for the reload")
    }

    @Test
    fun anAnswerThatSaysTheSameLeavesTheScreenAlone() = runBlocking {
        open("a.json").loaded()
        val latch = CountDownLatch(1)
        server.hold = latch
        val second = open("b.json")
        val form = second.loaded().form
        withTimeout(15_000) { while (server.definitionsAsked.size < 2) delay(5) }
        latch.countDown()
        repeat(20) {
            delay(10)
            settled()
        }
        assertSame(form, second.state.value.form)
    }

    /** The server may have been restarted with other nodes while the socket was closed. */
    @Test
    fun afterTheSocketWasClosedTheDefinitionsAreWaitedForAgain() = runBlocking {
        val signs = listOf(SocketEvent.Opened, SocketEvent.Closed(1001, "restart"), SocketEvent.Failed(IOException("reset"), null))
        for ((round, event) in signs.withIndex()) {
            // Every round has its own names, so nothing left over from the one before can pass for an answer.
            server.models = listOf("old-$round")
            open("before-$round.json").until("the old list shows") { !it.loading && choices(it) == listOf("old-$round") }
            events.emit(event)
            settled()
            server.models = listOf("new-$round")
            assertEquals(listOf("new-$round"), choices(open("after-$round.json").loaded()), "after $event")
        }
    }

    // endregion
    // region The live preview

    private suspend fun message(type: String, promptId: String?, data: String = "") {
        val id = promptId?.let { "\"prompt_id\":\"$it\"" }
        events.emit(SocketEvent.Message(type, jsonObjectOf("{" + listOfNotNull(id, data.ifEmpty { null }).joinToString(",") + "}")))
    }

    private suspend fun clip() =
        message(KjPreview.EVENT, null, """"node_id":"1","mime":"video/mp4","fps":8,"step":1,"total":4,"w":64,"h":32,"image":"${Base64.getEncoder().encodeToString(ByteArray(64) { 7 })}"""")

    /** Queues [count] runs; their prompt ids in the order they were queued. */
    private suspend fun RunController.queue(count: Int): List<String> {
        loaded()
        withContext(main) {
            setBatchCount(count)
            run()
        }
        return until("$count runs are queued") { s -> !s.queueing && s.runs.size == count }.runs.map { it.progress.promptId }.reversed()
    }

    private suspend fun RunController.untilPreview(what: String, ready: (PreviewFrame?) -> Boolean): PreviewFrame? =
        try {
            withTimeout(15_000) { preview.first(ready) }
        } catch (e: kotlinx.coroutines.TimeoutCancellationException) {
            throw AssertionError("Never happened: $what. The preview is of run ${preview.value?.promptId}")
        }

    @Test
    fun thePreviewGoesWhenItsRunIsOver() = runBlocking {
        for (end in listOf("execution_success", "execution_error", "execution_interrupted")) {
            val controller = open("$end.json")
            val (id) = controller.queue(1)
            message("execution_start", id)
            clip()
            assertNotNull(controller.untilPreview("the preview shows") { it?.promptId == id }?.clip)
            message(end, id)
            controller.untilPreview("the preview is gone after $end") { it == null }
            withContext(main) { controller.close() }
        }
    }

    @Test
    fun theNextRunKeepsItsPreviewWhileOthersEnd() = runBlocking {
        val controller = open("a.json")
        val (first, second) = controller.queue(2)
        message("execution_start", first)
        clip()
        controller.untilPreview("the first run's preview shows") { it?.promptId == first }
        message("execution_success", first)
        message("execution_start", second)
        clip()
        controller.untilPreview("the second run's preview shows") { it?.promptId == second }
        // The first run's end may be told again, and its outputs arrive later.
        message("execution_success", first)
        message("status", null, """"status":{"exec_info":{"queue_remaining":1}}""")
        controller.until("the status has arrived") { it.runs.first().progress.queueRemaining == 1 }
        settled()
        assertEquals(second, controller.preview.value?.promptId)
    }

    @Test
    fun aFrameThatIsReadyOnlyAfterTheEndIsNotKept() = runBlocking {
        val controller = open("a.json")
        val (id) = controller.queue(1)
        // All at once: the clip is still being written when the run's end is handled.
        withContext(main) {
            message("execution_start", id)
            clip()
            message("execution_success", id)
        }
        controller.until("the run is over") { it.runs.single().progress.isFinished }
        withTimeout(15_000) { while (File(dir, "previews").walk().none { it.name.endsWith(".mp4") }) delay(5) }
        repeat(20) {
            delay(10)
            settled()
            assertTrue(controller.preview.value == null, "nobody shows it, and nothing would take it away any more")
        }
    }

    // endregion

    private companion object {
        const val GRAPH =
            """{"id":"wf","nodes":[{"id":1,"type":"Loader","mode":0,"inputs":[],"outputs":[],"properties":{},"widgets_values":["a.safetensors"],"widgets_values_named":{"name":"a.safetensors"}}],"links":[]}"""
    }
}
