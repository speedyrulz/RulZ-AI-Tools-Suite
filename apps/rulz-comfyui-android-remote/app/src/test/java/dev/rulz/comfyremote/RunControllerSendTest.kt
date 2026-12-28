package dev.rulz.comfyremote

import android.content.ContentResolver
import dev.rulz.comfy.client.JobProgress
import dev.rulz.comfy.client.SocketEvent
import dev.rulz.comfy.client.jsonObjectOf
import dev.rulz.comfy.core.workflow.ValueKey
import java.io.File
import java.util.concurrent.Executors
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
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
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonPrimitive

/** The real controller of a run screen against a local stand-in server, on one thread that plays the app's main thread. */
class RunControllerSendTest {
    private val seed = ValueKey(null, "1", "seed")
    private val text = ValueKey(null, "1", "text")

    private class Phone(val server: FakeComfy, val folder: File, val scope: CoroutineScope) {
        val events = MutableSharedFlow<SocketEvent>()
        val session = Session(server.api, "client", events, MutableStateFlow(ServerSettings()))

        suspend fun open(): RunController {
            val controller = RunController(scope, session, "one.json", OverrideStore(File(folder, "overrides")), LayoutStore(File(folder, "layouts")),
                PhoneFiles(object : ContentResolver(null) {}), File(folder, "cache")) {}
            controller.until { !it.loading }
            assertNull(controller.state.value.loadError)
            events.subscriptionCount.first { it > 0 }
            return controller
        }

        suspend fun event(type: String, data: String) = events.emit(SocketEvent.Message(type, jsonObjectOf(data)))
    }

    private fun phone(test: suspend Phone.() -> Unit) = runBlocking {
        val main = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val folder = kotlin.io.path.createTempDirectory("comfyremote").toFile()
        val scope = CoroutineScope(SupervisorJob() + main)
        try {
            FakeComfy().use { server -> withContext(main) { Phone(server, folder, scope).test() } }
        } finally {
            scope.cancel()
            main.close()
            folder.deleteRecursively()
        }
    }

    /** Presses Run and waits until every run has been sent. */
    private suspend fun RunController.runAndWait() {
        run()
        until { !it.queueing }
    }

    @Test
    fun aValueTypedWhileARunIsBeingSentIsKept() = phone {
        val controller = open()
        // Typed on the phone while the server is still busy with the request.
        server.onPrompt = { runBlocking(scope.coroutineContext) { controller.setValue(seed, JsonPrimitive(777)) } }
        controller.runAndWait()
        assertEquals<JsonElement?>(JsonPrimitive(777), controller.state.value.values[seed])
        server.onPrompt = {}
        controller.runAndWait()
        assertEquals(listOf(100, 777).map(::JsonPrimitive), server.sent.map { it["seed"] })
        assertEquals<JsonElement?>(JsonPrimitive(778), controller.state.value.values[seed], "an untouched seed still moves on")
    }

    @Test
    fun aPastRunLoadedWhileARunIsBeingSentStaysAsItWas() = phone {
        val controller = open()
        val past = jsonObjectOf(
            """{"nodes":[{"id":1,"type":"Sampler","mode":0,"widgets_values_named":{"seed":100,"control_after_generate":"increment","text":"a dog"}}],"links":[]}""",
        )
        server.onPrompt = {
            runBlocking(scope.coroutineContext) {
                controller.reuse(past, null)
                controller.until { it.info != null }
            }
        }
        controller.runAndWait()
        assertEquals<Map<ValueKey, JsonElement>>(mapOf(text to JsonPrimitive("a dog")), controller.state.value.values, "the past run had the same seed, and is to be run again with it")
    }

    @Test
    fun runsThatAreNotOverAreNeverForgotten() = phone {
        val controller = open()
        controller.setBatchCount(32)
        controller.runAndWait()
        assertEquals((32 downTo 1).toList(), controller.state.value.runs.map { it.number })
        for (id in controller.promptIds()) event("execution_success", """{"prompt_id":"$id"}""")
        controller.setBatchCount(1)
        controller.runAndWait()
        assertEquals((33 downTo 14).toList(), controller.state.value.runs.map { it.number }, "of the finished ones only the newest are kept")
    }

    @Test
    fun resultsMadeWhileThePhoneWasAwayAreFilledInWhenTheRunEnds() = phone {
        val controller = open()
        controller.runAndWait()
        val id = controller.promptIds().single()
        event("execution_start", """{"prompt_id":"$id"}""")
        // The connection was away while node 8 saved its picture.
        events.emit(SocketEvent.Opened)
        // What it asks the server then comes too early to see the results.
        withTimeout(10_000) { while (server.requests.none { it == "GET /api/jobs/$id" }) delay(10) }
        event("executed", """{"prompt_id":"$id","node":"9","output":{"images":[{"filename":"late.png"}]}}""")
        server.history[id] =
            """{"outputs":{"8":{"images":[{"filename":"early.png"}]},"9":{"images":[{"filename":"late.png"}]}},"status":{"status_str":"success","completed":true,"messages":[]}}"""
        event("execution_success", """{"prompt_id":"$id"}""")
        controller.until { it.runs.single().progress.outputs.size == 2 }
        assertEquals(JobProgress.Phase.SUCCEEDED, controller.state.value.runs.single().progress.phase)
    }

    @Test
    fun aJobWhoseAnswerWasLostIsFollowedEvenIfTheServerListsItLate() = phone {
        val controller = open()
        server.dropAnswer = true
        server.knownAfter = 1
        controller.runAndWait()
        assertEquals(1, server.sent.size)
        assertNull(controller.state.value.queueError)
        assertTrue(controller.state.value.runs.single().accepted)
    }

    @Test
    fun aValueTypedJustBeforeAReloadIsKept() = phone {
        val controller = open()
        controller.setValue(text, JsonPrimitive("a long new prompt"))
        controller.reload()
        controller.until { !it.loading }
        assertEquals<JsonElement?>(JsonPrimitive("a long new prompt"), controller.state.value.values[text])
    }

    @Test
    fun aValueTypedJustBeforeLeavingTheServerIsSaved() = phone {
        val controller = open()
        controller.setValue(text, JsonPrimitive("typed last"))
        controller.close()
        val saved = storeFile(File(folder, "overrides"), session.serverKey, "one.json")
        withTimeout(10_000) { while (!saved.exists()) delay(20) }
        assertEquals<JsonElement?>(JsonPrimitive("typed last"), open().state.value.values[text])
    }

    /** Several shared files, one of which cannot be sent: the others that were not sent must stay on offer. */
    @Test
    fun anUploadThatFailsHalfwaySaysWhatWasSent() = runBlocking {
        val result = sendInOrder(listOf("a", "b", "c", "d")) { index, file -> if (index == 2) error("disk full") else "$file.png" }
        assertEquals(listOf("a", "b"), result.sent)
        assertEquals(listOf("a.png", "b.png"), result.paths)
        assertEquals("Upload failed after 2 of 4 files: disk full", result.notice)
        val whole = sendInOrder(listOf("a")) { _, file -> file }
        assertEquals(listOf("a"), whole.sent)
        assertNull(whole.notice)
    }
}

/** Waits for the screen's state; fails after a while instead of hanging. */
private suspend fun RunController.until(done: (RunUiState) -> Boolean) = withTimeout(20_000) { state.first(done) }
