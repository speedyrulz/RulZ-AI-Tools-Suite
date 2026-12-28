package dev.rulz.comfy.client

import com.sun.net.httpserver.HttpServer
import dev.rulz.comfy.core.ServerAddress
import dev.rulz.comfy.core.workflow.ConversionResult
import dev.rulz.comfy.core.workflow.PromptBuilder
import dev.rulz.comfy.core.workflow.Workflow
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking

/** What the client does when the server or the connection does not play along, against local stand-ins. */
class ComfyApiTest {
    /** Answers with status and body by path. */
    private fun serving(answer: (path: String) -> Pair<Int, String>, test: suspend (ComfyApi) -> Unit) {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { exchange ->
            val (status, text) = answer(exchange.requestURI.path)
            val bytes = text.toByteArray()
            exchange.sendResponseHeaders(status, if (bytes.isEmpty()) -1 else bytes.size.toLong())
            exchange.responseBody.use { if (bytes.isNotEmpty()) it.write(bytes) }
        }
        server.start()
        try {
            runBlocking { test(ComfyApi(ServerAddress.parse("http://127.0.0.1:${server.address.port}").getOrThrow())) }
        } finally {
            server.stop(0)
        }
    }

    /** A connection that breaks after the server has read the job must not make OkHttp send the job again. */
    @Test
    fun aJobIsSentOnceWhenTheConnectionBreaksBeforeTheAnswer() {
        val posts = AtomicInteger()
        ServerSocket(0, 50, InetAddress.getByName("127.0.0.1")).use { server ->
            thread(isDaemon = true) {
                while (true) {
                    val client = runCatching { server.accept() }.getOrNull() ?: break
                    thread(isDaemon = true) {
                        client.use {
                            val input = it.getInputStream()
                            while (true) {
                                val head = StringBuilder()
                                while (!head.endsWith("\r\n\r\n")) head.append(input.read().also { c -> if (c < 0) return@thread }.toChar())
                                val length = Regex("(?i)content-length: (\\d+)").find(head)?.groupValues?.get(1)?.toInt() ?: 0
                                repeat(length) { input.read() }
                                if (head.startsWith("POST")) {
                                    // The first time the connection goes away; a second copy would be accepted.
                                    if (posts.incrementAndGet() == 1) return@thread
                                }
                                val body = """{"prompt_id":"p"}"""
                                client.getOutputStream().apply { write("HTTP/1.1 200 OK\r\nContent-Length: ${body.length}\r\n\r\n$body".toByteArray()); flush() }
                            }
                        }
                    }
                }
            }
            runBlocking {
                val api = ComfyApi(ServerAddress.parse("http://127.0.0.1:${server.localPort}").getOrThrow())
                api.features() // so that the job goes over a connection that was used before
                assertFailsWith<java.io.IOException> { api.queuePrompt(jsonObjectOf("{}"), "c", promptId = "p") }
            }
        }
        assertEquals(1, posts.get())
    }

    @Test
    fun aNodeTheServerCannotDescribeIsLeftOutAndNamed() = serving({ path ->
        when (path) {
            "/object_info/Good" -> 200 to """{"Good":{"name":"Good","display_name":"Good","input":{"required":{}},"output":[]}}"""
            else -> 500 to "Internal Server Error"
        }
    }) { api ->
        val definitions = api.nodeDefinitions(listOf("Good", "Broken"))
        assertEquals(1, definitions.size)
        assertEquals(setOf("Broken"), definitions.broken)

        fun workflow(mode: Int) = Workflow.parse("""{"nodes":[{"id":1,"type":"Good","mode":0},{"id":2,"type":"Broken","mode":$mode}],"links":[]}""")
        assertTrue(PromptBuilder(definitions).build(workflow(mode = 2)) is ConversionResult.Success, "muted, the broken node does not matter")
        val refused = PromptBuilder(definitions).build(workflow(mode = 0)) as ConversionResult.Refused
        assertTrue("\"Broken\", which the server could not describe" in refused.problems.single().message)
    }

    /** A proxy such as `tailscale serve` answers 502 while ComfyUI is away; that says nothing about a node. */
    @Test
    fun aServerThatIsAwayIsStillAnError() = serving({ 502 to "Bad Gateway" }) { api ->
        assertEquals(502, assertFailsWith<ComfyHttpException> { api.nodeDefinitions(listOf("Good")) }.code)
    }

    /** ComfyUI makes the workflows folder with the first save, and answers 404 for it until then. */
    @Test
    fun aServerWithoutSavedWorkflowsHasAnEmptyList() = serving({ 404 to "Directory not found" }) { api ->
        assertEquals(emptyList(), api.listWorkflows())
    }
}
