package dev.rulz.comfy.client

import com.sun.net.httpserver.HttpServer
import dev.rulz.comfy.core.ServerAddress
import java.net.InetSocketAddress
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking

/** The free-memory request has the two flags ComfyUI's `/free` reads, and an empty answer is fine. */
class FreeTest {
    @Test
    fun freeSendsBothFlags() = runBlocking {
        var received = ""
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/free") { exchange ->
            received = exchange.requestBody.readBytes().toString(Charsets.UTF_8)
            exchange.sendResponseHeaders(200, -1)
            exchange.close()
        }
        server.start()
        try {
            val api = ComfyApi(ServerAddress.parse("http://127.0.0.1:${server.address.port}").getOrThrow())
            api.free(unloadModels = true, freeMemory = false)
            assertEquals("""{"unload_models":true,"free_memory":false}""", received)
        } finally {
            server.stop(0)
        }
    }
}

/** The upload request has the shape ComfyUI's `/upload/image` reads, checked against a local stand-in server. */
class UploadTest {
    @Test
    fun aStreamedUploadSendsTheFileAndReturnsTheServerPath() = runBlocking {
        var received = ""
        var contentType = ""
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/upload/image") { exchange ->
            contentType = exchange.requestHeaders.getFirst("Content-Type").orEmpty()
            received = exchange.requestBody.readBytes().toString(Charsets.ISO_8859_1)
            val answer = """{"name":"photo (1).heic","subfolder":"","type":"input","asset":{"id":"x"}}""".toByteArray()
            exchange.sendResponseHeaders(200, answer.size.toLong())
            exchange.responseBody.use { it.write(answer) }
        }
        server.start()
        try {
            val api = ComfyApi(ServerAddress.parse("http://127.0.0.1:${server.address.port}").getOrThrow())
            val bytes = ByteArray(300_000) { (it % 251).toByte() }
            val path = api.uploadInput("photo.heic", "image/heic", -1) { bytes.inputStream() }
            assertEquals("photo (1).heic", path, "the server may rename the file; its answer is what the combo needs")
            assertTrue(contentType.startsWith("multipart/form-data"))
            assertTrue("name=\"image\"; filename=\"photo.heic\"" in received)
            assertTrue("Content-Type: image/heic" in received)
            assertTrue("name=\"type\"\r\nContent-Length: 5\r\n\r\ninput" in received || "name=\"type\"\r\n\r\ninput" in received)
            assertTrue(bytes.toString(Charsets.ISO_8859_1) in received, "every byte arrives")
        } finally {
            server.stop(0)
        }
    }
}

/** A request whose caller went away is given up at once, not left to run to its end or its timeout. */
class CancelTest {
    @Test
    fun cancellingTheCallerCancelsTheRequest() = runBlocking {
        val release = java.util.concurrent.CountDownLatch(1)
        val reached = java.util.concurrent.CountDownLatch(1)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.executor = java.util.concurrent.Executors.newCachedThreadPool()
        server.createContext("/system_stats") { exchange ->
            reached.countDown()
            // A server that has taken the request and then says nothing.
            release.await(20, java.util.concurrent.TimeUnit.SECONDS)
            exchange.close()
        }
        server.start()
        try {
            val api = ComfyApi(ServerAddress.parse("http://127.0.0.1:${server.address.port}").getOrThrow())
            val started = System.nanoTime()
            // On another thread: this one is about to wait on a latch.
            var thrown: Throwable? = null
            val request = launch(Dispatchers.Default) { thrown = runCatching { api.systemStats() }.exceptionOrNull() }
            assertTrue(reached.await(10, java.util.concurrent.TimeUnit.SECONDS), "the request reached the server")
            request.cancelAndJoin()
            val tookMs = (System.nanoTime() - started) / 1_000_000
            assertTrue(tookMs < 5_000, "the cancelled request returned after $tookMs ms instead of waiting for the server")
            // Not the IOException("Canceled") the cancelled call ends with: callers tell a cancelled
            // request from a failed one by this, and would report an error nobody should see.
            assertTrue(thrown is CancellationException, "the caller saw $thrown")
        } finally {
            release.countDown()
            server.stop(0)
        }
    }

    @Test
    fun aRequestThatFailsWithoutBeingCancelledKeepsItsOwnError() = runBlocking {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/system_stats") { exchange ->
            val answer = "no such thing".toByteArray()
            exchange.sendResponseHeaders(404, answer.size.toLong())
            exchange.responseBody.use { it.write(answer) }
        }
        server.start()
        val port = server.address.port
        try {
            val api = ComfyApi(ServerAddress.parse("http://127.0.0.1:$port").getOrThrow())
            val refused = runCatching { api.systemStats() }.exceptionOrNull()
            assertTrue(refused is ComfyHttpException && refused.code == 404 && refused.body == "no such thing", "the caller saw $refused")
        } finally {
            server.stop(0)
        }
        // Nothing listens there any more.
        val gone = runCatching { ComfyApi(ServerAddress.parse("http://127.0.0.1:$port").getOrThrow()).systemStats() }.exceptionOrNull()
        assertTrue(gone is java.io.IOException, "the caller saw $gone")
    }
}
