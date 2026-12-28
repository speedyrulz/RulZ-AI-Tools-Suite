package dev.rulz.comfy.client

import com.sun.net.httpserver.HttpServer
import dev.rulz.comfy.core.ServerAddress
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking

/** Which node definitions are asked for again, checked against a local stand-in server. */
class NodeDefinitionCacheTest {
    private val asked = CopyOnWriteArrayList<String>()

    /** Class -> the name its answer gives it. A class that is not here gets `{}`, as ComfyUI answers for one it does not have. */
    @Volatile private var classes = mapOf("Loader" to "Load", "Sampler" to "Sample")
    @Volatile private var hold: CountDownLatch? = null
    private val threads = Executors.newCachedThreadPool()
    private val server =
        HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
            executor = threads
            createContext("/object_info/") { exchange ->
                val name = exchange.requestURI.path.substringAfterLast('/')
                val title = classes[name]
                asked += name
                hold?.await(20, TimeUnit.SECONDS)
                val answer = (if (title == null) "{}" else """{"$name":{"input":{},"display_name":"$title"}}""").toByteArray()
                exchange.sendResponseHeaders(200, answer.size.toLong())
                exchange.responseBody.use { it.write(answer) }
            }
            start()
        }
    private val cache = NodeDefinitionCache(ComfyApi(ServerAddress.parse("http://127.0.0.1:${server.address.port}").getOrThrow()))

    @AfterTest
    fun stop() {
        hold?.countDown()
        server.stop(0)
        threads.shutdownNow()
    }

    @Test
    fun whatWasFetchedIsKeptAndAFetchReplacesIt() = runBlocking {
        assertEquals(0, cache.kept(listOf("Loader")).size)
        cache.fetch(listOf("Loader", "Sampler"))
        assertEquals(setOf("Loader", "Sampler"), asked.toSet())

        asked.clear()
        assertEquals("Load", cache.kept(listOf("Loader", "Other"))["Loader"]?.displayName)
        assertNull(cache.kept(listOf("Loader", "Other"))["Other"], "never asked for")
        assertNull(cache.kept(listOf("Loader"))["Sampler"], "not asked for now")
        assertEquals(emptyList(), asked.toList(), "looking at what is kept asks nothing")

        classes = mapOf("Loader" to "Load, renamed")
        assertEquals("Load, renamed", cache.fetch(listOf("Loader", "Sampler"))["Loader"]?.displayName)
        assertEquals("Load, renamed", cache.kept(listOf("Loader"))["Loader"]?.displayName)
        assertNull(cache.kept(listOf("Sampler"))["Sampler"], "the server no longer has it")
    }

    @Test
    fun aClassTheServerDoesNotKnowIsAskedForAgain() = runBlocking {
        assertEquals(0, cache.fetch(listOf("Missing")).size)
        assertEquals(0, cache.kept(listOf("Missing")).size)
        classes = mapOf("Missing" to "Installed now")
        assertEquals("Installed now", cache.fetch(listOf("Missing"))["Missing"]?.displayName)
    }

    @Test
    fun nothingIsAskedForNothing() = runBlocking {
        assertEquals(0, cache.fetch(emptyList()).size)
        assertEquals(emptyList(), asked.toList())
    }

    @Test
    fun anAnswerThatWasOnItsWayDuringAClearIsNotKept() = runBlocking {
        cache.fetch(listOf("Loader"))
        cache.clear()
        assertEquals(0, cache.kept(listOf("Loader")).size)

        val latch = CountDownLatch(1)
        hold = latch
        asked.clear()
        val answer = async(Dispatchers.Default) { cache.fetch(listOf("Loader")) }
        val until = System.nanoTime() + 20_000_000_000
        while (asked.isEmpty() && System.nanoTime() < until) Thread.sleep(5)
        assertTrue(asked.isNotEmpty(), "the request reached the server")
        cache.clear()
        latch.countDown()
        assertNotNull(answer.await()["Loader"], "who asked gets the answer")
        assertEquals(0, cache.kept(listOf("Loader")).size, "it may be from before the server's restart")
    }
}
