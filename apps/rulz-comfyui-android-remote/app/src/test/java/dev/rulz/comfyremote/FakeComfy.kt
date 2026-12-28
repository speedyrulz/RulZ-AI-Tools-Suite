package dev.rulz.comfyremote

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.rulz.comfy.client.ComfyApi
import dev.rulz.comfy.client.ComfyJson
import dev.rulz.comfy.core.ServerAddress
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject

/** The few answers of a ComfyUI server that these tests need, on a local port. */
class FakeComfy : AutoCloseable {
    /** The inputs of node 1 of every job, in the order they came. */
    val sent = CopyOnWriteArrayList<JsonObject>()
    val requests = CopyOnWriteArrayList<String>()
    val history = java.util.concurrent.ConcurrentHashMap<String, String>()

    /** Runs before a job is answered, with its prompt id. */
    @Volatile var onPrompt: (String) -> Unit = {}

    /** Breaks the connection instead of answering a job; [knownAfter] questions later the server knows it. */
    @Volatile var dropAnswer = false
    @Volatile var knownAfter = 0
    private val threads = Executors.newCachedThreadPool { Thread(it).apply { isDaemon = true } }

    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
        executor = threads
        createContext("/", ::handle)
        start()
    }
    val api = ComfyApi(ServerAddress.parse("http://127.0.0.1:${server.address.port}").getOrThrow())

    private fun handle(exchange: HttpExchange) {
        val path = exchange.requestURI.path
        requests += exchange.requestMethod + " " + path
        val body = exchange.requestBody.readBytes().toString(Charsets.UTF_8)
        var status = 200
        val answer =
            when {
                path.startsWith("/userdata/") -> WORKFLOW
                path == "/object_info/Sampler" -> SAMPLER
                path == "/prompt" -> {
                    val job = ComfyJson.parseToJsonElement(body).jsonObject
                    val id = (job.getValue("prompt_id") as JsonPrimitive).content
                    sent += job.getValue("prompt").jsonObject.getValue("1").jsonObject.getValue("inputs").jsonObject
                    onPrompt(id)
                    if (dropAnswer) {
                        exchange.close()
                        return
                    }
                    """{"prompt_id":"$id","number":1}"""
                }
                path.startsWith("/api/jobs/") ->
                    if (knownAfter-- > 0) {
                        status = 404
                        "{}"
                    } else {
                        """{"id":"${path.substringAfterLast('/')}","status":"pending"}"""
                    }
                path.startsWith("/history/") -> path.substringAfterLast('/').let { id -> history[id]?.let { """{"$id":$it}""" } ?: "{}" }
                else -> "{}"
            }.toByteArray()
        exchange.sendResponseHeaders(status, answer.size.toLong())
        exchange.responseBody.use { it.write(answer) }
    }

    override fun close() {
        server.stop(0)
        threads.shutdownNow()
    }

    private companion object {
        const val WORKFLOW = """{"id":"w","nodes":[{"id":1,"type":"Sampler","mode":0,"inputs":[],"outputs":[],"properties":{},
            "widgets_values":[100,"increment","a cat"],"widgets_values_named":{"seed":100,"control_after_generate":"increment","text":"a cat"}}],"links":[],"version":0.4}"""
        const val SAMPLER = """{"Sampler":{"name":"Sampler","display_name":"Sampler","output":[],"output_node":true,"input":{"required":{
            "seed":["INT",{"min":0,"max":1000000,"control_after_generate":true}],"text":["STRING",{"multiline":true}]}}}}"""
    }
}
