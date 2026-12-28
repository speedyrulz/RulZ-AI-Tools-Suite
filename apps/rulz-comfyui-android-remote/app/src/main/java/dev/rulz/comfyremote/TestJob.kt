package dev.rulz.comfyremote

import dev.rulz.comfy.client.ComfyApi
import dev.rulz.comfy.client.SocketEvent
import dev.rulz.comfy.client.jsonObjectOf
import java.util.UUID
import kotlin.random.Random
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull

/**
 * The connection test: a 2-node job (Empty Image -> Preview Image) that loads no models and finishes
 * in milliseconds once it reaches the front of the queue. It exercises the event path and the
 * thumbnail URL. It does not sample, so it produces no live preview frames. [show] gets the state
 * to put on the screen.
 */
internal class TestJob(private val show: (String) -> Unit) {
    var promptId: String? = null
        private set
    private var over = false

    /**
     * Queues the job. Its id is chosen here, before the request: the job is so short that its
     * events can arrive before the answer to the request does.
     */
    suspend fun queue(api: ComfyApi, clientId: String): String {
        val id = UUID.randomUUID().toString()
        promptId = id
        over = false
        show("Queueing")
        val color = Random.nextInt(0, 0xFFFFFF) // a new value each time, so the result is never cached
        val prompt = jsonObjectOf(
            """{"1":{"class_type":"EmptyImage","inputs":{"width":256,"height":256,"batch_size":1,"color":$color}},
               "2":{"class_type":"PreviewImage","inputs":{"images":["1",0]}}}"""
        )
        api.queuePrompt(prompt, clientId, promptId = id)
        if (promptId == id && !over) show("Queued (${id.take(8)}), waiting for its turn")
        return id
    }

    fun onMessage(message: SocketEvent.Message) {
        if (message.promptId == null || message.promptId != promptId) return
        when (message.type) {
            "execution_success" -> end("Finished")
            "execution_error" -> end("Failed: ${(message.data["exception_message"] as? JsonPrimitive)?.contentOrNull}")
        }
    }

    private fun end(text: String) {
        over = true
        show(text)
    }
}
