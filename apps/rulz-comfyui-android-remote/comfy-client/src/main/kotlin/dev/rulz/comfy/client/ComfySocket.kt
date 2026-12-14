package dev.rulz.comfy.client

import dev.rulz.comfy.core.ServerAddress
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.channels.trySendBlocking
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString

/** Everything the ComfyUI socket can tell us, plus connection lifecycle. */
sealed interface SocketEvent {
    /** Socket is open. The server's first `status` message follows and echoes the client id as `sid`. */
    data object Opened : SocketEvent

    /** Any JSON message: `status`, `executing`, `progress`, `progress_state`, `executed`, ... */
    data class Message(val type: String, val data: JsonObject) : SocketEvent {
        val promptId: String? get() = (data["prompt_id"] as? kotlinx.serialization.json.JsonPrimitive)?.contentOrNull
    }

    data class Binary(val frame: BinaryFrame) : SocketEvent

    data class Closed(val code: Int, val reason: String) : SocketEvent
    data class Failed(val error: Throwable, val httpCode: Int?) : SocketEvent
}

/**
 * Opens `/ws?clientId=...` and exposes it as a cold [Flow]. Collecting opens the socket;
 * cancelling the collector closes it. The flow completes after [SocketEvent.Closed] or
 * [SocketEvent.Failed]; callers reconnect by collecting again with the same [clientId], which
 * makes the server resend the currently executing node for jobs this client queued.
 *
 * The first message sent announces `supports_preview_metadata`, so preview frames arrive as
 * [BinaryFrames.PREVIEW_IMAGE_WITH_METADATA] tagged with prompt and node ids.
 */
class ComfySocket(
    private val address: ServerAddress,
    private val http: OkHttpClient = ComfyApi.defaultHttpClient(),
) {
    fun events(clientId: String): Flow<SocketEvent> = callbackFlow {
        val request = Request.Builder().url(address.socketUrl(clientId)).build()
        val listener = object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                webSocket.send(featureFlagsMessage().toString())
                trySendBlocking(SocketEvent.Opened)
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                val msg = runCatching { ComfyJson.parseToJsonElement(text).jsonObject }.getOrNull() ?: return
                val type = msg["type"]?.jsonPrimitive?.contentOrNull ?: return
                val data = when (val d = msg["data"]) {
                    is JsonObject -> d
                    null, JsonNull -> JsonObject(emptyMap())
                    else -> JsonObject(mapOf<String, JsonElement>("value" to d))
                }
                trySendBlocking(SocketEvent.Message(type, data))
            }

            override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                trySend(SocketEvent.Binary(BinaryFrames.decode(bytes.toByteArray())))
            }

            override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                webSocket.close(1000, null)
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                trySendBlocking(SocketEvent.Closed(code, reason))
                close()
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                trySendBlocking(SocketEvent.Failed(t, response?.code))
                close()
            }
        }
        val ws = http.newWebSocket(request, listener)
        awaitClose { ws.close(1000, "client closed") }
    }
    // Buffering policy: JSON events use trySendBlocking, so a slow collector applies backpressure
    // to the socket thread and no status/executed event is ever lost. Preview frames use trySend,
    // so when the buffer is full the newest frame is skipped; the next step's frame replaces it.

    companion object {
        fun featureFlagsMessage(): JsonObject = buildJsonObject {
            put("type", "feature_flags")
            put("data", buildJsonObject { put("supports_preview_metadata", true) })
        }
    }
}
