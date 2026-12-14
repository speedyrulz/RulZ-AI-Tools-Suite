package dev.rulz.comfy.client

import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Decoded binary WebSocket frame. Layout, from ComfyUI `protocol.py` and `server.py`:
 * every frame starts with a big-endian u32 event type.
 *
 * - 1 `PREVIEW_IMAGE`: u32 format (1 = JPEG, 2 = PNG), then the image bytes.
 * - 3 `TEXT`: u32 node-id length, node-id UTF-8, then UTF-8 text.
 * - 4 `PREVIEW_IMAGE_WITH_METADATA`: u32 JSON length, JSON (`node_id`, `display_node_id`,
 *   `parent_node_id`, `real_node_id`, `prompt_id`, `image_type`), then the image bytes.
 *   Sent only to clients that announced `supports_preview_metadata`.
 */
sealed interface BinaryFrame {
    data class Preview(
        val image: ByteArray,
        val mimeType: String,
        val promptId: String? = null,
        val nodeId: String? = null,
        val displayNodeId: String? = null,
        val parentNodeId: String? = null,
    ) : BinaryFrame {
        override fun equals(other: Any?) = other is Preview && other.image.contentEquals(image) &&
            other.mimeType == mimeType && other.promptId == promptId && other.nodeId == nodeId &&
            other.displayNodeId == displayNodeId && other.parentNodeId == parentNodeId
        override fun hashCode() = image.contentHashCode() * 31 + (promptId?.hashCode() ?: 0)
    }

    data class Text(val nodeId: String, val text: String) : BinaryFrame

    data class Unknown(val type: Int, val size: Int) : BinaryFrame
}

object BinaryFrames {
    const val PREVIEW_IMAGE = 1
    const val UNENCODED_PREVIEW_IMAGE = 2
    const val TEXT = 3
    const val PREVIEW_IMAGE_WITH_METADATA = 4

    /** Never throws: a frame that is cut short or declares a length it does not have comes back as [BinaryFrame.Unknown]. */
    fun decode(bytes: ByteArray): BinaryFrame {
        if (bytes.size < 4) return BinaryFrame.Unknown(-1, bytes.size)
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN)
        return when (val type = buf.int) {
            PREVIEW_IMAGE -> {
                if (bytes.size < 8) return BinaryFrame.Unknown(type, bytes.size)
                val mime = if (buf.int == 2) "image/png" else "image/jpeg"
                BinaryFrame.Preview(bytes.copyOfRange(8, bytes.size), mime)
            }
            PREVIEW_IMAGE_WITH_METADATA -> {
                if (bytes.size < 8) return BinaryFrame.Unknown(type, bytes.size)
                val len = buf.int
                if (len < 0 || len > bytes.size - 8) return BinaryFrame.Unknown(type, bytes.size)
                val meta: JsonObject = runCatching {
                    ComfyJson.parseToJsonElement(String(bytes, 8, len, Charsets.UTF_8)).jsonObject
                }.getOrElse { JsonObject(emptyMap()) }
                fun s(key: String) = meta[key]?.jsonPrimitive?.contentOrNull
                BinaryFrame.Preview(
                    image = bytes.copyOfRange(8 + len, bytes.size),
                    mimeType = s("image_type") ?: "image/jpeg",
                    promptId = s("prompt_id"),
                    nodeId = s("node_id"),
                    displayNodeId = s("display_node_id"),
                    parentNodeId = s("parent_node_id"),
                )
            }
            TEXT -> {
                if (bytes.size < 8) return BinaryFrame.Unknown(type, bytes.size)
                val len = buf.int
                if (len < 0 || len > bytes.size - 8) return BinaryFrame.Unknown(type, bytes.size)
                BinaryFrame.Text(
                    nodeId = String(bytes, 8, len, Charsets.UTF_8),
                    text = String(bytes, 8 + len, bytes.size - 8 - len, Charsets.UTF_8),
                )
            }
            else -> BinaryFrame.Unknown(type, bytes.size)
        }
    }
}
