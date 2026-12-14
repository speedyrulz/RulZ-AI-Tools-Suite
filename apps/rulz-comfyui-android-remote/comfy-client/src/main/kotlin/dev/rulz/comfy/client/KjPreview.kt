package dev.rulz.comfy.client

import java.util.Base64
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull

/**
 * One preview from KJNodes' "Model Preview Override" node (`kj_preview_override` socket event, read
 * from `ComfyUI-KJNodes/nodes/preview_override_node.py`). With `preview_frames` above 1 it is a
 * short clip of the whole video latent, sent once per sampler step: an MP4 (fragmented H.264), or an
 * animated WebP when the server has no MP4 encoder. Otherwise it is one JPEG.
 *
 * The event carries no prompt id. Like all execution events it goes only to the client that queued
 * the running job, so it belongs to whichever of this client's jobs is running.
 */
class KjPreview(
    val nodeId: String,
    /** `video/mp4`, `image/webp` or `image/jpeg`. */
    val mime: String,
    val bytes: ByteArray,
    val fps: Double?,
    val step: Int?,
    val total: Int?,
    val width: Int?,
    val height: Int?,
) {
    val isVideo: Boolean get() = mime.startsWith("video/")

    /** A WebP from this node is animated only when it comes with a frame rate. */
    val isAnimatedImage: Boolean get() = mime == "image/webp" && fps != null

    companion object {
        const val EVENT = "kj_preview_override"

        /** Null for the messages that carry no picture (the first one may hold only the sigma schedule). */
        fun parse(data: JsonObject): KjPreview? {
            fun text(key: String) = (data[key] as? JsonPrimitive)?.takeIf { it.isString }?.contentOrNull
            fun int(key: String) = (data[key] as? JsonPrimitive)?.intOrNull
            val image = text("image")?.takeIf { it.isNotEmpty() } ?: return null
            val bytes = runCatching { Base64.getDecoder().decode(image) }.getOrNull()?.takeIf { it.isNotEmpty() } ?: return null
            return KjPreview(
                nodeId = (data["node_id"] as? JsonPrimitive)?.contentOrNull ?: return null,
                // The first message of a run sends its JPEG without naming the type.
                mime = text("mime") ?: "image/jpeg",
                bytes = bytes,
                fps = (data["fps"] as? JsonPrimitive)?.doubleOrNull,
                step = int("step"),
                total = int("total"),
                width = int("w"),
                height = int("h"),
            )
        }
    }
}
