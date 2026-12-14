package dev.rulz.comfy.core.workflow

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject

/**
 * Facts about specific node types that cannot be read from the workflow file or from `/object_info`,
 * because they live in JavaScript that only runs in the desktop browser.
 *
 * Every entry was checked against what frontend 1.58.5 really sends (see fixtures/README.md).
 * A node type that is not listed still converts; its undeclared widgets are sent as saved, which is
 * what the frontend does unless a node pack opts a widget out.
 */
internal object KnownNodes {
    /** Nodes that exist only on the canvas. They are never sent; links through them are followed. */
    val FRONTEND_ONLY = setOf("Note", "MarkdownNote", "Reroute", PRIMITIVE)

    /** The legacy primitive: it has no inputs and copies its value into the widgets it is wired to. */
    const val PRIMITIVE = "PrimitiveNode"

    /** Property that makes a legacy primitive run `%...%` replacement on its text. */
    const val PRIMITIVE_REPLACE_PROPERTY = "Run widget replace on values"

    /**
     * Nodes whose value is produced by the desktop UI when the job is queued: a 3D viewport render,
     * a microphone recording, a webcam frame. The phone has no way to produce the same thing.
     */
    val NEEDS_DESKTOP =
        setOf("Load3D", "Load3DAdvanced", "Preview3D", "Preview3DAdvanced", "RecordAudio", "WebcamCapture")

    /** Nodes whose `filename_prefix` gets `%date:...%` and `%Node.widget%` filled in by the frontend. */
    val SAVE_NODES =
        setOf(
            "SaveImage", "SaveImageAdvanced", "SaveSVGNode", "SaveVideo", "SaveAnimatedWEBP", "SaveWEBM",
            "SaveAudio", "SaveAudioMP3", "SaveAudioOpus", "SaveAudioAdvanced", "SaveGLB", "Save3DAdvanced",
            "SaveGaussianSplat", "SavePointCloud", "SaveAnimatedPNG", "CLIPSave", "VAESave", "ModelSave",
            "LoraSave", "SaveLatent",
        )

    /** Saved widgets that the node pack marks as display-only, so the frontend leaves them out. */
    private val DISPLAY_ONLY: Map<String, Set<String>> =
        mapOf(
            "LoadImageBatchHEIC" to setOf("queue", "clear list"),
            "ResizeImageV2Advanced" to setOf("output_resolution"),
            "RulZPersonSelect" to setOf("preview"),
        )

    /** Undeclared widgets the frontend does send. The server ignores them; listing them avoids a warning. */
    private val SENT_AS_SAVED: Map<String, Set<String>> =
        mapOf("Image Comparer (rgthree)" to setOf("rgthree_comparer"))

    /** Values the frontend sends for widgets that are not saved in the workflow at all (buttons). */
    private val UNSAVED: Map<String, Map<String, JsonElement>> =
        mapOf("RandomPromptSelector" to mapOf("browse for text file" to JsonNull))

    fun isDisplayOnly(type: String, widget: String): Boolean = DISPLAY_ONLY[type]?.contains(widget) == true

    fun isSentAsSaved(type: String, widget: String): Boolean = SENT_AS_SAVED[type]?.contains(widget) == true

    fun unsavedValues(type: String): Map<String, JsonElement> = UNSAVED[type].orEmpty()

    /** Applies the same clean-up the node pack's own JavaScript applies before sending a value. */
    fun outgoing(type: String, widget: String, value: JsonElement): JsonElement =
        if (type == "Image Comparer (rgthree)" && widget == "rgthree_comparer") withoutImageElements(value) else value

    /** The comparer keeps a browser image object next to each URL; it is not part of the value. */
    private fun withoutImageElements(value: JsonElement): JsonElement {
        val images = (value as? JsonObject)?.get("images") as? JsonArray ?: return value
        val cleaned = images.map { if (it is JsonObject) JsonObject(it - "img") else it }
        return JsonObject(value + ("images" to JsonArray(cleaned)))
    }
}
