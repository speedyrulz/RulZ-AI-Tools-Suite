package dev.rulz.comfy.client

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/** Shared JSON settings: ComfyUI and custom nodes add fields freely, so unknown keys are ignored. */
val ComfyJson: Json = Json {
    ignoreUnknownKeys = true
    isLenient = true
    explicitNulls = false
}

/** `GET /system_stats` */
@Serializable
data class SystemStats(
    val system: SystemInfo,
    val devices: List<Device> = emptyList(),
)

@Serializable
data class SystemInfo(
    val os: String? = null,
    @SerialName("ram_total") val ramTotal: Long = 0,
    @SerialName("ram_free") val ramFree: Long = 0,
    @SerialName("comfyui_version") val comfyuiVersion: String? = null,
    @SerialName("required_frontend_version") val frontendVersion: String? = null,
    @SerialName("python_version") val pythonVersion: String? = null,
    @SerialName("pytorch_version") val pytorchVersion: String? = null,
)

@Serializable
data class Device(
    val name: String,
    val type: String? = null,
    val index: Int? = null,
    @SerialName("vram_total") val vramTotal: Long = 0,
    @SerialName("vram_free") val vramFree: Long = 0,
)

/** One entry of `GET /userdata?dir=workflows&full_info=true`. `modified` is epoch milliseconds. */
@Serializable
data class WorkflowFile(
    val path: String,
    val size: Long = 0,
    val modified: Long = 0,
)

/** Output file reference as it appears in `executed` events and history: `{filename, subfolder, type}`. */
@Serializable
data class OutputFile(
    val filename: String,
    val subfolder: String = "",
    val type: String = "output",
)

/** `POST /upload/image` answer. */
@Serializable
data class UploadResult(val name: String, val subfolder: String = "", val type: String = "input")

/** `POST /prompt` success body. */
@Serializable
data class QueueResponse(
    @SerialName("prompt_id") val promptId: String,
    val number: Double? = null,
)

/** `GET /api/jobs` */
@Serializable
data class JobList(val jobs: List<JobRow> = emptyList(), val pagination: Pagination? = null)

@Serializable
data class Pagination(
    val offset: Int = 0,
    val limit: Int? = null,
    val total: Int = 0,
    @SerialName("has_more") val hasMore: Boolean = false,
)

/**
 * The one output the server picks to stand for a job (`preview_output`): a file, or for a job that
 * only produced text, the text itself in [content] with no file name.
 */
@Serializable
data class JobPreview(
    val filename: String? = null,
    val subfolder: String = "",
    val type: String = "output",
    val mediaType: String? = null,
    val format: String? = null,
    val content: String? = null,
) {
    val file: OutputFile? get() = filename?.let { OutputFile(it, subfolder, type) }

    val kind: JobOutput.File.Kind? get() = filename?.let { JobOutput.File.Kind.of(mediaType.orEmpty(), it, format) }
}

/** One row of `GET /api/jobs`. Times are epoch milliseconds. */
@Serializable
data class JobRow(
    val id: String,
    /** `pending`, `in_progress`, `completed`, `failed` or `cancelled`. */
    val status: String,
    val priority: Double? = null,
    @SerialName("create_time") val createTime: Long? = null,
    @SerialName("execution_start_time") val executionStartTime: Long? = null,
    @SerialName("execution_end_time") val executionEndTime: Long? = null,
    @SerialName("outputs_count") val outputsCount: Int = 0,
    @SerialName("preview_output") val previewOutput: JobPreview? = null,
    @SerialName("workflow_id") val workflowId: String? = null,
    /** The `execution_error` event of a failed job. */
    @SerialName("execution_error") val executionError: JsonObject? = null,
) {
    val isActive: Boolean get() = status == "pending" || status == "in_progress"

    companion object {
        /** The statuses of jobs that are over, for the `status` filter. */
        val FINISHED = listOf("completed", "failed", "cancelled")
    }
}

class ComfyHttpException(val code: Int, val body: String) :
    RuntimeException("HTTP $code: ${body.take(300)}")

/** One problem the server found with an input when it checked a prompt (`node_errors`). */
data class InputProblem(val nodeId: String, val classType: String?, val inputName: String?, val message: String, val details: String?)

/**
 * `POST /prompt` answered 400: the server checked the prompt and refused it, before anything ran.
 * [problems] are keyed to node ids and input names of the prompt that was sent.
 */
class PromptRejectedException(
    val type: String?,
    override val message: String,
    val details: String?,
    val problems: List<InputProblem>,
) : RuntimeException(message) {
    companion object {
        fun from(e: ComfyHttpException): PromptRejectedException? {
            if (e.code != 400) return null
            val body = runCatching { ComfyJson.parseToJsonElement(e.body) as? JsonObject }.getOrNull() ?: return null
            fun JsonObject.text(key: String) =
                (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.content
            val error = body["error"] as? JsonObject
            val problems = (body["node_errors"] as? JsonObject).orEmpty().flatMap { (nodeId, entry) ->
                val node = entry as? JsonObject ?: return@flatMap emptyList()
                (node["errors"] as? JsonArray).orEmpty().mapNotNull { it as? JsonObject }.map { problem ->
                    InputProblem(
                        nodeId = nodeId,
                        classType = node.text("class_type"),
                        inputName = (problem["extra_info"] as? JsonObject)?.text("input_name"),
                        message = problem.text("message") ?: "Invalid input",
                        details = problem.text("details")?.takeIf { it.isNotBlank() },
                    )
                }
            }
            return PromptRejectedException(
                type = error?.text("type"),
                message = error?.text("message") ?: (body["error"] as? JsonPrimitive)?.content ?: "The server refused the prompt.",
                details = error?.text("details")?.takeIf { it.isNotBlank() },
                problems = problems,
            )
        }
    }
}
