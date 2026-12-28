package dev.rulz.comfy.client

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.longOrNull

/** One thing a node produced: files (images, video, audio) or text. */
sealed interface JobOutput {
    val nodeId: String

    /** [slot] is the key the node put the file under: `images`, `gifs`, `audio`, rgthree's `a_images`, ... */
    data class File(override val nodeId: String, val file: OutputFile, val kind: Kind, val slot: String = "") : JobOutput {
        enum class Kind {
            IMAGE, VIDEO, AUDIO, OTHER;

            companion object {
                private val VIDEO_TYPES = setOf("mp4", "webm", "mov", "mkv", "avi", "m4v")
                private val AUDIO_TYPES = setOf("mp3", "wav", "flac", "ogg", "opus", "m4a", "aac")
                private val IMAGE_TYPES = setOf("png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff", "avif", "heic", "heif", "jxl")

                /** By file extension first; [slot] and the MIME type some nodes add in `format` decide the rest. */
                fun of(slot: String, filename: String, format: String? = null): Kind {
                    val extension = filename.substringAfterLast('.', "").lowercase()
                    return when {
                        extension in VIDEO_TYPES -> VIDEO
                        extension in AUDIO_TYPES || slot == "audio" -> AUDIO
                        extension in IMAGE_TYPES -> IMAGE
                        format?.startsWith("video/") == true -> VIDEO
                        format?.startsWith("audio/") == true -> AUDIO
                        else -> OTHER
                    }
                }
            }
        }
    }

    data class Text(override val nodeId: String, val text: String) : JobOutput
}

/** What went wrong in a failed run, from `execution_error`. */
data class JobError(
    val nodeId: String?,
    val nodeType: String?,
    val message: String,
    val exceptionType: String?,
    val traceback: List<String>,
) {
    companion object {
        /** The parts of an `execution_error` event that are shown. */
        fun from(data: JsonObject): JobError {
            fun text(key: String) = (data[key] as? JsonPrimitive)?.contentOrNull
            return JobError(
                nodeId = text("node_id"),
                nodeType = text("node_type"),
                message = text("exception_message")?.trim().orEmpty().ifEmpty { "The run failed." },
                exceptionType = text("exception_type"),
                traceback = (data["traceback"] as? JsonArray).orEmpty().mapNotNull { (it as? JsonPrimitive)?.contentOrNull },
            )
        }
    }
}

/**
 * The state of one queued prompt, built from socket events by [reduce]. Only events for this
 * prompt change it, except `status`, which carries the queue length for everyone.
 */
data class JobProgress(
    val promptId: String,
    val phase: Phase = Phase.QUEUED,
    /** Jobs left in the server's queue, including this one, from the last `status` event. */
    val queueRemaining: Int? = null,
    /** The node running now, as the server names it (`7:2` inside subgraphs). */
    val runningNode: String? = null,
    val step: Int? = null,
    val steps: Int? = null,
    /** Nodes that finished or came from the cache, so far. */
    val nodesDone: Set<String> = emptySet(),
    val outputs: List<JobOutput> = emptyList(),
    val error: JobError? = null,
    val startedAtMs: Long? = null,
    val finishedAtMs: Long? = null,
) {
    enum class Phase(val finished: Boolean) {
        QUEUED(false),
        RUNNING(false),
        SUCCEEDED(true),
        FAILED(true),
        INTERRUPTED(true),
    }

    val isFinished: Boolean get() = phase.finished

    /**
     * Applies one socket message. [nowMs] stamps the start and end. Events about other prompts
     * come back unchanged.
     */
    fun reduce(message: SocketEvent.Message, nowMs: Long): JobProgress {
        val data = message.data
        if (message.type == "status") {
            val remaining = ((data["status"] as? JsonObject)?.get("exec_info") as? JsonObject)?.int("queue_remaining")
            return copy(queueRemaining = remaining)
        }
        if (message.promptId != promptId || isFinished) return this
        return when (message.type) {
            "execution_start" -> copy(phase = Phase.RUNNING, startedAtMs = startedAtMs ?: nowMs)
            "execution_cached" -> copy(phase = Phase.RUNNING, startedAtMs = startedAtMs ?: nowMs, nodesDone = nodesDone + data.strings("nodes"))
            "executing" -> {
                val node = data.string("node")
                // `node: null` is how older servers say the prompt is done.
                if (node == null) finish(Phase.SUCCEEDED, nowMs)
                else copy(phase = Phase.RUNNING, startedAtMs = startedAtMs ?: nowMs, runningNode = node, step = null, steps = null,
                    nodesDone = runningNode?.let { nodesDone + it } ?: nodesDone)
            }
            "progress" -> copy(phase = Phase.RUNNING, runningNode = data.string("node") ?: runningNode, step = data.int("value"), steps = data.int("max"))
            "executed" -> {
                val node = data.string("display_node") ?: data.string("node") ?: return this
                copy(outputs = outputs + parseOutputs(node, data["output"] as? JsonObject), nodesDone = nodesDone + (data.string("node") ?: node))
            }
            "execution_success" -> finish(Phase.SUCCEEDED, nowMs)
            "execution_interrupted" -> finish(Phase.INTERRUPTED, nowMs)
            "execution_error" ->
                finish(Phase.FAILED, nowMs).copy(
                    error = JobError.from(data),
                )
            else -> this
        }
    }

    private fun finish(phase: Phase, nowMs: Long) =
        copy(phase = phase, runningNode = null, step = null, steps = null, finishedAtMs = nowMs, nodesDone = runningNode?.let { nodesDone + it } ?: nodesDone)

    /**
     * Fills in a run whose end the socket missed (the phone was offline), from the prompt's
     * `/history/<id>` entry. Returns this unchanged while the server has no finished entry.
     */
    fun reconcile(history: JsonObject?, nowMs: Long): JobProgress {
        val entry = history?.get(promptId) as? JsonObject ?: return this
        val status = entry["status"] as? JsonObject
        val statusText = status?.string("status_str")
        val completed = (status?.get("completed") as? JsonPrimitive)?.contentOrNull == "true"
        if (statusText == null && !completed) return this
        val collected = (entry["outputs"] as? JsonObject).orEmpty().flatMap { (node, output) -> parseOutputs(node, output as? JsonObject) }
        val messages = (status?.get("messages") as? JsonArray).orEmpty().mapNotNull { it as? JsonArray }
        val errorMessage = messages.firstOrNull { (it.getOrNull(0) as? JsonPrimitive)?.contentOrNull == "execution_error" }
        val interrupted = messages.any { (it.getOrNull(0) as? JsonPrimitive)?.contentOrNull == "execution_interrupted" }
        // How long it took by the server's own clock, which need not agree with the phone's. The phone
        // may ask hours after the run ended, so the time of asking says nothing about it.
        val times = messages.associate { (it.getOrNull(0) as? JsonPrimitive)?.contentOrNull to ((it.getOrNull(1) as? JsonObject)?.get("timestamp") as? JsonPrimitive)?.longOrNull }
        val ended = times["execution_success"] ?: times["execution_error"] ?: times["execution_interrupted"]
        val took = times["execution_start"]?.let { start -> ended?.minus(start) }?.takeIf { it >= 0 }
        val started = startedAtMs ?: took?.let { nowMs - it }
        val endMs = if (started != null && took != null) started + took else nowMs
        val base = copy(outputs = if (collected.size >= outputs.size) collected else outputs, startedAtMs = started)
        return when {
            errorMessage != null -> base.reduce(SocketEvent.Message("execution_error", withPrompt(errorMessage.getOrNull(1))), endMs)
            interrupted -> base.finish(Phase.INTERRUPTED, endMs)
            statusText == "success" || completed -> base.finish(Phase.SUCCEEDED, endMs)
            else -> base.finish(Phase.FAILED, endMs).copy(error = JobError(null, null, "The run ended with status \"$statusText\".", null, emptyList()))
        }
    }

    /**
     * The server knows nothing about this job any more, in its queue or its history: it was removed
     * from the queue before it ran, or the server was restarted. Shown as cancelled, with the reason
     * unless this client cancelled it itself ([cancelledHere]), which needs no explaining.
     */
    fun lost(nowMs: Long, cancelledHere: Boolean = false): JobProgress =
        when {
            isFinished -> this
            cancelledHere -> finish(Phase.INTERRUPTED, nowMs)
            else -> finish(Phase.INTERRUPTED, nowMs).copy(error = JobError(null, null, LOST, null, emptyList()))
        }

    /** What the job list says about a job whose events were missed: one that is `in_progress` there is running. */
    fun withStatus(status: String, nowMs: Long): JobProgress =
        if (status == "in_progress" && phase == Phase.QUEUED) copy(phase = Phase.RUNNING, startedAtMs = startedAtMs ?: nowMs) else this

    /**
     * The outputs recorded in the prompt's history entry, for a finished run whose `executed`
     * events never came (for example when every node came from the cache). Unchanged otherwise.
     */
    fun withHistoryOutputs(history: JsonObject?): JobProgress {
        val entry = history?.get(promptId) as? JsonObject ?: return this
        val collected = (entry["outputs"] as? JsonObject).orEmpty().flatMap { (node, output) -> parseOutputs(node, output as? JsonObject) }
        return if (collected.size > outputs.size) copy(outputs = collected) else this
    }

    private fun withPrompt(data: JsonElement?): JsonObject = JsonObject(((data as? JsonObject).orEmpty()) + ("prompt_id" to JsonPrimitive(promptId)))

    companion object {
        const val LOST = "The server no longer has this job. It was removed from the queue, or the server was restarted."

        /**
         * Reads a node's `ui` output: lists of `{filename, subfolder, type}` under any key (`images`,
         * `gifs`, `video`, `audio`, rgthree's `a_images` and `b_images`, ...) and lists of strings
         * under `text`.
         */
        fun parseOutputs(nodeId: String, output: JsonObject?): List<JobOutput> {
            if (output == null) return emptyList()
            val result = ArrayList<JobOutput>()
            for ((key, value) in output) {
                for (item in value as? JsonArray ?: continue) {
                    when {
                        item is JsonObject && item["filename"] is JsonPrimitive -> {
                            val file = OutputFile(
                                filename = item.string("filename") ?: continue,
                                subfolder = item.string("subfolder").orEmpty(),
                                type = item.string("type") ?: "output",
                            )
                            result += JobOutput.File(nodeId, file, JobOutput.File.Kind.of(key, file.filename, item.string("format")), key)
                        }
                        key == "text" && item is JsonPrimitive && item.isString -> result += JobOutput.Text(nodeId, item.content)
                    }
                }
            }
            return result
        }

        private fun JsonObject.string(key: String): String? = (this[key] as? JsonPrimitive)?.contentOrNull

        private fun JsonObject.int(key: String): Int? = (this[key] as? JsonPrimitive)?.intOrNull

        private fun JsonObject.strings(key: String): List<String> =
            (this[key] as? JsonArray).orEmpty().mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
    }
}
