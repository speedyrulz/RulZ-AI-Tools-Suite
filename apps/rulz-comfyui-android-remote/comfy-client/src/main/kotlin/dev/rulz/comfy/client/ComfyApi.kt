package dev.rulz.comfy.client

import dev.rulz.comfy.core.ServerAddress
import dev.rulz.comfy.core.workflow.NodeDefinitions
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.put
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okio.source
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.util.concurrent.TimeUnit

/**
 * Thin REST client for the stock ComfyUI server API. Every call is a suspend function that runs on
 * [Dispatchers.IO] and throws [ComfyHttpException] for non-2xx responses. Cancelling the caller
 * cancels the request, also while a file is being sent or received.
 */
class ComfyApi(
    val address: ServerAddress,
    val http: OkHttpClient = defaultHttpClient(),
) {
    suspend fun systemStats(): SystemStats = getJson("system_stats")

    /** Server feature flags (`GET /features`), kept as raw JSON since keys vary by version. */
    suspend fun features(): JsonObject = getJson("features")

    /** Saved workflows from the server's user data folder, newest first. */
    suspend fun listWorkflows(): List<WorkflowFile> =
        try {
            getJson<List<WorkflowFile>>("userdata?dir=workflows&recurse=true&split=false&full_info=true")
                .filter { it.path.endsWith(".json", ignoreCase = true) }
                .sortedByDescending { it.modified }
        } catch (e: ComfyHttpException) {
            // ComfyUI makes the workflows folder with the first save; until then it answers 404 here.
            if (e.code == 404) emptyList() else throw e
        }

    /** Raw graph-format workflow JSON. [path] is relative to the workflows folder. */
    suspend fun workflowJson(path: String): JsonObject = getJson("userdata/" + pathSegment("workflows/$path"))

    /** The workflow file as text, exactly as saved, so numbers such as 64-bit seeds stay exact. */
    suspend fun workflowText(path: String): String = withContext(Dispatchers.IO) {
        execute(Request.Builder().url(address.http("userdata/" + pathSegment("workflows/$path"))).build())
    }

    /**
     * Compact queue and history rows from `GET /api/jobs`, newest first, [limit] rows from [offset].
     * [statuses]: `pending`, `in_progress`, `completed`, `failed`, `cancelled`. [workflowId] keeps
     * only the jobs of one workflow (the `id` inside its file).
     */
    suspend fun jobs(limit: Int = 20, statuses: List<String> = emptyList(), offset: Int = 0, workflowId: String? = null): JobList {
        val query = StringBuilder("api/jobs?limit=$limit")
        if (offset > 0) query.append("&offset=$offset")
        if (statuses.isNotEmpty()) query.append("&status=" + statuses.joinToString(","))
        if (workflowId != null) query.append("&workflow_id=" + pathSegment(workflowId))
        return getJson(query.toString())
    }

    /** Everything about one job: its outputs, its error, and the workflow that ran. Null when the server no longer knows it. */
    suspend fun jobDetail(promptId: String): JobDetail? =
        try {
            JobDetail.parse(getJson<JsonObject>("api/jobs/" + pathSegment(promptId)))
        } catch (e: ComfyHttpException) {
            if (e.code == 404) null else throw e
        }

    /**
     * Node definitions for [classes], one `GET /object_info/<class>` each, a few at a time. The full
     * `/object_info` is several megabytes, so it is never fetched. Classes the server does not
     * know are simply missing from the result; the converter then names them. So is a class whose own
     * code fails while the server describes it (500), listed in [NodeDefinitions.broken]: the desktop
     * opens such a workflow too, and it still runs when that node is switched off.
     */
    suspend fun nodeDefinitions(classes: Collection<String>, parallel: Int = 6): NodeDefinitions = coroutineScope {
        val gate = Semaphore(parallel)
        classes.distinct().map { name ->
            async {
                gate.withPermit {
                    try {
                        NodeDefinitions.parse(getJson<JsonObject>("object_info/" + pathSegment(name)))
                    } catch (e: ComfyHttpException) {
                        // Only 500: 502 to 504 come from a proxy in front of a server that is away.
                        if (e.code == 500) NodeDefinitions(emptyMap(), broken = setOf(name)) else throw e
                    }
                }
            }
        }.awaitAll().fold(NodeDefinitions(emptyMap())) { all, one -> all + one }
    }

    /** One job by id, or null when the server does not know it (`GET /api/jobs/<id>` answers 404). */
    suspend fun job(promptId: String): JobRow? =
        try {
            getJson<JobRow>("api/jobs/" + pathSegment(promptId))
        } catch (e: ComfyHttpException) {
            if (e.code == 404) null else throw e
        }

    /** The desktop's settings (`GET /settings`), for example `Comfy.Execution.PreviewMethod`. */
    suspend fun settings(): JsonObject = getJson("settings")

    /** `GET /history/<id>`: `{}` until the prompt has finished. */
    suspend fun history(promptId: String): JsonObject = getJson("history/" + pathSegment(promptId))

    /** Cancels a running or pending job. False when it had already finished or is unknown. */
    suspend fun cancelJob(promptId: String): Boolean =
        postJson<JsonObject>("api/jobs/${pathSegment(promptId)}/cancel", JsonObject(emptyMap()))["cancelled"]
            ?.let { (it as? JsonPrimitive)?.content == "true" } ?: false

    /**
     * Queues an API-format prompt. [clientId] must be the same id the WebSocket was opened with,
     * otherwise the server sends this job's progress and preview frames to nobody. [promptId]
     * lets the caller know the id before the server answers, so no early event is missed.
     *
     * A prompt the server rejects throws [PromptRejectedException] with its `node_errors`.
     *
     * The request is sent once. When a connection breaks, OkHttp by itself sends a request again,
     * also when the server already had it, and the server then runs the job twice; it does not look
     * for a prompt id it already has. A one-shot body stops that, and the caller, who knows
     * [promptId], can ask the server what became of it.
     */
    suspend fun queuePrompt(
        prompt: JsonObject,
        clientId: String,
        previewMethod: String? = "auto",
        extraData: JsonObject? = null,
        promptId: String? = null,
    ): QueueResponse {
        val body = buildJsonObject {
            put("prompt", prompt)
            put("client_id", clientId)
            if (promptId != null) put("prompt_id", promptId)
            put("extra_data", buildJsonObject {
                extraData?.forEach { (k, v) -> put(k, v) }
                if (previewMethod != null) put("preview_method", previewMethod)
            })
        }
        return try {
            withContext(Dispatchers.IO) {
                val request = Request.Builder().url(address.http("prompt")).post(OneShot(body.toString().toRequestBody(JSON))).build()
                ComfyJson.decodeFromString<QueueResponse>(execute(request))
            }
        } catch (e: ComfyHttpException) {
            throw PromptRejectedException.from(e) ?: e
        }
    }

    suspend fun interrupt() { postJson<JsonElement>("interrupt", JsonObject(emptyMap())) }

    /**
     * `POST /free`: asks the server to unload its models, and with [freeMemory] also to drop its
     * cache of node results. The server only sets flags here; its queue worker acts on them once
     * the job that is running has finished.
     */
    suspend fun free(unloadModels: Boolean, freeMemory: Boolean) {
        postJson<JsonElement>("free", buildJsonObject {
            put("unload_models", unloadModels)
            put("free_memory", freeMemory)
        })
    }

    /**
     * Uploads a file to the server's input folder (`POST /upload/image`, which takes any image,
     * video or audio file; the server limit is 100 MB). An existing file with the same name is
     * kept and the new one gets a numbered name. Returns the path to put in a combo, `sub/name`.
     */
    suspend fun uploadInput(bytes: ByteArray, filename: String, mimeType: String?, subfolder: String = ""): String =
        uploadInput(bytes.toRequestBody((mimeType ?: "application/octet-stream").toMediaType()), filename, subfolder)

    /** Streams the file from [open] instead of holding it in memory; for large videos. [length] may be -1 if unknown. */
    suspend fun uploadInput(filename: String, mimeType: String?, length: Long, subfolder: String = "", open: () -> java.io.InputStream): String {
        val body =
            object : okhttp3.RequestBody() {
                override fun contentType() = (mimeType ?: "application/octet-stream").toMediaType()

                override fun contentLength() = length

                override fun writeTo(sink: okio.BufferedSink) {
                    open().use { input -> sink.writeAll(input.source()) }
                }
            }
        return uploadInput(body, filename, subfolder)
    }

    private suspend fun uploadInput(file: okhttp3.RequestBody, filename: String, subfolder: String): String =
        withContext(Dispatchers.IO) {
            val body = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart("image", filename, file)
                .addFormDataPart("type", "input")
                .apply { if (subfolder.isNotEmpty()) addFormDataPart("subfolder", subfolder) }
                .build()
            val text = execute(Request.Builder().url(address.http("upload/image")).post(body).build())
            val result = ComfyJson.decodeFromString<UploadResult>(text)
            if (result.subfolder.isEmpty()) result.name else "${result.subfolder}/${result.name}"
        }

    /** Full-size output URL. */
    fun viewUrl(file: OutputFile): String = viewBuilder(file).build().toString()

    /**
     * Server-side resized thumbnail. ComfyUI's `/view` re-encodes when `preview=<webp|jpeg>;<quality>`
     * is present (verified in ComfyUI 0.45 `server.py`); it does not resize, so keep [quality] modest.
     */
    fun thumbnailUrl(file: OutputFile, format: String = "webp", quality: Int = 70): String =
        viewBuilder(file).addQueryParameter("preview", "$format;$quality").build().toString()

    suspend fun bytes(url: String): ByteArray = call(Request.Builder().url(url).build()) { r ->
        if (!r.isSuccessful) throw ComfyHttpException(r.code, r.body.string())
        r.body.bytes()
    }

    /** Copies the file at [url] into [sink] without holding it in memory; returns the byte count. The sink stays open. */
    suspend fun download(url: String, sink: java.io.OutputStream): Long = call(Request.Builder().url(url).build()) { r ->
        if (!r.isSuccessful) throw ComfyHttpException(r.code, r.body.string())
        r.body.byteStream().use { it.copyTo(sink) }
    }

    private fun viewBuilder(file: OutputFile) = address.http("view").toHttpUrl().newBuilder()
        .addQueryParameter("filename", file.filename)
        .addQueryParameter("subfolder", file.subfolder)
        .addQueryParameter("type", file.type)

    suspend inline fun <reified T> getJson(path: String): T = withContext(Dispatchers.IO) {
        val text = execute(Request.Builder().url(address.http(path)).build())
        ComfyJson.decodeFromString<T>(text)
    }

    suspend inline fun <reified T> postJson(path: String, body: JsonElement): T = withContext(Dispatchers.IO) {
        val req = Request.Builder()
            .url(address.http(path))
            .post(body.toString().toRequestBody(JSON))
            .build()
        val text = execute(req)
        if (text.isBlank()) ComfyJson.decodeFromString<T>("{}") else ComfyJson.decodeFromString<T>(text)
    }

    @PublishedApi
    internal suspend fun execute(req: Request): String = call(req) { r ->
        val text = r.body.string()
        if (!r.isSuccessful) throw ComfyHttpException(r.code, text)
        text
    }

    /**
     * Sends [request] on [Dispatchers.IO] and gives the open response to [read], which runs there
     * too. OkHttp's blocking call does not notice a cancelled coroutine by itself, so the caller
     * waits beside it and cancels the call: a thumbnail that scrolled away, an upload the user left
     * or a connect that was replaced then stops using the network at once instead of running to
     * its end or its timeout.
     */
    private suspend fun <T> call(request: Request, read: (Response) -> T): T =
        try {
            coroutineScope {
                val call = http.newCall(request)
                val work = async(Dispatchers.IO) { call.execute().use(read) }
                try {
                    work.await()
                } catch (e: CancellationException) {
                    call.cancel()
                    throw e
                }
            }
        } catch (e: java.io.IOException) {
            // A cancelled call ends with an IOException of its own ("Canceled", "Socket closed"),
            // and that is what the scope above hands on. The caller was cancelled and must see
            // that: callers report any other error to the user.
            currentCoroutineContext().ensureActive()
            throw e
        }

    /** [body], which OkHttp may send only once. */
    private class OneShot(private val body: okhttp3.RequestBody) : okhttp3.RequestBody() {
        override fun contentType() = body.contentType()

        override fun contentLength() = body.contentLength()

        override fun isOneShot() = true

        override fun writeTo(sink: okio.BufferedSink) = body.writeTo(sink)
    }

    companion object {
        @PublishedApi internal val JSON = "application/json".toMediaType()

        /** Percent-encodes one path segment; `/` is encoded too. The String overload works on Android 10. */
        fun pathSegment(text: String): String = java.net.URLEncoder.encode(text, "UTF-8").replace("+", "%20")

        fun defaultHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(60, TimeUnit.SECONDS)
            // ComfyUI's socket can sit idle for minutes between jobs; pings keep NAT and the
            // Tailscale path alive and detect dead links.
            .pingInterval(20, TimeUnit.SECONDS)
            .build()
    }
}

/** Parses a JSON object string; convenience for building test prompts. */
fun jsonObjectOf(text: String): JsonObject = ComfyJson.parseToJsonElement(text).jsonObject
