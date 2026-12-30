package dev.rulz.comfyremote

import android.Manifest
import android.app.Application
import android.content.ContentResolver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.core.content.ContextCompat
import dev.rulz.comfy.client.JobOutput
import dev.rulz.comfy.client.JobProgress
import dev.rulz.comfy.client.ResultItem
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.withTimeoutOrNull
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import dev.rulz.comfy.client.BinaryFrame
import dev.rulz.comfy.client.ComfyApi
import dev.rulz.comfy.client.ComfyHttpException
import dev.rulz.comfy.client.ComfyJson
import dev.rulz.comfy.client.ComfySocket
import dev.rulz.comfy.client.HardwareMonitor
import dev.rulz.comfy.client.JobDetail
import dev.rulz.comfy.client.JobRow
import dev.rulz.comfy.client.KjPreview
import dev.rulz.comfy.client.NodeDefinitionCache
import dev.rulz.comfy.client.OutputFile
import dev.rulz.comfy.client.PromptRejectedException
import dev.rulz.comfy.client.SocketEvent
import dev.rulz.comfy.client.SocketWatch
import dev.rulz.comfy.client.SystemStats
import dev.rulz.comfy.client.WorkflowFile
import dev.rulz.comfy.core.ServerAddress
import java.io.File
import java.net.ConnectException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import javax.net.ssl.SSLException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.decodeFromJsonElement
import kotlinx.serialization.json.intOrNull

enum class SocketState { Disconnected, Connecting, Connected, Reconnecting }

data class LogLine(val time: String, val text: String, val important: Boolean = false)

/** The desktop settings that change what the phone sends. */
data class ServerSettings(
    /** `extra_data.preview_method`. Never `default`: that would leave previews to the server flag, which is off here. */
    val previewMethod: String = "auto",
    /** `Comfy.WidgetControlMode`: change seeds before queueing instead of after. */
    val controlBefore: Boolean = false,
)

/** Everything a screen needs to talk to the connected server. */
class Session(
    val api: ComfyApi,
    val clientId: String,
    /** Every socket event, for as long as the session lives. Reconnects show up as [SocketEvent.Opened]. */
    val events: SharedFlow<SocketEvent>,
    val settings: StateFlow<ServerSettings>,
) {
    /** Shared by all workflows opened on this server, which mostly use the same nodes. */
    val definitions = NodeDefinitionCache(api)

    val serverKey: String get() = api.address.toString()
}

sealed interface Screen {
    data object Server : Screen
    data object Library : Screen
    data object Queue : Screen
    data class Run(val path: String) : Screen

    /** Finished jobs; of one workflow (by the id inside its file) when [workflowId] is set. */
    data class Gallery(val workflowId: String? = null) : Screen

    data class Job(val id: String) : Screen
}

data class ServerState(
    val addressInput: String = "",
    val connecting: Boolean = false,
    val error: String? = null,
    val connectedTo: String? = null,
    val stats: SystemStats? = null,
    val socket: SocketState = SocketState.Disconnected,
    val queueRemaining: Int? = null,
    /** Live load from the Crystools custom node, when the server has it installed. */
    val monitor: HardwareMonitor? = null,
    val vpnActive: Boolean = true,
    val previewMethod: String? = null,
    val testJobState: String? = null,
    val testOutput: ImageBitmap? = null,
    /** Addresses connected to before, as typed, most recently used first. */
    val saved: List<String> = emptyList(),
    /** Follow this phone's runs with a notification while the app is not on screen. */
    val background: Boolean = true,
)

data class LibraryState(
    val loading: Boolean = false,
    val error: String? = null,
    val files: List<WorkflowFile> = emptyList(),
    val query: String = "",
)

data class QueueState(
    val loading: Boolean = false,
    /** The user pulled to refresh and that load is not over; the reloads that follow socket events show no spinner. */
    val pulled: Boolean = false,
    val error: String? = null,
    val active: List<JobRow> = emptyList(),
    val recent: List<JobRow> = emptyList(),
)

data class GalleryState(
    /** The filter the rows were loaded with. */
    val workflowId: String? = null,
    val loaded: Boolean = false,
    val loading: Boolean = false,
    val error: String? = null,
    /** Newest first. */
    val jobs: List<JobRow> = emptyList(),
    val hasMore: Boolean = false,
    val total: Int = 0,
    /** Rows received from the server so far, which is where the next page starts. Not [jobs].size: repeats are dropped from that. */
    val nextOffset: Int = 0,
)

data class JobState(
    val id: String,
    val loading: Boolean = true,
    val error: String? = null,
    val detail: JobDetail? = null,
    /** The server no longer has this job (its history was cleared). */
    val gone: Boolean = false,
)

/**
 * The app's one long-lived view model: the server connection and its socket, navigation, the
 * workflow library, the queue, and one [RunController] per opened workflow. Controllers stay alive
 * when you leave their screen, so a run keeps being followed while you browse.
 *
 * [ComfyApp] holds it for the life of the process, so it also outlives the activity; [RunService]
 * keeps the process alive while a run is being followed.
 */
class AppViewModel(app: Application) : AndroidViewModel(app) {
    private val prefs = app.getSharedPreferences("connection", Context.MODE_PRIVATE)

    /** One persistent id per install: the server routes progress and previews by this id. */
    val clientId: String = prefs.getString(KEY_CLIENT_ID, null) ?: UUID.randomUUID().toString()
        .replace("-", "").also { prefs.edit().putString(KEY_CLIENT_ID, it).apply() }

    private val overrides = OverrideStore(File(app.filesDir, "overrides"))
    private val layouts = LayoutStore(File(app.filesDir, "layouts"))
    private val phoneFiles = PhoneFiles(app.contentResolver)
    private val exports = Exports(app)
    private val index = WorkflowIndex(File(app.filesDir, "workflow-index.json"))
    private val previewCache = File(app.cacheDir, "kj-preview")

    /** One HTTP client for every server and every reconnect, so its connections and threads are reused instead of made again per connect. */
    private val http = ComfyApi.defaultHttpClient()

    private val _server = MutableStateFlow(
        ServerState(
            addressInput = prefs.getString(KEY_ADDRESS, "").orEmpty(),
            // An install from before the list existed has only the one address.
            saved = ServerList.parse(prefs.getString(KEY_SERVERS, null)).ifEmpty { listOfNotNull(prefs.getString(KEY_ADDRESS, null)?.takeIf { it.isNotBlank() }) },
            background = prefs.getBoolean(KEY_BACKGROUND, true),
        ),
    )
    val server: StateFlow<ServerState> = _server.asStateFlow()

    /**
     * The event log of the server screen, newest first. Apart from [server]: a line is added for
     * most socket events, and as part of the server state each one redrew every screen that shows
     * anything about the connection, and woke the service's notification code, for nothing.
     */
    private val _eventLog = MutableStateFlow<List<LogLine>>(emptyList())
    val eventLog: StateFlow<List<LogLine>> = _eventLog.asStateFlow()

    val notifications = RunNotifications(app)

    /** The runs of this phone that are not over yet; what [RunService] shows. */
    private val _activity = MutableStateFlow(RunActivity())
    val activity: StateFlow<RunActivity> = _activity.asStateFlow()

    /** The run a notification's Cancel asks about, until it is answered or the run is over. */
    private val _cancelAsk = MutableStateFlow<CancelAsk?>(null)
    val cancelAsk: StateFlow<CancelAsk?> = _cancelAsk.asStateFlow()

    /** The newest still preview frame of the run in [activity], small enough for a notification. Kept up to date only while the app is off screen. */
    private val _notePreview = MutableStateFlow<Bitmap?>(null)
    val notePreview: StateFlow<Bitmap?> = _notePreview.asStateFlow()

    /** Files another app shared to this one, waiting to be given to a workflow's input. */
    private val _shared = MutableStateFlow<List<Uri>>(emptyList())
    val shared: StateFlow<List<Uri>> = _shared.asStateFlow()

    private val visible = MutableStateFlow(false)
    private val serviceUp = MutableStateFlow(false)

    /** The socket is worth its battery only while the app is on screen or a run is being followed. */
    private val socketWanted = combine(visible, serviceUp) { shown, following -> shown || following }.stateIn(viewModelScope, SharingStarted.Eagerly, false)

    /** Sent when the app comes on screen, to cut a reconnect pause short. */
    private val kick = MutableSharedFlow<Unit>(extraBufferCapacity = 1)
    private val watchers = HashMap<String, Job>()
    private var previewWatch: Job? = null
    private var previewKey: String? = null

    private val _library = MutableStateFlow(LibraryState())
    val library: StateFlow<LibraryState> = _library.asStateFlow()

    private val _queue = MutableStateFlow(QueueState())
    val queue: StateFlow<QueueState> = _queue.asStateFlow()

    private val _gallery = MutableStateFlow(GalleryState())
    val gallery: StateFlow<GalleryState> = _gallery.asStateFlow()

    private val _job = MutableStateFlow<JobState?>(null)
    val job: StateFlow<JobState?> = _job.asStateFlow()

    /** "Saving 2 of 3…" while results are copied to the phone or prepared for sharing. */
    private val _exporting = MutableStateFlow<String?>(null)
    val exporting: StateFlow<String?> = _exporting.asStateFlow()

    /** Workflow ids (from inside the files) to paths on the connected server. Labels jobs and finds the workflow to reuse settings in. */
    private val _workflowIds = MutableStateFlow<Map<String, String>>(emptyMap())
    val workflowIds: StateFlow<Map<String, String>> = _workflowIds.asStateFlow()

    private val _screens = MutableStateFlow<List<Screen>>(listOf(if (_server.value.addressInput.isBlank()) Screen.Server else Screen.Library))
    val screens: StateFlow<List<Screen>> = _screens.asStateFlow()

    private val _session = MutableStateFlow<Session?>(null)
    val session: StateFlow<Session?> = _session.asStateFlow()

    var images: ImageLoader? = null
        private set

    private val controllers = HashMap<String, RunController>()
    private val events = MutableSharedFlow<SocketEvent>(extraBufferCapacity = 256)
    private val settings = MutableStateFlow(ServerSettings())
    private var connectJob: Job? = null
    private var socketJob: Job? = null
    private val testJob = TestJob { text -> _server.update { it.copy(testJobState = text) } }
    /** Kept over reconnects: how the last connection ended decides how much the next one is trusted. */
    private val socketWatch = SocketWatch { id -> (_session.value?.api ?: error("Not connected")).job(id) }
    private var queueRefresh: Job? = null
    private var galleryJob: Job? = null
    private var jobLoad: Job? = null
    /** Event type -> (last logged at, skipped since). See [logThrottled]. */
    private val throttle = HashMap<String, Pair<Long, Int>>()

    init {
        // Preview clips are only useful while their run is on screen; none survive a restart.
        viewModelScope.launch(Dispatchers.IO) { runCatching { previewCache.deleteRecursively() } }
        refreshVpnHint()
        if (_server.value.addressInput.isNotBlank()) connect()
        // A run whose last event was missed without the socket closing would keep the service up
        // for hours; while it runs, the server is asked now and then.
        viewModelScope.launch {
            serviceUp.collectLatest { up ->
                while (up) {
                    delay(FOLLOW_CHECK_MS)
                    controllers.values.forEach { it.reconcileSoon() }
                }
            }
        }
    }

    // region Navigation

    /** A second tap before the first one has drawn must not put the same screen on the stack twice. */
    fun open(screen: Screen) = _screens.update { if (it.lastOrNull() == screen) it else it + screen }

    /** False when there is nothing to go back to, so the system closes the app. */
    fun back(): Boolean {
        if (_screens.value.size <= 1) return false
        _screens.update { it.dropLast(1) }
        return true
    }

    fun controller(path: String): RunController? {
        val session = _session.value ?: return null
        return controllers.getOrPut(path) {
            RunController(viewModelScope, session, path, overrides, layouts, phoneFiles, previewCache) { id -> _workflowIds.update { it + (id to path) } }
                .also { watch(path, it) }
        }
    }

    /** From a notification: the run screen of [path], without stacking a second one. */
    fun openRun(path: String) = _screens.update { stack ->
        val at = stack.indexOf(Screen.Run(path))
        if (at >= 0) stack.take(at + 1) else stack + Screen.Run(path)
    }

    fun openJob(id: String) = _screens.update { stack -> if (stack.lastOrNull() == Screen.Job(id)) stack else stack + Screen.Job(id) }

    fun workflowPath(workflowId: String?): String? = workflowId?.let { _workflowIds.value[it] }

    fun workflowName(workflowId: String?): String? = workflowPath(workflowId)?.substringAfterLast('/')?.removeSuffix(".json")

    /** Prompt ids this phone queued, across all workflows. */
    fun queuedHere(): Set<String> = controllers.values.flatMapTo(HashSet()) { it.promptIds() }

    // endregion
    // region Connection

    fun onAddressChange(value: String) = _server.update { it.copy(addressInput = value, error = null) }

    fun connect() {
        refreshVpnHint()
        val address = ServerAddress.parse(_server.value.addressInput).getOrElse { e ->
            _server.update { it.copy(error = e.message) }
            return
        }
        val typed = _server.value.addressInput.trim()
        prefs.edit().putString(KEY_ADDRESS, typed).apply()
        connectJob?.cancel()
        // Connecting again to the server already in use keeps its socket until the new one is ready:
        // if this attempt fails, the runs being followed are still followed.
        val sameServer = _session.value?.api?.address == address
        if (!sameServer) {
            socketJob?.cancel()
            watchers.values.forEach { it.cancel() }
            watchers.clear()
            controllers.values.forEach { it.close() }
            controllers.clear()
            // Runs on the old server are no longer followed from here; they show in its gallery.
            updateActivity()
            _session.value = null
            galleryJob?.cancel()
            jobLoad?.cancel()
            _gallery.value = GalleryState()
            _job.value = null
            _workflowIds.value = emptyMap()
            // The old server's workflows and queue must not be listed as the new one's, least of all if the new one cannot be reached.
            _library.update { LibraryState(query = it.query) }
            _queue.value = QueueState()
            // Screens about the old server's jobs and workflows make no sense on the new one.
            _screens.update { stack -> stack.filter { it == Screen.Server || it == Screen.Library }.ifEmpty { listOf(Screen.Server) } }
        }
        val client = ComfyApi(address, http)
        _server.update {
            if (sameServer) it.copy(connecting = true, error = null, testJobState = null, testOutput = null)
            else it.copy(connecting = true, error = null, stats = null, connectedTo = null, socket = SocketState.Disconnected,
                queueRemaining = null, monitor = null, testJobState = null, testOutput = null)
        }
        log("Connecting to $address", important = true)

        connectJob = viewModelScope.launch {
            try {
                val stats = client.systemStats()
                val desktop = runCatching { client.settings() }.getOrNull()
                settings.value = readSettings(desktop)
                images = ImageLoader(client)
                _workflowIds.value = withContext(Dispatchers.IO) { index.ids(address.toString()) }
                _session.value = Session(client, clientId, events.asSharedFlow(), settings.asStateFlow())
                saveServers(ServerList.with(_server.value.saved, typed))
                _server.update {
                    it.copy(connecting = false, connectedTo = address.toString(), stats = stats, previewMethod = settings.value.previewMethod)
                }
                log("ComfyUI ${stats.system.comfyuiVersion}; previews: ${settings.value.previewMethod}", important = true)
                if (!address.isEncrypted) log("Warning: plain http, traffic is not encrypted by this app")
                if (_screens.value == listOf(Screen.Server)) _screens.value = listOf(Screen.Library)
                socketJob?.cancel()
                startSocket(client)
                refreshLibrary()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _server.update { it.copy(connecting = false, error = connectError(e)) }
                log("Connect failed: ${e.javaClass.simpleName}: ${e.message}", important = true)
            }
        }
    }

    /** The desktop's own choices, so phone runs preview and advance seeds the way desktop runs do. */
    private fun readSettings(desktop: JsonObject?): ServerSettings {
        fun text(key: String) = (desktop?.get(key) as? JsonPrimitive)?.contentOrNull
        val method = text("Comfy.Execution.PreviewMethod")?.takeIf { it.isNotBlank() && it != "default" } ?: "auto"
        return ServerSettings(previewMethod = method, controlBefore = text("Comfy.WidgetControlMode") == "before")
    }

    private fun startSocket(client: ComfyApi) {
        socketJob = viewModelScope.launch {
            val socket = ComfySocket(client.address, client.http)
            var backoffMs = 1_000L
            while (isActive) {
                if (!socketWanted.value) {
                    // Off screen and no run to follow: an open socket would only use battery.
                    // What happens meanwhile is read from the server when the socket opens again.
                    if (_server.value.socket != SocketState.Disconnected) log("Socket paused while the app is in the background", important = true)
                    _server.update { it.copy(socket = SocketState.Disconnected) }
                    // Closing it from here sends no event, and the server may be restarted before it opens again.
                    events.emit(SocketEvent.Closed(1000, "paused"))
                    socketWanted.first { it }
                    backoffMs = 1_000L
                }
                _server.update {
                    it.copy(socket = if (it.socket == SocketState.Disconnected) SocketState.Connecting else SocketState.Reconnecting)
                }
                var ended = false // by either side saying so, as opposed to the network going away
                coroutineScope {
                    val reading = launch {
                        socket.events(clientId).collect { event ->
                            if (event is SocketEvent.Opened) backoffMs = 1_000L
                            if (event is SocketEvent.Closed) ended = true
                            socketWatch.heard()
                            handle(event)
                            events.emit(event)
                        }
                    }
                    val idle = launch {
                        socketWanted.collectLatest { wanted ->
                            if (!wanted) {
                                delay(IDLE_CLOSE_MS)
                                reading.cancel()
                            }
                        }
                    }
                    val listening = launch {
                        socketWatch.untilDeaf {
                            if (_server.value.socket == SocketState.Connected) _activity.value.run?.takeIf { it.accepted }?.progress else null
                        }
                        log("The socket is open but gets no events; opening it again", important = true)
                        ended = true
                        reading.cancel()
                    }
                    reading.join()
                    idle.cancel()
                    listening.cancel()
                }
                if (!ended) socketWatch.lost()
                if (!socketWanted.value) continue
                _server.update { it.copy(socket = SocketState.Reconnecting) }
                // Coming back to the app tries again at once instead of waiting the pause out.
                withTimeoutOrNull(backoffMs) { kick.first() }
                backoffMs = (backoffMs * 2).coerceAtMost(30_000L)
            }
        }
    }

    private fun handle(event: SocketEvent) {
        when (event) {
            SocketEvent.Opened -> {
                _server.update { it.copy(socket = SocketState.Connected) }
                log("Socket open (client ${clientId.take(8)})", important = true)
                afterReconnect()
            }
            is SocketEvent.Closed -> log("Socket closed: ${event.code} ${event.reason}", important = true)
            is SocketEvent.Failed -> log("Socket error: ${friendlyError(event.error)}${event.httpCode?.let { " (HTTP $it)" } ?: ""}", important = true)
            is SocketEvent.Binary -> when (val frame = event.frame) {
                is BinaryFrame.Preview -> logThrottled("preview", "preview frames arriving (node ${frame.displayNodeId ?: frame.nodeId})")
                is BinaryFrame.Text -> log("text from node ${frame.nodeId}: ${frame.text.take(100)}")
                is BinaryFrame.Unknown -> log("binary frame type ${frame.type} (${frame.size} B)")
            }
            is SocketEvent.Message -> handleMessage(event)
        }
    }

    private fun handleMessage(m: SocketEvent.Message) {
        testJob.onMessage(m)
        val pid = m.promptId?.take(8)
        when (m.type) {
            "status" -> {
                val remaining = (m.data["status"] as? JsonObject)?.let { it["exec_info"] as? JsonObject }
                    ?.let { (it["queue_remaining"] as? JsonPrimitive)?.intOrNull }
                _server.update { it.copy(queueRemaining = remaining) }
                log("status: queue $remaining")
                if (_screens.value.lastOrNull() == Screen.Queue) scheduleQueueRefresh()
                refreshShownJob()
            }
            "progress" -> logThrottled("progress", "progress ${m.data.str("value")}/${m.data.str("max")} node ${m.data.str("node")} [$pid]")
            "progress_state" -> logThrottled("progress_state", "progress_state [$pid]")
            "executing" -> log("executing node ${m.data.str("node") ?: "(done)"} [$pid]")
            "executed" -> {
                val output = m.data["output"] as? JsonObject
                log("executed node ${m.data.str("node")}: ${output?.keys?.joinToString() ?: "-"} [$pid]", important = true)
                if (m.promptId != null && m.promptId == testJob.promptId) showTestOutput(output)
            }
            "execution_start", "execution_cached", "execution_success", "execution_interrupted" -> {
                log("${m.type} [$pid]", important = m.type != "execution_cached")
                if (m.type != "execution_cached" && _screens.value.lastOrNull() == Screen.Queue) scheduleQueueRefresh()
                if (m.type == "execution_success" || m.type == "execution_interrupted") jobEnded()
            }
            "execution_error" -> {
                log("execution_error node ${m.data.str("node_id")}: ${m.data.str("exception_message")} [$pid]", important = true)
                jobEnded()
            }
            // Each of these carries a whole clip; never turn one into text for the log.
            KjPreview.EVENT -> logThrottled(m.type) { "animated preview (KJ) from node ${m.data.str("node_id")}, step ${m.data.str("step")}/${m.data.str("total")}" }
            "feature_flags" -> log("server feature flags received")
            HardwareMonitor.CRYSTOOLS_EVENT -> _server.update { it.copy(monitor = HardwareMonitor.fromCrystools(m.data)) }
            else -> logThrottled(m.type) { "${m.type} ${m.data.toString().take(120)}" }
        }
    }

    // endregion
    // region Library and queue

    fun onQueryChange(value: String) = _library.update { it.copy(query = value) }

    fun refreshLibrary() {
        val api = _session.value?.api ?: return
        _library.update { it.copy(loading = true, error = null) }
        viewModelScope.launch {
            try {
                val files = api.listWorkflows()
                if (!current(api)) return@launch
                _library.update { it.copy(loading = false, files = files) }
                indexWorkflows(api, files)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                if (current(api)) _library.update { it.copy(loading = false, error = friendlyError(e)) }
            }
        }
    }

    /**
     * Whether [api] still talks to the server in use. An answer that arrives after the user moved
     * to another server is dropped, or the old server's workflows and jobs would be listed as the
     * new one's. By address: connecting again to the same server makes a new client for it.
     */
    private fun current(api: ComfyApi): Boolean = _session.value?.api?.address == api.address

    /** Learns each saved workflow's id in the background, reading only files that are new or changed. */
    private fun indexWorkflows(api: ComfyApi, files: List<WorkflowFile>) {
        viewModelScope.launch {
            val server = api.address.toString()
            val ids = withContext(Dispatchers.IO) { runCatching { index.update(server, files) { api.workflowText(it) } }.getOrNull() } ?: return@launch
            // Ids learned by opening a workflow stay only while that file is still in the list.
            val paths = files.mapTo(HashSet()) { it.path }
            if (_session.value?.api === api) _workflowIds.update { known -> ids + known.filter { (id, path) -> id !in ids && path in paths } }
        }
    }

    private fun scheduleQueueRefresh() {
        if (queueRefresh?.isActive == true) return
        queueRefresh = viewModelScope.launch {
            delay(400)
            refreshQueue()
        }
    }

    fun refreshQueue(byUser: Boolean = false) {
        val api = _session.value?.api ?: return
        _queue.update { it.copy(loading = true, pulled = it.pulled || byUser, error = null) }
        viewModelScope.launch {
            try {
                val active = api.jobs(limit = 100, statuses = listOf("in_progress", "pending")).jobs
                val recent = api.jobs(limit = 15, statuses = JobRow.FINISHED).jobs
                val ordered = queueOrder(active)
                // Only the load the pull started ends its spinner; one that was already under way does not.
                if (current(api)) _queue.update { it.copy(loading = false, pulled = it.pulled && !byUser, active = ordered, recent = recent.distinctBy { row -> row.id }) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                if (current(api)) _queue.update { it.copy(loading = false, pulled = it.pulled && !byUser, error = friendlyError(e)) }
            }
        }
    }

    fun cancelJob(promptId: String) {
        val api = _session.value?.api ?: return
        viewModelScope.launch {
            // Marked first: the server may drop the job before its answer arrives.
            controllers.values.forEach { it.markCancelled(promptId) }
            try {
                api.cancelJob(promptId)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                controllers.values.forEach { it.unmarkCancelled(promptId) }
                // A toast, because Cancel is also on the job screen and the notification, and the
                // queue's own message would go with the reload below.
                toast("Cancel failed: ${friendlyError(e)}")
            }
            // Removing a waiting job sends no event; the run screens ask the server what became of theirs.
            controllers.values.forEach { it.reconcileSoon() }
            refreshQueue()
        }
    }

    /** The notification's Cancel that does not ask, which it has while a run is waiting. */
    fun cancelFromNotification(promptId: String) {
        val phase = openRuns().firstOrNull { it.second.progress.promptId == promptId }?.second?.progress?.phase
        if (cancelsAtOnce(phase)) {
            cancelJob(promptId)
        } else if (phase != null) {
            // It started after the button was drawn. Nothing is cancelled; the button that asks takes its place.
            notifications.update(notifications.progress(_activity.value, _notePreview.value, _server.value.socket == SocketState.Connected))
            toast("The run has started. Press Cancel again to stop it.")
        }
    }

    /** The notification's Cancel on a running run: [cancelAsk] holds the question, unless the run is over by now. */
    fun askCancel(promptId: String) {
        _cancelAsk.value = cancelAskFor(openRuns(), promptId)
    }

    fun dismissCancelAsk() {
        _cancelAsk.value = null
    }

    /** The runs of this phone that are not over, each with its workflow's path. */
    private fun openRuns(): List<Pair<String, PhoneRun>> =
        controllers.flatMap { (path, controller) -> controller.state.value.runs.filter { !it.progress.isFinished }.map { path to it } }

    /** Events are not replayed after a disconnect: whatever is on screen is read again. Each run screen does the same for its runs. */
    private fun afterReconnect() {
        when (val top = _screens.value.lastOrNull()) {
            Screen.Queue -> refreshQueue()
            is Screen.Job -> refreshShownJob()
            is Screen.Gallery -> {
                val gallery = _gallery.value
                if (gallery.loaded && !gallery.loading && gallery.workflowId == top.workflowId && gallery.jobs.size <= GALLERY_PAGE) loadGallery(top.workflowId, force = true)
            }
            Screen.Server -> refreshStats()
            else -> {}
        }
    }

    fun refreshStats() {
        val api = _session.value?.api ?: return
        viewModelScope.launch {
            try {
                val stats = api.systemStats()
                if (_session.value?.api === api) _server.update { it.copy(stats = stats) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                // The numbers on screen stay; the socket state already says when the server is away.
            }
        }
    }

    /** `POST /free`: unload the models, and with [alsoCache] drop the cached node results too. */
    fun freeMemory(alsoCache: Boolean) {
        val api = _session.value?.api ?: return
        viewModelScope.launch {
            try {
                api.free(unloadModels = true, freeMemory = alsoCache)
                val busy = (_server.value.queueRemaining ?: 0) > 0
                toast(if (busy) "Asked. The server does it once the running job has finished." else "Asked the server to free its memory.")
                delay(2_500)
                refreshStats()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                toast("Could not free memory: ${friendlyError(e)}")
            }
        }
    }

    // endregion
    // region Saved servers

    /** Connects to one of the saved addresses. Runs being followed on the current server stop being followed. */
    fun connectTo(address: String) {
        _server.update { it.copy(addressInput = address, error = null) }
        connect()
    }

    fun forgetServer(address: String) = saveServers(ServerList.without(_server.value.saved, address))

    private fun saveServers(list: List<String>) {
        prefs.edit().putString(KEY_SERVERS, ServerList.format(list)).apply()
        _server.update { it.copy(saved = list) }
    }

    // endregion
    // region Background following, notifications, shared files

    /** The activity came on screen or left it. */
    fun onVisible(now: Boolean) {
        visible.value = now
        if (now) {
            kick.tryEmit(Unit)
            refreshVpnHint()
            ensureService()
            // The usual reason the first connect fails on a phone is that Tailscale was still off.
            // Coming back to the app (from switching it on, say) tries the saved address again,
            // unless the user is in the middle of typing another one.
            val state = _server.value
            val saved = prefs.getString(KEY_ADDRESS, null)
            if (_session.value == null && !state.connecting && state.error != null && !saved.isNullOrBlank() && state.addressInput.trim() == saved) connect()
        }
    }

    /**
     * [RunService] reports that it started or stopped. [retry]: it stopped because it had nothing
     * left to follow, so a run queued while it was shutting down gets a new service. Not when it
     * gave up (refused by Android, time limit, server unreachable), or it would start in a loop.
     */
    fun serviceAlive(alive: Boolean, retry: Boolean = false) {
        serviceUp.value = alive
        if (!alive && retry) ensureService()
    }

    fun setBackground(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_BACKGROUND, enabled).apply()
        _server.update { it.copy(background = enabled) }
        if (enabled) ensureService()
    }

    /** True once, when Android (13 and later) still needs the user's yes before notifications show. */
    fun shouldAskForNotifications(): Boolean {
        if (Build.VERSION.SDK_INT < 33 || !_server.value.background || prefs.getBoolean(KEY_ASKED_NOTIFY, false)) return false
        prefs.edit().putBoolean(KEY_ASKED_NOTIFY, true).apply()
        return getApplication<Application>().checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
    }

    private fun watch(path: String, controller: RunController) {
        watchers[path] = viewModelScope.launch {
            var before = emptyMap<String, Boolean>() // prompt id -> finished
            controller.state.map { it.runs }.distinctUntilChanged().collect { runs ->
                for (run in runs) if (run.progress.isFinished && before[run.progress.promptId] == false) runEnded(path, run)
                before = runs.associate { it.progress.promptId to it.progress.isFinished }
                updateActivity()
            }
        }
    }

    private fun updateActivity() {
        val open = openRuns()
        // A question about a run that ended, or was left behind with its server, goes by itself.
        _cancelAsk.update { cancelAskFor(open, it?.promptId) }
        // The running one; else the one that has waited longest (a workflow's runs are kept newest first).
        val current = open.firstOrNull { it.second.progress.phase == JobProgress.Phase.RUNNING } ?: open.lastOrNull()
        _activity.value = RunActivity(open.size, current?.first, current?.second)
        // Per run, not per workflow: the next run must not start with the last one's picture.
        val key = current?.let { it.first + "|" + it.second.progress.promptId }
        if (key != previewKey) {
            previewKey = key
            previewWatch?.cancel()
            _notePreview.value = null
            previewWatch = current?.first?.let { controllers[it] }?.let { controller ->
                viewModelScope.launch {
                    controller.preview.collectLatest { frame ->
                        // On screen the run screen shows the frame itself; this copy is for the notification.
                        if (visible.value || !serviceUp.value) return@collectLatest
                        val image = frame?.image?.takeIf { frame.promptId == _activity.value.run?.progress?.promptId }
                        _notePreview.value = image?.let { withContext(Dispatchers.Default) { scaled(it.asAndroidBitmap(), 256) } }
                    }
                }
            }
        }
        ensureService()
    }

    /** Starts [RunService] when there is a run to follow. Only from the foreground: Android refuses it otherwise. */
    private fun ensureService() {
        if (_activity.value.open == 0 || !_server.value.background || serviceUp.value || !visible.value) return
        val app = getApplication<Application>()
        serviceUp.value = true // until the service says otherwise, so a second start is not sent while the first is on its way
        try {
            ContextCompat.startForegroundService(app, Intent(app, RunService::class.java))
        } catch (e: Exception) {
            serviceUp.value = false
        }
    }

    /** A run ended. While the app is off screen that is worth a notification, with the result when it is an image. */
    private fun runEnded(path: String, run: PhoneRun) {
        if (visible.value || !_server.value.background) return
        val progress = run.progress
        // Cancelled by the user, here or on the desktop: nothing to tell.
        if (progress.phase == JobProgress.Phase.INTERRUPTED && progress.error == null) return
        val name = path.substringAfterLast('/').removeSuffix(".json")
        val loader = images
        viewModelScope.launch {
            val first = ResultItem.from(progress.outputs).filterIsInstance<ResultItem.Media>().firstOrNull { it.output.kind == JobOutput.File.Kind.IMAGE }
            val picture = if (first != null && loader != null) loader.load(loader.thumbnailUrl(first.output.file), 512)?.asAndroidBitmap() else null
            val small = picture?.let { withContext(Dispatchers.Default) { scaled(it, 640) } }
            notifications.done(name, run, small)
        }
    }

    private fun scaled(source: Bitmap, maxPx: Int): Bitmap {
        val scale = maxPx.toFloat() / maxOf(source.width, source.height)
        if (scale >= 1f) return source
        return Bitmap.createScaledBitmap(source, (source.width * scale).toInt().coerceAtLeast(1), (source.height * scale).toInt().coerceAtLeast(1), true)
    }

    /** Files shared from another app. They wait until a workflow's input takes them. */
    fun receiveShared(received: List<Uri>) {
        // Only what another app offers through its content provider. A `file:` link is read with
        // this app's own rights, so it could name this app's private files and have them uploaded;
        // links to this app's own share folder are refused for the same reason.
        val own = getApplication<Application>().packageName + Exports.AUTHORITY_SUFFIX
        val uris = received.filter { it.scheme == ContentResolver.SCHEME_CONTENT && it.authority != own }
        if (uris.isEmpty()) return
        _shared.value = uris
        // A run screen can take them where it is; otherwise back to the list to pick a workflow.
        _screens.update { stack ->
            when {
                stack.lastOrNull() is Screen.Run -> stack
                Screen.Library in stack -> stack.take(stack.indexOf(Screen.Library) + 1)
                else -> stack
            }
        }
    }

    /** Some of the shared files were uploaded; the others wait for another try. */
    fun sharedSent(sent: List<Uri>) = _shared.update { it - sent.toSet() }

    fun clearShared() {
        _shared.value = emptyList()
    }

    // endregion
    // region Gallery and jobs

    /** Loads the first page for [workflowId]; keeps what is there when the same filter is already loaded and [force] is off. */
    fun loadGallery(workflowId: String?, force: Boolean = false) {
        val api = _session.value?.api ?: return
        val current = _gallery.value
        if (!force && current.workflowId == workflowId && (current.loaded || current.loading)) return
        galleryJob?.cancel()
        _gallery.value = (if (current.workflowId == workflowId) current else GalleryState(workflowId)).copy(loading = true, error = null)
        galleryJob = viewModelScope.launch {
            try {
                val page = api.jobs(limit = GALLERY_PAGE, statuses = JobRow.FINISHED, workflowId = workflowId)
                _gallery.value = GalleryState(
                    workflowId, loaded = true, jobs = page.jobs.distinctBy { it.id }, hasMore = (page.pagination?.hasMore ?: false) && page.jobs.isNotEmpty(),
                    total = page.pagination?.total ?: page.jobs.size, nextOffset = page.jobs.size,
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _gallery.update { it.copy(loading = false, error = friendlyError(e)) }
            }
        }
    }

    /** After an error: loads again whatever failed, the first page or the next one. */
    fun retryGallery() {
        val current = _gallery.value
        if (current.loaded) {
            _gallery.update { it.copy(error = null) }
            loadMoreGallery()
        } else {
            loadGallery(current.workflowId, force = true)
        }
    }

    fun loadMoreGallery() {
        val api = _session.value?.api ?: return
        val current = _gallery.value
        if (current.loading || !current.hasMore) return
        _gallery.update { it.copy(loading = true, error = null) }
        galleryJob = viewModelScope.launch {
            try {
                val page = api.jobs(limit = GALLERY_PAGE, statuses = JobRow.FINISHED, offset = current.nextOffset, workflowId = current.workflowId)
                // Jobs that finished since the first page moved every row down; skip the repeats.
                _gallery.update { s ->
                    val known = s.jobs.mapTo(HashSet()) { it.id }
                    val added = page.jobs.filter { it.id !in known }
                    s.copy(
                        loading = false, jobs = s.jobs + added.distinctBy { it.id }, hasMore = (page.pagination?.hasMore ?: false) && page.jobs.isNotEmpty(),
                        total = page.pagination?.total ?: s.total, nextOffset = s.nextOffset + page.jobs.size,
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _gallery.update { it.copy(loading = false, error = friendlyError(e)) }
            }
        }
    }

    fun loadJob(id: String, quiet: Boolean = false) {
        val api = _session.value?.api ?: return
        if (_job.value?.id != id) _job.value = JobState(id)
        else if (!quiet) _job.update { it?.copy(loading = true, error = null) }
        jobLoad?.cancel()
        jobLoad = viewModelScope.launch {
            try {
                val detail = api.jobDetail(id)
                _job.update { if (it?.id == id) JobState(id, loading = false, detail = detail, gone = detail == null) else it }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _job.update { if (it?.id == id) it.copy(loading = false, error = friendlyError(e)) else it }
            }
        }
    }

    /** A job screen that shows a waiting or running job follows it as the queue moves. */
    private fun refreshShownJob() {
        val shown = (_screens.value.lastOrNull() as? Screen.Job)?.id ?: return
        val state = _job.value ?: return
        if (state.id == shown && state.detail?.row?.isActive == true) loadJob(shown, quiet = true)
    }

    private fun jobEnded() {
        refreshShownJob()
        val top = _screens.value.lastOrNull() as? Screen.Gallery ?: return
        // Only while the first page is all that is loaded, so a long scroll is not thrown away.
        if (_gallery.value.jobs.size <= GALLERY_PAGE) viewModelScope.launch {
            delay(600) // the server writes the history entry just after the event
            // The user may have moved on meanwhile; only refresh what is still on screen.
            val now = _screens.value.lastOrNull() as? Screen.Gallery ?: return@launch
            if (now == top && _gallery.value.workflowId == now.workflowId && !_gallery.value.loading) loadGallery(now.workflowId, force = true)
        }
    }

    /**
     * "Reuse settings": opens the workflow a job came from with that job's values as phone values.
     * Returns why it cannot, or null when the run screen was opened.
     */
    fun reuse(detail: JobDetail): String? {
        val graph = detail.workflow ?: return "This job was queued without its workflow, so its settings can't be read."
        val path = workflowPath(detail.row.workflowId)
            ?: return "The workflow this job came from is not among the workflows saved on the server."
        val controller = controller(path) ?: return "Not connected to a server."
        controller.reuse(graph, detail.row.createTime)
        // Back to the run screen if this started there, instead of stacking a second one.
        _screens.update { stack ->
            val at = stack.indexOf(Screen.Run(path))
            if (at >= 0) stack.take(at + 1) else stack + Screen.Run(path)
        }
        return null
    }

    fun saveToPhone(files: List<OutputFile>) = export(files, "Saving") { api, done ->
        var folder = ""
        for (file in files) {
            folder = exports.save(api, file).folder
            done()
        }
        toast(if (files.size == 1) "Saved to $folder" else "Saved ${files.size} files to the phone's ${Exports.FOLDER} folders")
    }

    fun share(files: List<OutputFile>) = export(files, "Preparing") { api, done ->
        val uris = files.map { file -> exports.cacheForSharing(api, file).also { done() } }
        exports.share(uris, Exports.commonMime(files.map { it.filename }))
    }

    fun shareText(text: String) = runCatching { exports.shareText(text) }.onFailure { toast("No app on this phone can take text.") }

    private fun export(files: List<OutputFile>, verb: String, work: suspend (ComfyApi, done: () -> Unit) -> Unit) {
        val api = _session.value?.api ?: return
        if (files.isEmpty() || _exporting.value != null) return
        var count = 0
        fun label() = if (files.size == 1) "$verb…" else "$verb ${count + 1} of ${files.size}…"
        _exporting.value = label()
        viewModelScope.launch {
            try {
                work(api) {
                    count++
                    if (count < files.size) _exporting.value = label()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                toast("$verb failed: ${friendlyError(e)}")
            } finally {
                _exporting.value = null
            }
        }
    }

    private fun toast(text: String) = android.widget.Toast.makeText(getApplication(), text, android.widget.Toast.LENGTH_LONG).show()

    // endregion
    // region Connection test job (Phase 0)

    /** Queues the [TestJob]. */
    fun queueTestJob() {
        val client = _session.value?.api ?: return
        _server.update { it.copy(testOutput = null) }
        viewModelScope.launch {
            try {
                log("Queued test job ${testJob.queue(client, clientId)}", important = true)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _server.update { it.copy(testJobState = "Queue failed: ${friendlyError(e)}") }
                log("Queue failed: ${e.message}", important = true)
            }
        }
    }

    private fun showTestOutput(output: JsonObject?) {
        val loader = images ?: return
        val first = (output?.get("images") as? JsonArray)?.firstOrNull() ?: return
        val file = runCatching { ComfyJson.decodeFromJsonElement<OutputFile>(first) }.getOrNull() ?: return
        viewModelScope.launch {
            val bitmap = loader.load(loader.thumbnailUrl(file), 256)
            _server.update { it.copy(testOutput = bitmap) }
        }
    }

    // endregion

    fun clearLog() {
        _eventLog.value = emptyList()
    }

    private fun refreshVpnHint() {
        val cm = getApplication<Application>().getSystemService(ConnectivityManager::class.java)
        val vpn = cm?.activeNetwork?.let { cm.getNetworkCapabilities(it) }
            ?.hasTransport(NetworkCapabilities.TRANSPORT_VPN) ?: false
        _server.update { it.copy(vpnActive = vpn) }
    }

    /**
     * Custom nodes can broadcast their own events several times a second, and progress comes once
     * per step. Log each type the first time, then at most once per [THROTTLE_MS].
     */
    private fun logThrottled(type: String, text: String) = logThrottled(type) { text }

    /** [text] is only built when the line is written, so a large event costs nothing while throttled. */
    private fun logThrottled(type: String, text: () -> String) {
        val now = System.currentTimeMillis()
        val (last, skipped) = throttle[type] ?: (0L to 0)
        if (now - last >= THROTTLE_MS) {
            throttle[type] = now to 0
            log(if (skipped > 0) "${text()}  (+$skipped more)" else text())
        } else {
            throttle[type] = last to skipped + 1
        }
    }

    private fun log(text: String, important: Boolean = false) {
        val line = LogLine(TIME.format(Date()), text, important)
        _eventLog.update { lines -> ArrayList<LogLine>(minOf(lines.size + 1, LOG_LINES)).apply { add(line); addAll(lines.take(LOG_LINES - 1)) } }
    }

    override fun onCleared() {
        controllers.values.forEach { it.close() }
    }

    private fun JsonObject.str(key: String): String? = (this[key] as? JsonPrimitive)?.contentOrNull

    private companion object {
        const val KEY_ADDRESS = "address"
        const val KEY_CLIENT_ID = "client_id"
        const val KEY_SERVERS = "servers"
        const val KEY_BACKGROUND = "background"
        const val KEY_ASKED_NOTIFY = "asked_notifications"

        /** How long the socket stays open after the app left the screen with nothing to follow. */
        const val IDLE_CLOSE_MS = 60_000L
        const val FOLLOW_CHECK_MS = 180_000L
        const val THROTTLE_MS = 10_000L
        const val GALLERY_PAGE = 60
        const val LOG_LINES = 300
        val TIME = SimpleDateFormat("HH:mm:ss", Locale.US)
    }
}

/** A sentence a person can act on, for errors from the network or the server. */
fun friendlyError(e: Throwable): String = when (e) {
    is UnknownHostException -> "Can't find that host. Check that Tailscale is connected on this phone and the name is right."
    is ConnectException -> "The server refused the connection. Is ComfyUI running, and is tailscale serve pointing at it?"
    is SocketTimeoutException -> "The server didn't answer in time."
    is SSLException -> "Secure connection failed: ${e.message}"
    is PromptRejectedException -> e.message
    is ComfyHttpException -> when (e.code) {
        403 -> "The server rejected the request (403)."
        404 -> "The server doesn't have this any more (404). It may have been renamed or deleted there."
        else -> "Server error ${e.code}: ${e.body.take(200)}"
    }
    else -> e.message ?: e.javaClass.simpleName
}

/** [friendlyError] for the first contact with an address, where a 404 means that something else answers there. */
internal fun connectError(e: Throwable): String =
    if (e is ComfyHttpException && e.code == 404) "Reached a web server, but it doesn't look like ComfyUI (404)." else friendlyError(e)

/** Running first, then pending in the order they will run. Each job once: the list on screen cannot hold the same id twice. */
internal fun queueOrder(active: List<JobRow>): List<JobRow> =
    active.sortedWith(compareBy<JobRow> { it.status != "in_progress" }.thenBy { it.priority ?: 0.0 }).distinctBy { it.id }

/**
 * Loads result images over the session's HTTP client, scaled down while decoding, with a small
 * memory cache ([PictureStore]). Coil would do this too; at this size a few lines avoid the dependency.
 */
class ImageLoader(private val api: ComfyApi) {
    private val pictures =
        PictureStore(cacheKilobytes(), fetch = api::bytes, decode = ::decode, shrink = ::shrink) { image: ImageBitmap ->
            (image.width.toLong() * image.height * 4 / 1024).toInt()
        }

    fun thumbnailUrl(file: OutputFile): String = api.thumbnailUrl(file)

    fun fullUrl(file: OutputFile): String = api.viewUrl(file)

    fun cached(url: String, maxPx: Int): ImageBitmap? = pictures.cached(url, maxPx)

    /** The file's bytes when it is an animation; null when it is a still picture, which [load] then has ready, or cannot be fetched. */
    suspend fun animation(url: String, maxPx: Int): ByteArray? = pictures.animation(url, maxPx)

    suspend fun load(url: String, maxPx: Int): ImageBitmap? = pictures.load(url, maxPx)

    companion object {
        /** A quarter of the app's heap limit, between 32 and 128 MB: room for a screen of thumbnails and the last few full-size results. */
        private fun cacheKilobytes(): Int = (Runtime.getRuntime().maxMemory() / 4 / 1024).coerceIn(32L * 1024, 128L * 1024).toInt()

        fun decode(bytes: ByteArray, maxPx: Int): ImageBitmap? {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
            var sample = 1
            while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= maxPx) sample *= 2
            val options = BitmapFactory.Options().apply { inSampleSize = sample }
            return BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)?.asImageBitmap()
        }

        /** Halved as often as [decode] would have, one step at a time so that every pixel counts. */
        private fun shrink(image: ImageBitmap, maxPx: Int): ImageBitmap {
            var bitmap = image.asAndroidBitmap()
            while (maxOf(bitmap.width, bitmap.height) / 2 >= maxPx) {
                bitmap = Bitmap.createScaledBitmap(bitmap, (bitmap.width / 2).coerceAtLeast(1), (bitmap.height / 2).coerceAtLeast(1), true)
            }
            return bitmap.asImageBitmap()
        }
    }
}
