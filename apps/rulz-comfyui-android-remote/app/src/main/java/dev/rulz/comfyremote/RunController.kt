package dev.rulz.comfyremote

import androidx.compose.ui.graphics.ImageBitmap
import dev.rulz.comfy.client.BinaryFrame
import dev.rulz.comfy.client.ComfyHttpException
import dev.rulz.comfy.client.InputProblem
import dev.rulz.comfy.client.JobProgress
import dev.rulz.comfy.client.KjPreview
import dev.rulz.comfy.client.PromptRejectedException
import dev.rulz.comfy.client.SocketEvent
import dev.rulz.comfy.core.workflow.AfterQueue
import dev.rulz.comfy.core.workflow.ConversionIssue
import dev.rulz.comfy.core.workflow.ConversionResult
import dev.rulz.comfy.core.workflow.FormField
import dev.rulz.comfy.core.workflow.FormNode
import dev.rulz.comfy.core.workflow.ImageBatch
import dev.rulz.comfy.core.workflow.LayoutEngine
import dev.rulz.comfy.core.workflow.LayoutPrefs
import dev.rulz.comfy.core.workflow.NodeDefinitions
import dev.rulz.comfy.core.workflow.NodeMode
import dev.rulz.comfy.core.workflow.PastRun
import dev.rulz.comfy.core.workflow.RunLayout
import dev.rulz.comfy.core.workflow.SectionKind
import dev.rulz.comfy.core.workflow.PromptBuilder
import dev.rulz.comfy.core.workflow.ValueKey
import dev.rulz.comfy.core.workflow.Workflow
import dev.rulz.comfy.core.workflow.WorkflowEditor
import dev.rulz.comfy.core.workflow.WorkflowForm
import java.io.File
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/** One run this phone queued for the workflow. */
data class PhoneRun(
    val number: Int,
    val progress: JobProgress,
    /** Node id -> title, from the prompt that was sent, for "running: KSampler". */
    val titles: Map<String, String>,
    val nodeCount: Int,
    /** Preview frames received for this run. One per sampler step is what the server sends. */
    val frames: Int = 0,
    /** The server has taken the job. Until then it is not an error for the server not to know it. */
    val accepted: Boolean = false,
    /** The socket was away during the run, so some of its results may be known only to the server. */
    val missedEvents: Boolean = false,
)

/**
 * What the live card shows for a run while it samples: the server's standard still frame, or what
 * KJNodes' preview node sends (PLAN.md section 8). Exactly one of [image], [clip], [animation] is set.
 */
class PreviewFrame(
    val promptId: String,
    val nodeId: String?,
    /** Counts up with every frame, so a clip written to the same file again still counts as new. */
    val number: Int,
    val image: ImageBitmap? = null,
    /** A short MP4 of the whole video, to play in a loop until the next step's clip replaces it. */
    val clip: File? = null,
    /** An animated WebP, as bytes. */
    val animation: ByteArray? = null,
    val width: Int = 0,
    val height: Int = 0,
) {
    val aspect: Float get() = if (width > 0 && height > 0) width.toFloat() / height else 1f
}

/** A server-side input problem, placed on the section it belongs to where possible. */
data class ShownProblem(val title: String, val text: String)

data class RunUiState(
    val loading: Boolean = true,
    val loadError: String? = null,
    val name: String = "",
    val form: WorkflowForm? = null,
    /** The phone's values, on top of the server file. */
    val values: Map<ValueKey, JsonElement> = emptyMap(),
    /** Why the workflow cannot be run from the phone (D4), from converting it with the current values. */
    val problems: List<ConversionIssue> = emptyList(),
    val warnings: List<ConversionIssue> = emptyList(),
    val queueing: Boolean = false,
    val queueError: String? = null,
    val rejected: List<ShownProblem> = emptyList(),
    /** What the server said about a value when it refused the last run (`node_errors`), shown on that value. */
    val fieldProblems: Map<ValueKey, String> = emptyMap(),
    val batchCount: Int = 1,
    /** Newest first. */
    val runs: List<PhoneRun> = emptyList(),
    /** The workflow as loaded from the server, without the phone's values. */
    val baseWorkflow: Workflow? = null,
    /** The generated run screen, with the user's pins, hides, renames and moves applied. */
    val layout: RunLayout? = null,
    val prefs: LayoutPrefs = LayoutPrefs(),
    /** The value each seed had in the last run queued from here, for "use last". */
    val lastUsed: Map<ValueKey, JsonElement> = emptyMap(),
    /** "Uploading 2 of 3…" while files go to the server. */
    val uploading: String? = null,
    /** A message about something that just failed outside a run, such as an upload. */
    val notice: String? = null,
    /** A message about something that worked and changed the screen, such as loading a past run's settings. */
    val info: String? = null,
    /** A past run's settings are being loaded; nothing may be queued until they are in place. */
    val reusing: Boolean = false,
    /** The last "Reset all values" or "Reuse settings" replaced values of the phone's, which [RunController.undo] brings back. */
    val canUndo: Boolean = false,
) {
    fun valueOf(field: FormField): JsonElement = values[field.key] ?: field.savedValue

    fun controlOf(field: FormField): String? =
        field.control?.let { key -> (values[key] as? JsonPrimitive)?.content ?: (baseWorkflow?.let { WorkflowEditor.valueOf(it, key) } as? JsonPrimitive)?.content }
}

/**
 * Everything about one workflow on the phone: loading it and the node definitions it needs, the
 * phone's values, queueing runs, and following them through socket events and preview frames.
 */
class RunController(
    parent: CoroutineScope,
    private val session: Session,
    val path: String,
    private val store: OverrideStore,
    private val layoutStore: LayoutStore,
    private val files: PhoneFiles,
    /** A folder for the clips of animated previews; each workflow uses its own subfolder. */
    previewCache: File,
    private val onWorkflowId: (String) -> Unit,
) {
    private val _state = MutableStateFlow(RunUiState(name = path.removeSuffix(".json")))
    val state: StateFlow<RunUiState> = _state.asStateFlow()

    /**
     * Something this screen did in the background failed in a way nothing else caught, for example
     * a workflow shaped so that converting it throws. It is reported on the screen; without this
     * the whole app would close, and with it the runs being followed.
     */
    private val unexpected = CoroutineExceptionHandler { _, e ->
        _state.update { it.copy(notice = "Something went wrong: ${e.message ?: e.javaClass.simpleName}") }
    }
    private val scope = CoroutineScope(parent.coroutineContext + SupervisorJob(parent.coroutineContext[Job]) + unexpected)

    /** The two small files of this workflow are read and written one at a time, in the order asked for. */
    private val disk = Dispatchers.IO.limitedParallelism(1)

    /** Kept apart from [state] so a new frame redraws the preview, not the whole form. */
    private val _preview = MutableStateFlow<PreviewFrame?>(null)
    val preview: StateFlow<PreviewFrame?> = _preview.asStateFlow()

    private var base: Workflow? = null
    private var definitions = NodeDefinitions(emptyMap())
    private var stored = LinkedHashMap<ValueKey, StoredValue>()
    /** The phone's values that a reset or a past run's settings replaced, kept in memory for [undo]. */
    private var replaced: LinkedHashMap<ValueKey, StoredValue>? = null
    private var runNumber = 0
    private var controlUsed = false
    private val frames = Channel<BinaryFrame.Preview>(Channel.CONFLATED)
    /** KJ preview events, with the run they belong to. Decoded off the main thread; the newest wins. */
    private val kjFrames = Channel<Pair<String, JsonObject>>(Channel.CONFLATED)
    /** Runs that get KJ previews; the standard frames of the same run are then left out. */
    private val kjRuns = HashSet<String>()
    private val clipDir = File(previewCache, storeFile(previewCache, session.serverKey, path).nameWithoutExtension)
    private var shown = 0
    private var saveJob: Job? = null
    /** Values changed since the last save, still waiting out the pause of [scheduleSave]. */
    private var unsaved: List<StoredValue>? = null
    /** Counts the past runs whose settings were loaded, to notice one that came while a run was being sent. */
    private var pastLoads = 0
    /** Runs this phone asked the server to cancel. When the server then no longer knows one, that is no surprise. */
    private val cancelledHere = HashSet<String>()
    /** How often the socket has opened, to notice a reconnect that happened while a request was under way. */
    private var opens = 0
    /** A past run's graph to load values from, once the workflow is loaded. */
    private var pendingPast: Pair<JsonObject, Long?>? = null

    /** The `id` inside the workflow file, which the server's jobs carry as `workflow_id`. */
    val workflowId: String? get() = (base?.source?.get("id") as? JsonPrimitive)?.takeIf { it.isString }?.content

    init {
        load()
        scope.launch { session.events.collect(::onEvent) }
        // Only a run that is not over shows its preview. Once it is over, or dropped from the list,
        // the picture would stay in memory for as long as this workflow does.
        scope.launch { _state.collect { s -> _preview.value?.let { if (!s.follows(it.promptId)) _preview.value = null } } }
        scope.launch {
            for (frame in frames) {
                val image = withContext(Dispatchers.Default) { ImageLoader.decode(frame.image, 1024) } ?: continue
                val id = frame.promptId.orEmpty()
                if (id in kjRuns) continue
                show(PreviewFrame(id, frame.displayNodeId ?: frame.nodeId, ++shown, image = image, width = image.width, height = image.height))
            }
        }
        scope.launch {
            var clips = 0
            for ((promptId, data) in kjFrames) {
                val preview = withContext(Dispatchers.Default) { KjPreview.parse(data) } ?: continue
                val frame =
                    try {
                        when {
                            preview.isVideo -> {
                                // The player may still be reading the previous clip, so the files take turns.
                                val file = File(clipDir, "clip-${clips++ % CLIP_FILES}.mp4")
                                withContext(Dispatchers.IO) {
                                    clipDir.mkdirs()
                                    // Written beside it and moved into place: a player that still has
                                    // the old file open keeps reading the old clip.
                                    val part = File(clipDir, file.name + ".part")
                                    part.writeBytes(preview.bytes)
                                    if (!part.renameTo(file)) {
                                        file.delete()
                                        if (!part.renameTo(file)) error("Could not store the preview clip.")
                                    }
                                }
                                PreviewFrame(promptId, preview.nodeId, ++shown, clip = file, width = preview.width ?: 0, height = preview.height ?: 0)
                            }
                            preview.isAnimatedImage ->
                                PreviewFrame(promptId, preview.nodeId, ++shown, animation = preview.bytes, width = preview.width ?: 0, height = preview.height ?: 0)
                            else -> {
                                val image = withContext(Dispatchers.Default) { ImageLoader.decode(preview.bytes, 1024) } ?: continue
                                PreviewFrame(promptId, preview.nodeId, ++shown, image = image, width = image.width, height = image.height)
                            }
                        }
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Throwable) {
                        continue // a full disk must not stop the run from being followed
                    }
                show(frame)
            }
        }
    }

    /** Whether the run [promptId] is on the list and not over. */
    private fun RunUiState.follows(promptId: String): Boolean = runs.any { it.progress.promptId == promptId && !it.progress.isFinished }

    /** Its run may have ended while [frame] was decoded; then nobody will look at it any more. */
    private fun show(frame: PreviewFrame) {
        if (_state.value.follows(frame.promptId)) _preview.value = frame
    }

    fun promptIds(): List<String> = _state.value.runs.map { it.progress.promptId }

    // region Loading

    /** Reads the file and every definition it needs again, for the user who changed something on the desktop. */
    fun reload() = load(fresh = true)

    /**
     * Definitions this connection already has are used at once and checked afterwards, so only
     * classes that are new to it are waited for. With [fresh] nothing is taken from there.
     */
    private fun load(fresh: Boolean = false) {
        // The values kept for undo belong to the copy of the file that is about to be replaced.
        withdrawUndo()
        _state.update { it.copy(loading = true, loadError = null) }
        scope.launch {
            try {
                val text = session.api.workflowText(path)
                val workflow = withContext(Dispatchers.Default) { Workflow.parse(text) }
                val types = workflow.nodeTypes()
                val known = if (fresh) NodeDefinitions(emptyMap()) else session.definitions.kept(types)
                val (old, new) = types.partition { known[it] != null }
                val fetched = session.definitions.fetch(new)
                (workflow.source["id"] as? JsonPrimitive)?.content?.let(onWorkflowId)
                base = workflow
                definitions = known + fetched
                // What was typed a moment ago is not in the file yet, and the file is what counts now.
                // A full disk must not stop the workflow from opening.
                try { saveNow() } catch (_: java.io.IOException) {}
                val (kept, prefs) = withContext(disk) { store.load(session.serverKey, path, workflow) to layoutStore.load(session.serverKey, path) }
                stored = LinkedHashMap(kept)
                val values = stored.mapValues { (_, v) -> v.value }
                val (form, layout) = withContext(Dispatchers.Default) { buildScreen(workflow, values, prefs) }
                _state.update {
                    it.copy(loading = false, form = form, layout = layout, prefs = prefs, values = values, baseWorkflow = workflow)
                }
                check()
                applyPast()
                if (old.isNotEmpty()) scope.launch { refresh(workflow, old, fetched) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                pendingPast = null
                _state.update { it.copy(loading = false, loadError = friendlyError(e), reusing = false) }
            }
        }
    }

    /**
     * Asks again for the definitions that [workflow] was opened with but that were not [fetched] for
     * it: models and input files may have been added since. The screen changes only when an answer did.
     */
    private suspend fun refresh(workflow: Workflow, old: List<String>, fetched: NodeDefinitions) {
        val now =
            try {
                fetched + session.definitions.fetch(old)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                return // The screen works with what it has; the reload button asks again.
            }
        val before = definitions
        val same = withContext(Dispatchers.Default) { now == before }
        // Loaded again meanwhile: that load has its own definitions.
        if (same || base !== workflow) return
        definitions = now
        rebuildScreen()
        check()
    }

    /** Converts with the current values to find what would stop a run, before the user presses Run. */
    private suspend fun check() {
        val result = withContext(Dispatchers.Default) { convert() } ?: return
        _state.update {
            when (val r = result.second) {
                is ConversionResult.Success -> it.copy(problems = emptyList(), warnings = r.warnings)
                is ConversionResult.Refused -> it.copy(problems = r.problems, warnings = r.warnings)
            }
        }
    }

    /**
     * The form and the run screen for the current node modes. Switching a node on or off changes
     * which values exist, so both are rebuilt then; other value changes keep them.
     */
    private fun buildScreen(workflow: Workflow, values: Map<ValueKey, JsonElement>, prefs: LayoutPrefs): Pair<WorkflowForm, RunLayout> {
        val modes = values.filterKeys { it.kind == ValueKey.Kind.MODE }
        val withModes = if (modes.isEmpty()) workflow else Workflow.parse(WorkflowEditor.apply(workflow.source, modes))
        val form = WorkflowForm.build(withModes, definitions)
        return form to LayoutEngine(withModes, form, definitions, server = workflow).build(prefs)
    }

    private fun rebuildScreen() {
        val workflow = base ?: return
        val s = _state.value
        val (form, layout) = buildScreen(workflow, s.values, s.prefs)
        _state.update { it.copy(form = form, layout = layout) }
    }

    /** The workflow with every phone value applied: what a run would send now. */
    private fun current(): Workflow? = base?.let { Workflow.parse(WorkflowEditor.apply(it.source, _state.value.values)) }

    private fun convert(): Pair<Workflow, ConversionResult>? {
        val workflow = base ?: return null
        val patched = Workflow.parse(WorkflowEditor.apply(workflow.source, _state.value.values))
        return patched to PromptBuilder(definitions).build(patched)
    }

    // endregion
    // region Values

    fun setValue(key: ValueKey, value: JsonElement) = setValues(mapOf(key to value))

    private fun setValues(changes: Map<ValueKey, JsonElement>) {
        val workflow = base ?: return
        if (changes.isNotEmpty()) withdrawUndo() // a run that moves no seed on changes nothing
        for ((key, value) in changes) {
            val serverValue = WorkflowEditor.valueOf(workflow, key) ?: JsonNull
            if (value == serverValue) stored.remove(key)
            else stored[key] = StoredValue.of(key, value, serverValue)
        }
        _state.update { it.copy(values = stored.mapValues { (_, v) -> v.value }, rejected = emptyList(), queueError = null, fieldProblems = it.fieldProblems - changes.keys) }
        afterChange(changes.keys)
    }

    fun resetValue(key: ValueKey) {
        if (stored.remove(key) == null) return
        withdrawUndo()
        _state.update { it.copy(values = stored.mapValues { (_, v) -> v.value }) }
        afterChange(setOf(key))
    }

    fun resetAll() {
        if (stored.isEmpty()) return
        val keys = stored.keys.toSet()
        replaced = LinkedHashMap(stored)
        stored.clear()
        _state.update { it.copy(values = emptyMap(), rejected = emptyList(), queueError = null, fieldProblems = emptyMap(), info = "All values are back to the server's.", canUndo = true) }
        afterChange(keys)
    }

    /** Puts back the phone's values from before the last "Reset all values" or "Reuse settings". */
    fun undo() {
        val before = replaced ?: return
        replaced = null
        val keys = stored.keys + before.keys
        stored = before
        _state.update { it.copy(values = stored.mapValues { (_, v) -> v.value }, rejected = emptyList(), queueError = null, fieldProblems = emptyMap(), info = null, canUndo = false) }
        afterChange(keys)
    }

    /** An edit made since then would be lost by going back, so the offer goes. */
    private fun withdrawUndo() {
        replaced = null
        _state.update { it.copy(canUndo = false) }
    }

    private fun afterChange(keys: Set<ValueKey>) {
        if (keys.any { it.kind == ValueKey.Kind.MODE }) {
            rebuildScreen()
            scope.launch { check() }
        }
        scheduleSave()
    }

    /**
     * Loads the values a past job ran with ([graph] is the workflow that job carried), replacing the
     * phone's current values for this workflow. Applied once the workflow is loaded.
     */
    fun reuse(graph: JsonObject, queuedAtMs: Long?) {
        pendingPast = graph to queuedAtMs
        // Set here, before anything suspends, so Run is off from the moment the screen opens.
        _state.update { it.copy(reusing = true) }
        // Read the file again first: the desktop may have saved it since it was opened here, and
        // the values are worked out against the file a run will be built from.
        if (!_state.value.loading) load()
    }

    private suspend fun applyPast() {
        val (graph, queuedAt) = pendingPast ?: return
        pendingPast = null
        try {
            applyPast(graph, queuedAt)
        } finally {
            // A newer request may have arrived meanwhile; it clears the flag when it is done.
            if (pendingPast == null) _state.update { it.copy(reusing = false) } else scope.launch { applyPast() }
        }
    }

    private suspend fun applyPast(graph: JsonObject, queuedAt: Long?) {
        val workflow = base ?: return
        val result =
            try {
                withContext(Dispatchers.Default) { PastRun.values(workflow, Workflow.parse(graph), definitions) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _state.update { it.copy(notice = "Could not read that run's settings: ${e.message ?: e.javaClass.simpleName}") }
                return
            }
        // The file was reloaded while the values were worked out; they belong to the old copy.
        if (base !== workflow) {
            pendingPast = graph to queuedAt
            return
        }
        pastLoads++
        val before = LinkedHashMap(stored)
        stored.clear()
        for ((key, value) in result.values) stored[key] = StoredValue.of(key, value, WorkflowEditor.valueOf(workflow, key) ?: JsonNull)
        // The next run is the past run itself: "before" mode must not move its seeds first.
        controlUsed = false
        val values = stored.mapValues { (_, v) -> v.value }
        val (form, layout) = withContext(Dispatchers.Default) { buildScreen(workflow, values, _state.value.prefs) }
        // Nothing to bring back when there were no values of the phone's, or the run had the same ones.
        replaced = before.takeIf { it.isNotEmpty() && it.mapValues { (_, v) -> v.value } != values }
        val parts = ArrayList<String>()
        val whenText = queuedAt?.let { " queued " + android.text.format.DateUtils.getRelativeTimeSpanString(it, System.currentTimeMillis(), android.text.format.DateUtils.MINUTE_IN_MILLIS) }.orEmpty()
        parts += if (values.isEmpty()) "That run$whenText used the same values as the server's file." else "Loaded the settings of the run$whenText: ${values.size} value${if (values.size == 1) " differs" else "s differ"} from the server's file."
        if (result.newNodes > 0) parts += "${result.newNodes} node${if (result.newNodes == 1) " was" else "s were"} added or replaced on the desktop since then and keep${if (result.newNodes == 1) "s" else ""} the file's values."
        if (result.notSettable.isNotEmpty()) parts += "Not changed, because the phone can't set them: ${result.notSettable.joinToString()}."
        _state.update { it.copy(values = values, form = form, layout = layout, rejected = emptyList(), queueError = null, fieldProblems = emptyMap(), info = parts.joinToString(" "), canUndo = replaced != null) }
        check()
        scheduleSave()
    }

    fun dismissInfo() {
        replaced = null
        _state.update { it.copy(info = null, canUndo = false) }
    }

    /** Switches a node on, or off with [offMode] (bypass, or mute for a node the desktop had muted). */
    fun setEnabled(node: FormNode, enabled: Boolean, offMode: Int) =
        setValue(node.key, JsonPrimitive(if (enabled) NodeMode.ALWAYS else offMode))

    // endregion
    // region Layout preferences

    fun updatePrefs(change: (LayoutPrefs) -> LayoutPrefs) {
        val prefs = change(_state.value.prefs)
        _state.update { it.copy(prefs = prefs) }
        rebuildScreen()
        scope.launch(disk) { layoutStore.save(session.serverKey, path, prefs) }
    }

    fun pin(id: String) = updatePrefs { p -> p.copy(pinned = (p.pinned - id) + id, unpinned = p.unpinned - id, hidden = p.hidden - id) }

    fun unpin(id: String) = updatePrefs { p -> p.copy(pinned = p.pinned - id, unpinned = p.unpinned + id) }

    fun hide(id: String) = updatePrefs { p -> p.copy(hidden = p.hidden + id, pinned = p.pinned - id) }

    fun unhide(id: String) = updatePrefs { p -> p.copy(hidden = p.hidden - id) }

    fun rename(id: String, label: String?) =
        updatePrefs { p -> p.copy(renamed = if (label.isNullOrBlank()) p.renamed - id else p.renamed + (id to label.trim())) }

    fun move(id: String, section: SectionKind?) =
        updatePrefs { p -> p.copy(moved = if (section == null) p.moved - id else p.moved + (id to section), pinned = p.pinned - id, hidden = p.hidden - id) }

    fun resetLayout() = updatePrefs { LayoutPrefs() }

    // endregion
    // region Input files

    /** Puts server input files on a RulZ image batch node, as picking them on the desktop does. */
    fun addToBatch(field: FormField, paths: List<String>) {
        val workflow = current() ?: return
        setValues(ImageBatch.add(workflow, field.key.graph, field.key.nodeId, paths))
    }

    fun clearBatch(field: FormField) = setValues(ImageBatch.clear(field.key.graph, field.key.nodeId))

    /**
     * Uploads files picked on the phone to the server's input folder, in name order (as the desktop
     * does for several files), then hands their server paths to [then]. When one fails the rest is
     * not sent; [then] gets the files that did arrive, with their server paths.
     */
    fun upload(uris: List<android.net.Uri>, then: (sent: List<android.net.Uri>, paths: List<String>) -> Unit) {
        if (uris.isEmpty() || _state.value.uploading != null) return
        scope.launch {
            try {
                val picked = withContext(Dispatchers.IO) { uris.map { files.describe(it) } }.sortedWith(compareBy(NaturalOrder) { it.name })
                val result = sendInOrder(picked) { index, file ->
                    _state.update { it.copy(uploading = "Uploading ${index + 1} of ${picked.size}…", notice = null) }
                    // Length unknown (-1): a provider that reports a wrong size would otherwise break the upload.
                    session.api.uploadInput(file.name, file.mimeType, -1) { files.open(file.uri) }
                }
                result.notice?.let { text -> _state.update { it.copy(notice = text) } }
                if (result.sent.isNotEmpty()) then(result.sent.map { it.uri }, result.paths)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _state.update { it.copy(notice = "Upload failed: ${friendlyError(e)}") }
            } finally {
                _state.update { it.copy(uploading = null) }
            }
        }
    }

    fun dismissNotice() = _state.update { it.copy(notice = null) }

    fun setBatchCount(count: Int) = _state.update { it.copy(batchCount = count.coerceIn(1, 32)) }

    private fun scheduleSave() {
        saveJob?.cancel()
        unsaved = stored.values.toList()
        saveJob = scope.launch {
            delay(400)
            saveNow()
        }
    }

    private suspend fun saveNow() {
        val snapshot = unsaved ?: return
        withContext(disk) { store.save(session.serverKey, path, snapshot) }
        // Still set when a newer change came meanwhile; that one has its own save on the way.
        if (unsaved === snapshot) unsaved = null
    }

    // endregion
    // region Running

    fun run() {
        if (_state.value.queueing || _state.value.reusing) return
        _state.update { it.copy(queueing = true, queueError = null, rejected = emptyList(), fieldProblems = emptyMap()) }
        scope.launch {
            try {
                repeat(_state.value.batchCount) { if (!queueOne()) return@launch }
            } finally {
                _state.update { it.copy(queueing = false) }
            }
        }
    }

    /** Queues one run. False when it could not be queued; the reason is in the state. */
    private suspend fun queueOne(): Boolean {
        val workflow = base ?: return false
        val form = _state.value.form ?: return false
        val settings = session.settings.value
        // "Before" mode changes values before every run except the first, as the desktop does.
        if (settings.controlBefore && controlUsed) {
            val current = Workflow.parse(WorkflowEditor.apply(workflow.source, _state.value.values))
            setValues(AfterQueue.changes(current, form))
        }
        val loadsBefore = pastLoads
        val valuesBefore = _state.value.values
        val (patched, result) = withContext(Dispatchers.Default) { convert() } ?: return false
        val prompt =
            when (result) {
                is ConversionResult.Refused -> {
                    _state.update { it.copy(problems = result.problems, warnings = result.warnings) }
                    return false
                }
                is ConversionResult.Success -> result.prompt
            }

        val promptId = UUID.randomUUID().toString()
        val titles = prompt.mapNotNull { (id, entry) ->
            (((entry as? JsonObject)?.get("_meta") as? JsonObject)?.get("title") as? JsonPrimitive)?.content?.let { id to it }
        }.toMap()
        val run = PhoneRun(++runNumber, JobProgress(promptId, queueRemaining = _state.value.runs.firstOrNull()?.progress?.queueRemaining), titles, prompt.size)
        // Registered before the request, so no event for this prompt can arrive unnoticed.
        _state.update { it.copy(runs = kept(listOf(run) + it.runs)) }
        val opensBefore = opens
        var uncertain = false
        try {
            session.api.queuePrompt(
                prompt = prompt,
                clientId = session.clientId,
                previewMethod = settings.previewMethod,
                // The desktop embeds the graph it queued; images saved by this run then reopen on
                // the desktop with the phone's values.
                extraData = JsonObject(mapOf("extra_pnginfo" to JsonObject(mapOf("workflow" to patched.source)))),
                promptId = promptId,
            )
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            // A dropped connection does not prove the server never got the request; ask it. Twice,
            // because it checks the prompt first and lists the job only after that.
            var queuedAnyway = false
            if (e !is ComfyHttpException && e !is PromptRejectedException) {
                queuedAnyway = knowsJob(promptId)
                if (!queuedAnyway) {
                    delay(1_500)
                    queuedAnyway = knowsJob(promptId)
                }
            }
            if (!queuedAnyway) {
                // A problem with a value goes on that value; the rest (a missing link, a node as a whole) is listed.
                val placed = LinkedHashMap<ValueKey, String>()
                val listed = ArrayList<ShownProblem>()
                for (problem in (e as? PromptRejectedException)?.problems.orEmpty()) {
                    val field = form.fieldFor(problem.nodeId, problem.inputName)
                    if (field == null) listed += describe(problem, titles)
                    else placed[field.key] = listOfNotNull(placed[field.key], listOfNotNull(problem.message, problem.details).joinToString(" — ")).joinToString("\n")
                }
                _state.update { s ->
                    s.copy(
                        runs = s.runs.filterNot { it.progress.promptId == promptId },
                        queueError = friendlyError(e),
                        rejected = listed,
                        fieldProblems = placed,
                    )
                }
                runNumber--
                return false
            }
            uncertain = true
        }
        _state.update { s -> s.copy(runs = s.runs.map { if (it.progress.promptId == promptId) it.copy(accepted = true) else it }) }
        // A reconnect during the request skipped this run, as it was not accepted yet; its events may have been missed.
        if (uncertain || opens != opensBefore) reconcile()
        val used = form.fields.filter { it.control != null }.mapNotNull { f -> WorkflowEditor.valueOf(patched, f.key)?.let { f.key to it } }
        _state.update { it.copy(lastUsed = it.lastUsed + used) }
        // Settings of a past run that were loaded meanwhile are for the next run, exactly as they are.
        if (pastLoads != loadsBefore) return true
        controlUsed = true
        if (!settings.controlBefore) {
            // The form stays usable while the request is under way: go on from what it shows now.
            val now = if (_state.value.values == valuesBefore) patched else current() ?: return true
            setValues(AfterQueue.changes(now, _state.value.form ?: form, sent = patched))
        }
        return true
    }

    private suspend fun knowsJob(promptId: String): Boolean =
        try {
            session.api.job(promptId) != null
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            false
        }

    /** [runs] (newest first) without the oldest ones that are over. A run that is not over is never dropped: nothing would follow it. */
    private fun kept(runs: List<PhoneRun>): List<PhoneRun> = runs.filterIndexed { index, run -> index < MAX_RUNS || !run.progress.isFinished }

    private fun describe(problem: InputProblem, titles: Map<String, String>): ShownProblem {
        val title = titles[problem.nodeId] ?: problem.classType ?: "Node ${problem.nodeId}"
        val input = problem.inputName?.let { "$it: " }.orEmpty()
        return ShownProblem("$title (node ${problem.nodeId})", input + listOfNotNull(problem.message, problem.details).joinToString(" — "))
    }

    /** The user cancelled this job, from here or from the queue screen or the notification. */
    fun markCancelled(promptId: String) {
        if (_state.value.runs.any { it.progress.promptId == promptId }) cancelledHere += promptId
    }

    /** The server did not cancel after all, so losing the job later is a surprise again. */
    fun unmarkCancelled(promptId: String) {
        cancelledHere -= promptId
    }

    fun cancel(promptId: String) {
        markCancelled(promptId)
        scope.launch {
            try {
                session.api.cancelJob(promptId)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                unmarkCancelled(promptId)
                _state.update { it.copy(queueError = "Cancel failed: ${friendlyError(e)}") }
            }
            reconcileSoon()
        }
    }

    private fun onEvent(event: SocketEvent) {
        when (event) {
            is SocketEvent.Message -> {
                if (event.type == KjPreview.EVENT) {
                    // No prompt id in these; only the running job sends previews, and only to its own client.
                    val id = _state.value.runs.firstOrNull { it.progress.phase == JobProgress.Phase.RUNNING }?.progress?.promptId ?: return
                    if (event.data["image"] == null) return
                    val step = (event.data["step"] as? JsonPrimitive)?.content?.toIntOrNull()
                    val total = (event.data["total"] as? JsonPrimitive)?.content?.toIntOrNull()
                    // After a sampler's last step its clip stays up, but a later sampler without the
                    // KJ node must get its standard frames shown again.
                    if (step != null && total != null && total > 0 && step >= total) kjRuns -= id else kjRuns += id
                    _state.update { s -> s.copy(runs = s.runs.map { if (it.progress.promptId == id) it.copy(frames = it.frames + 1) else it }) }
                    kjFrames.trySend(id to event.data)
                    return
                }
                val before = _state.value.runs
                if (before.none { !it.progress.isFinished }) return
                val now = System.currentTimeMillis()
                val after = before.map { it.copy(progress = it.progress.reduce(event, now)) }
                _state.update { s -> s.copy(runs = s.runs.map { run -> after.firstOrNull { it.number == run.number } ?: run }) }
                // A run served entirely from the cache can end without any `executed` event, and those
                // of a run during which the socket was away are not sent again.
                after.filter { run -> (run.progress.phase == JobProgress.Phase.SUCCEEDED && run.progress.outputs.isEmpty() || run.missedEvents && run.progress.isFinished) &&
                    before.any { it.number == run.number && !it.progress.isFinished } }
                    .forEach { fillOutputs(it.progress.promptId) }
            }
            is SocketEvent.Binary -> {
                val frame = event.frame as? BinaryFrame.Preview ?: return
                val id = frame.promptId ?: _state.value.runs.firstOrNull { it.progress.phase == JobProgress.Phase.RUNNING }?.progress?.promptId ?: return
                if (_state.value.runs.none { it.progress.promptId == id } || id in kjRuns) return
                _state.update { s -> s.copy(runs = s.runs.map { if (it.progress.promptId == id) it.copy(frames = it.frames + 1) else it }) }
                frames.trySend(frame.copy(promptId = id))
            }
            // Events are not replayed after a disconnect: ask the server how unfinished runs ended.
            SocketEvent.Opened -> {
                opens++
                _state.update { s -> s.copy(runs = s.runs.map { if (it.progress.isFinished) it else it.copy(missedEvents = true) }) }
                session.definitions.clear()
                reconcile()
            }
            // The server may be restarting, and come back with other nodes.
            is SocketEvent.Closed, is SocketEvent.Failed -> session.definitions.clear()
        }
    }

    private fun fillOutputs(promptId: String) {
        scope.launch {
            var history = runCatching { session.api.history(promptId) }.getOrNull()
            if (history != null && history[promptId] == null) {
                // The history entry is written a moment after the event that ends the run.
                delay(1_500)
                history = runCatching { session.api.history(promptId) }.getOrNull()
            }
            if (history == null) return@launch
            _state.update { s ->
                s.copy(runs = s.runs.map { if (it.progress.promptId == promptId) it.copy(progress = it.progress.withHistoryOutputs(history)) else it })
            }
        }
    }

    /**
     * Asks the server what became of every run that is not over here: finished (from its history),
     * running, still waiting, or gone (removed from the queue while waiting, which sends no event,
     * or lost in a server restart). Used after a reconnect and after a cancel.
     */
    private fun reconcile() {
        val open = _state.value.runs.filter { !it.progress.isFinished && it.accepted }
        if (open.isEmpty()) return
        scope.launch {
            for (run in open) {
                val id = run.progress.promptId
                fun change(how: (JobProgress) -> JobProgress) =
                    _state.update { s -> s.copy(runs = s.runs.map { if (it.progress.promptId == id) it.copy(progress = how(it.progress)) else it }) }
                try {
                    var history = session.api.history(id)
                    if (history[id] == null) {
                        var row = session.api.job(id)
                        if (row == null) {
                            // Asked twice before believing it: a job leaves the queue a moment before its history entry is written.
                            delay(1_500)
                            history = session.api.history(id)
                            if (history[id] == null) row = session.api.job(id)
                        }
                        if (history[id] == null) {
                            val now = System.currentTimeMillis()
                            when {
                                row == null -> {
                                    change { it.lost(now, cancelledHere = id in cancelledHere) }
                                    continue
                                }
                                row.isActive -> {
                                    change { it.withStatus(row.status, now) }
                                    continue
                                }
                                // It ended between the two questions.
                                else -> history = session.api.history(id)
                            }
                        }
                    }
                    val now = System.currentTimeMillis()
                    change { it.reconcile(history, now) }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Throwable) {
                    // Still unreachable; the next reconnect asks again.
                }
            }
        }
    }

    /** [reconcile], after the server has had a moment to act on a cancel. */
    fun reconcileSoon() {
        if (_state.value.runs.none { !it.progress.isFinished }) return
        scope.launch {
            delay(500)
            reconcile()
        }
    }

    // endregion

    fun close() {
        scope.cancel()
        // The save that was waiting went with the scope; this one does not depend on it.
        unsaved?.let { snapshot -> CoroutineScope(disk + unexpected).launch { store.save(session.serverKey, path, snapshot) } }
        unsaved = null
        runCatching { clipDir.deleteRecursively() }
    }

    private companion object {
        const val MAX_RUNS = 20
        const val CLIP_FILES = 3
    }
}
