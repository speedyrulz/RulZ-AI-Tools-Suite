package dev.rulz.comfyremote.ui

import android.Manifest
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.saveable.listSaver
import androidx.compose.runtime.toMutableStateList
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.rulz.comfy.client.JobOutput
import dev.rulz.comfy.client.JobProgress
import dev.rulz.comfy.client.ResultItem
import dev.rulz.comfy.core.workflow.ConversionIssue
import dev.rulz.comfy.core.workflow.Control
import dev.rulz.comfy.core.workflow.FieldItem
import androidx.compose.ui.platform.LocalContext
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.serialization.json.JsonPrimitive
import dev.rulz.comfyremote.AppViewModel
import dev.rulz.comfyremote.ImageLoader
import dev.rulz.comfyremote.PhoneRun
import dev.rulz.comfyremote.PreviewFrame
import dev.rulz.comfyremote.RunController
import dev.rulz.comfyremote.RunUiState
import dev.rulz.comfyremote.Screen

/** The run screen: live view on top, the generated layout below (PLAN.md 7.2), Run at the bottom. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RunScreen(vm: AppViewModel, path: String) {
    val session by vm.session.collectAsStateWithLifecycle()
    val controller = remember(path, session) { vm.controller(path) }
    var menu by remember { mutableStateOf(false) }
    var resettingLayout by rememberSaveable(path) { mutableStateOf(false) }
    // Prompt id and position in that run's results. The results themselves are too large to save.
    var viewing by rememberOverlay<Pair<String, Int>>(path)

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(path.substringAfterLast('/').removeSuffix(".json"), maxLines = 1, overflow = TextOverflow.Ellipsis) },
                navigationIcon = { IconButton(onClick = { vm.back() }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
                actions = {
                    if (controller != null) {
                        IconButton(onClick = controller::reload) { Icon(Icons.Filled.Refresh, "Reload from server") }
                        IconButton(onClick = { menu = true }) { Icon(Icons.Filled.MoreVert, "More") }
                        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                            DropdownMenuItem(text = { Text("Reset all values to the server's") }, onClick = {
                                controller.resetAll()
                                menu = false
                            })
                            DropdownMenuItem(text = { Text("Reset layout (pins, hidden, names, moves)") }, onClick = {
                                if (!controller.state.value.prefs.isEmpty) resettingLayout = true
                                menu = false
                            })
                            DropdownMenuItem(text = { Text("Past results of this workflow") }, enabled = controller.workflowId != null, onClick = {
                                vm.open(Screen.Gallery(controller.workflowId))
                                menu = false
                            })
                        }
                    }
                },
            )
        },
        bottomBar = { if (controller != null) RunBar(vm, controller) },
    ) { padding ->
        if (controller == null) {
            Text("Not connected to a server.", modifier = Modifier.padding(padding).padding(16.dp))
            return@Scaffold
        }
        // The runs change with every sampler step and every preview frame; the form does not depend
        // on them. Read apart, a step redraws the live card only, instead of every control on screen.
        val formFlow = remember(controller) { controller.withoutRuns() }
        val runsFlow = remember(controller) { controller.state.map { it.runs }.distinctUntilChanged() }
        val state by formFlow.collectAsStateWithLifecycle(remember(controller) { controller.state.value.copy(runs = emptyList()) })
        val images = vm.images
        val shared by vm.shared.collectAsStateWithLifecycle()
        val resolver = LocalContext.current.contentResolver
        val open = rememberSaveable(path, saver = listSaver(save = { it.toList() }, restore = { it.toMutableStateList() })) { mutableStateListOf<String>() }
        // What just happened is said below the live card, which may be far above where the user is.
        val list = rememberLazyListState()
        val messages = listOfNotNull(state.queueError?.let { "queueError" to it }, state.notice?.let { "notice" to it }, state.info?.let { "info" to it })
        var seen by rememberSaveable(path) { mutableStateOf(ArrayList<String>()) }
        LaunchedEffect(messages) {
            val new = messages.firstOrNull { it.second !in seen }?.first
            seen = ArrayList(messages.map { it.second })
            if (new != null) {
                withFrameNanos {} // the list takes the new item in first
                // Not when it is already in sight: that would push the live card away for nothing.
                if (list.layoutInfo.visibleItemsInfo.none { it.key == new }) {
                    list.animateScrollToItem(messageRow(new, state, shared = shared.isNotEmpty() && state.layout != null))
                }
            }
        }
        // The window is not resized for the keyboard (edge to edge), so the list makes room itself;
        // otherwise a value in the lower half of the screen is typed into unseen. The bottom bar's
        // height is counted as used first, so only what the keyboard covers beyond it is added.
        LazyColumn(Modifier.fillMaxSize().padding(padding).consumeWindowInsets(padding).imePadding(), state = list, contentPadding = PaddingValues(bottom = 24.dp)) {
            item(key = "live") {
                val runs by runsFlow.collectAsStateWithLifecycle(remember(controller) { controller.state.value.runs })
                val preview by controller.preview.collectAsStateWithLifecycle()
                LiveCard(runs, preview, images, onOpen = { id, index -> viewing = id to index }, onCancel = controller::cancel)
            }
            state.info?.let { info ->
                item(key = "info") {
                    Card(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp)) {
                        Row(Modifier.padding(start = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                            Text(info, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f).padding(vertical = 8.dp))
                            if (state.canUndo) TextButton(onClick = controller::undo) { Text("Undo") }
                            TextButton(onClick = controller::dismissInfo) { Text("OK") }
                        }
                    }
                }
            }
            val inputs = if (shared.isEmpty()) null else state.layout?.fileInputs()
            if (inputs != null) {
                item(key = "shared") {
                    // Only inputs of the kind that was shared; when the kind is unknown, all of them.
                    val type = remember(shared) { runCatching { resolver.getType(shared.first()) }.getOrNull() }
                    val wanted = when {
                        type == null -> null
                        type.startsWith("video/") -> MediaKind.VIDEO
                        type.startsWith("audio/") -> MediaKind.AUDIO
                        else -> MediaKind.IMAGE
                    }
                    val fitting = inputs.filter { wanted == null || (if (it.control == Control.IMAGE_BATCH) MediaKind.IMAGE else mediaKind(it.field)) == wanted }
                    SharedCard(shared.size, fitting, busy = state.uploading != null, onDismiss = vm::clearShared) { target ->
                        // Kept until the upload has worked, so a failed one can be tried again.
                        if (target.control == Control.IMAGE_BATCH) {
                            controller.upload(shared) { sent, paths ->
                                controller.addToBatch(target.field, paths)
                                vm.sharedSent(sent)
                            }
                        } else {
                            controller.upload(shared.take(1)) { _, paths ->
                                controller.setValue(target.field.key, JsonPrimitive(paths.first()))
                                vm.clearShared()
                            }
                        }
                    }
                }
            }
            if (state.loading) item(key = "loading") { Text("Loading workflow and node definitions…", modifier = Modifier.padding(16.dp)) }
            state.loadError?.let { error ->
                item(key = "loadError") { Notice("Could not load this workflow", listOf(error), isError = true) }
            }
            if (state.problems.isNotEmpty()) {
                item(key = "problems") {
                    Notice("This workflow cannot be run from the phone", state.problems.map { it.message }, isError = true)
                }
            }
            if (state.queueError != null) {
                item(key = "queueError") {
                    val marked = state.fieldProblems.size
                    val lines = state.rejected.map { "${it.title}: ${it.text}" } +
                        if (marked > 0) listOf("$marked value${if (marked == 1) " is" else "s are"} marked in red below with what the server said.") else emptyList()
                    Notice(state.queueError ?: "", lines, isError = true)
                }
            }
            state.uploading?.let { text ->
                item(key = "uploading") {
                    Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp)) {
                        Text(text, style = MaterialTheme.typography.bodySmall)
                        LinearProgressIndicator(Modifier.fillMaxWidth())
                    }
                }
            }
            state.notice?.let { notice ->
                item(key = "notice") {
                    Card(
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer),
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp),
                    ) {
                        Row(Modifier.padding(start = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                            Text(notice, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
                            TextButton(onClick = controller::dismissNotice) { Text("OK") }
                        }
                    }
                }
            }
            val layout = state.layout
            if (layout != null) {
                if (layout.sections.isEmpty()) item(key = "empty") { Text("This workflow has no values to set.", modifier = Modifier.padding(16.dp)) }
                runLayout(layout, state, controller, images, open)
            }
            if (state.warnings.isNotEmpty()) item(key = "warnings") { Warnings(state.warnings) }
        }
    }
    if (resettingLayout && controller != null) {
        ConfirmDialog(
            "Reset the layout?", "Your pins, hidden items, new names and moved items for this workflow are removed. Values stay.",
            "Reset layout", "Keep layout", onConfirm = controller::resetLayout, onDismiss = { resettingLayout = false },
        )
    }
    viewing?.let { (id, index) ->
        val items = remember(id, controller) { ResultItem.from(controller?.state?.value?.runs?.firstOrNull { it.progress.promptId == id }?.progress?.outputs.orEmpty()) }
        ResultViewer(vm, items, index) { viewing = null }
    }
}

/** The screen's state without the runs, and only when something other than the runs changed. */
private fun RunController.withoutRuns(): Flow<RunUiState> = state.map { it.copy(runs = emptyList()) }.distinctUntilChanged()

/** Files shared from another app: which of the workflow's file inputs should take them. */
@Composable
private fun SharedCard(count: Int, targets: List<FieldItem>, busy: Boolean, onDismiss: () -> Unit, onUse: (FieldItem) -> Unit) {
    Card(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp)) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            val files = if (count == 1) "1 shared file" else "$count shared files"
            if (targets.isEmpty()) {
                Text("This workflow has no input that can take the $files.", style = MaterialTheme.typography.bodyMedium)
            } else {
                Text("Upload the $files to the server and use ${if (count == 1) "it" else "them"} for:", style = MaterialTheme.typography.bodyMedium)
                for (target in targets) {
                    val single = target.control != Control.IMAGE_BATCH && count > 1
                    OutlinedButton(onClick = { onUse(target) }, enabled = !busy, modifier = Modifier.fillMaxWidth()) {
                        Text(target.label + if (single) " (the first file only)" else "", maxLines = 1, overflow = TextOverflow.Ellipsis)
                    }
                }
            }
            TextButton(onClick = onDismiss) { Text(if (targets.isEmpty()) "OK" else "Not now") }
        }
    }
}

@Composable
private fun RunBar(vm: AppViewModel, controller: RunController) {
    // Android 13 and later: asked once, at the first Run, so finished runs can be announced. The run starts either way.
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { controller.run() }
    val state by remember(controller) { controller.withoutRuns() }.collectAsStateWithLifecycle(remember(controller) { controller.state.value.copy(runs = emptyList()) })
    val ready = state.form != null && state.problems.isEmpty() && !state.loading && !state.reusing
    Surface(tonalElevation = 3.dp, shadowElevation = 6.dp) {
        Row(
            Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text("Runs", style = MaterialTheme.typography.labelLarge)
            OutlinedButton(onClick = { controller.setBatchCount(state.batchCount - 1) }, enabled = state.batchCount > 1, contentPadding = PaddingValues(0.dp), modifier = Modifier.size(40.dp).semantics { contentDescription = "Fewer runs" }) { Text("−") }
            Text("${state.batchCount}", style = MaterialTheme.typography.titleMedium)
            OutlinedButton(onClick = { controller.setBatchCount(state.batchCount + 1) }, contentPadding = PaddingValues(0.dp), modifier = Modifier.size(40.dp).semantics { contentDescription = "More runs" }) { Text("+") }
            Box(Modifier.weight(1f))
            Button(onClick = { if (vm.shouldAskForNotifications()) ask.launch(Manifest.permission.POST_NOTIFICATIONS) else controller.run() }, enabled = ready && !state.queueing) {
                if (state.queueing) {
                    CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
                } else {
                    Icon(Icons.Filled.PlayArrow, null)
                    Text(if (state.batchCount > 1) "Run ×${state.batchCount}" else "Run")
                }
            }
        }
    }
}

/** The newest run: live preview while it samples, then its results. Other runs of this workflow below. */
@Composable
private fun LiveCard(runs: List<PhoneRun>, preview: PreviewFrame?, images: ImageLoader?, onOpen: (promptId: String, index: Int) -> Unit, onCancel: (String) -> Unit) {
    val current = runs.firstOrNull { it.progress.phase == JobProgress.Phase.RUNNING } ?: runs.lastOrNull { !it.progress.isFinished } ?: runs.firstOrNull()
    var stopping by rememberSaveable { mutableStateOf<String?>(null) }
    fun cancel(run: PhoneRun) {
        if (run.progress.phase == JobProgress.Phase.RUNNING) stopping = run.progress.promptId else onCancel(run.progress.promptId)
    }
    runs.firstOrNull { it.progress.promptId == stopping && !it.progress.isFinished }?.let { run ->
        StopRunQuestion("Run ${run.number}", onStop = { onCancel(run.progress.promptId) }, onDismiss = { stopping = null })
    }
    Card(Modifier.fillMaxWidth().padding(16.dp)) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (current == null) {
                Box(
                    Modifier.fillMaxWidth().heightIn(min = 96.dp).clip(RoundedCornerShape(12.dp)).background(MaterialTheme.colorScheme.surfaceVariant),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        "Press Run. The live preview of each sampler step and the result appear here.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(16.dp),
                    )
                }
                return@Column
            }
            val progress = current.progress
            val results = remember(progress.outputs) { ResultItem.from(progress.outputs) }
            val media = results.filterIsInstance<ResultItem.Media>()
            val firstImage = media.firstOrNull { it.output.kind == JobOutput.File.Kind.IMAGE }
            val frame = preview?.takeIf { it.promptId == progress.promptId }
            val shape = RoundedCornerShape(12.dp)
            when {
                // The result replaces the preview once there is one.
                progress.isFinished && firstImage != null ->
                    RemoteImage(
                        images, images?.thumbnailUrl(firstImage.output.file), 1024, "Result",
                        Modifier.fillMaxWidth().aspectRatio(1f).clip(shape).clickable { onOpen(progress.promptId, results.indexOf(firstImage)) },
                        contentScale = ContentScale.Fit,
                    )
                progress.isFinished && media.isNotEmpty() ->
                    ResultTile(images, media.first(), 256, Modifier.fillMaxWidth().heightIn(min = 96.dp).clip(shape).clickable { onOpen(progress.promptId, results.indexOf(media.first())) })
                frame != null && !progress.isFinished -> {
                    val box = Modifier.fillMaxWidth().aspectRatio(frame.aspect.coerceIn(0.4f, 2.5f)).clip(shape)
                    val image = frame.image
                    val clip = frame.clip
                    val animation = frame.animation
                    when {
                        clip != null -> LoopingClip(clip, frame.number, box)
                        animation != null -> AnimatedImage(animation, box)
                        image != null -> Image(image, "Live preview", box, contentScale = ContentScale.Fit)
                    }
                }
                !progress.isFinished ->
                    Box(Modifier.fillMaxWidth().heightIn(min = 120.dp).clip(shape).background(MaterialTheme.colorScheme.surfaceVariant), contentAlignment = Alignment.Center) {
                        Text(
                            if (progress.phase == JobProgress.Phase.QUEUED) "Waiting in the server's queue" else "Waiting for the first preview frame",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(statusLine(current), style = MaterialTheme.typography.titleSmall)
                    detailLine(current)?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
                }
                if (!progress.isFinished) TextButton(onClick = { cancel(current) }, modifier = Modifier.semantics { contentDescription = "Cancel, run ${current.number}" }) { Text("Cancel") }
            }
            val step = progress.step
            val steps = progress.steps
            if (progress.phase == JobProgress.Phase.RUNNING) {
                if (step != null && steps != null && steps > 0) LinearProgressIndicator(progress = { step.toFloat() / steps }, modifier = Modifier.fillMaxWidth())
                else LinearProgressIndicator(Modifier.fillMaxWidth())
            }
            progress.error?.let { error ->
                var expanded by rememberSaveable(progress.promptId) { mutableStateOf(false) }
                Text(error.message, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium)
                if (error.traceback.isNotEmpty()) {
                    TextButton(onClick = { expanded = !expanded }) { Text(if (expanded) "Hide details" else "Show details") }
                    if (expanded) Text(error.traceback.joinToString(""), fontFamily = FontFamily.Monospace, fontSize = 12.sp, lineHeight = 16.sp)
                }
            }
            val tiles = results.filter { it !is ResultItem.Text }
            if (tiles.size > 1 || tiles.any { it != firstImage && it != media.firstOrNull() }) {
                LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    items(tiles) { item ->
                        ResultTile(images, item, 256, Modifier.size(88.dp).clip(RoundedCornerShape(8.dp)).clickable { onOpen(progress.promptId, results.indexOf(item)) })
                    }
                }
            }
            for (text in results.filterIsInstance<ResultItem.Text>()) {
                Text(
                    text.text, style = MaterialTheme.typography.bodyMedium, maxLines = 12, overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.clickable { onOpen(progress.promptId, results.indexOf(text)) },
                )
            }
            val others = runs.filter { it !== current }
            if (others.isNotEmpty()) {
                HorizontalDivider()
                for (run in others.take(6)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(statusLine(run), style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
                        if (!run.progress.isFinished) TextButton(onClick = { cancel(run) }, modifier = Modifier.semantics { contentDescription = "Cancel, run ${run.number}" }) { Text("Cancel") }
                    }
                }
            }
        }
    }
}

private fun statusLine(run: PhoneRun): String {
    val p = run.progress
    val label = "Run ${run.number}: "
    return label + when (p.phase) {
        JobProgress.Phase.QUEUED -> "queued" + (p.queueRemaining?.takeIf { it > 0 }?.let { " · $it in the server's queue" } ?: "")
        JobProgress.Phase.RUNNING -> "running " + (p.runningNode?.let { run.titles[it] ?: "node $it" } ?: "")
        JobProgress.Phase.SUCCEEDED -> "finished" + duration(p)
        JobProgress.Phase.FAILED -> "failed" + (p.error?.nodeId?.let { " in ${run.titles[it] ?: "node $it"}" } ?: "")
        JobProgress.Phase.INTERRUPTED -> "cancelled"
    }
}

private fun detailLine(run: PhoneRun): String? {
    val p = run.progress
    if (p.isFinished) return if (run.frames > 0) previewFrames(run.frames) else null
    if (p.phase != JobProgress.Phase.RUNNING) return null
    val parts = ArrayList<String>()
    if (p.step != null && p.steps != null) parts += "step ${p.step} of ${p.steps}"
    parts += "${p.nodesDone.size.coerceAtMost(run.nodeCount)} of ${run.nodeCount} nodes done"
    if (run.frames > 0) parts += previewFrames(run.frames)
    return parts.joinToString(" · ")
}

private fun duration(p: JobProgress): String {
    val start = p.startedAtMs ?: return ""
    val end = p.finishedAtMs ?: return ""
    val seconds = (end - start) / 1000.0
    return if (seconds < 60) " in %.1f s".format(seconds) else " in %d min %d s".format((seconds / 60).toInt(), (seconds % 60).toInt())
}

@Composable
private fun Notice(title: String, lines: List<String>, isError: Boolean) {
    Card(
        colors = if (isError) CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer) else CardDefaults.cardColors(),
        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp),
    ) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(title, style = MaterialTheme.typography.titleSmall)
            for (line in lines) Text("• $line", style = MaterialTheme.typography.bodySmall)
        }
    }
}

@Composable
private fun Warnings(warnings: List<ConversionIssue>) {
    var open by rememberSaveable { mutableStateOf(false) }
    Column(Modifier.fillMaxWidth().padding(16.dp)) {
        TextButton(onClick = { open = !open }) {
            Text("${warnings.size} note${if (warnings.size == 1) "" else "s"} about how this workflow is sent" + if (open) " ▲" else " ▼")
        }
        if (open) for (w in warnings) Text("• ${w.message}", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** Where the card with this key is in the run screen's list: the cards above it are only there when they have something to say. */
internal fun messageRow(key: String, state: RunUiState, shared: Boolean): Int =
    listOf(
        "live" to true, "info" to (state.info != null), "shared" to shared, "loading" to state.loading,
        "loadError" to (state.loadError != null), "problems" to state.problems.isNotEmpty(),
        "queueError" to (state.queueError != null), "uploading" to (state.uploading != null), "notice" to (state.notice != null),
    ).filter { it.second }.indexOfFirst { it.first == key }.coerceAtLeast(0)
