package dev.rulz.comfyremote.ui

import android.text.format.DateUtils
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.rulz.comfy.client.JobOutput
import dev.rulz.comfy.client.JobRow
import dev.rulz.comfy.client.ResultItem
import dev.rulz.comfyremote.AppViewModel
import dev.rulz.comfyremote.Screen

/**
 * One job: how it went, everything it produced, and what can be done with it (view, save, share,
 * run again with the same settings).
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun JobScreen(vm: AppViewModel, id: String) {
    val session by vm.session.collectAsStateWithLifecycle()
    val shown by vm.job.collectAsStateWithLifecycle()
    val names by vm.workflowIds.collectAsStateWithLifecycle()
    val exporting by vm.exporting.collectAsStateWithLifecycle()
    LaunchedEffect(id, session) { vm.loadJob(id) }
    val state = shown?.takeIf { it.id == id }
    val detail = state?.detail
    var viewing by rememberOverlay<Int>(id)
    var reuseProblem by rememberSaveable(id) { mutableStateOf<String?>(null) }
    var stopping by rememberSaveable(id) { mutableStateOf(false) }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(detail?.let { jobTitle(it.row, names[it.row.workflowId]) } ?: "Job ${id.take(8)}", maxLines = 1, overflow = TextOverflow.Ellipsis) },
                navigationIcon = { IconButton(onClick = { vm.back() }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
                actions = { IconButton(onClick = { vm.loadJob(id) }) { Icon(Icons.Filled.Refresh, "Reload") } },
            )
        },
    ) { padding ->
        LazyColumn(
            Modifier.fillMaxSize().padding(padding),
            contentPadding = PaddingValues(start = 16.dp, end = 16.dp, bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            // Without a connection nothing is being loaded, so no bar runs.
            if (session != null && (state == null || state.loading)) item(key = "loading") { LinearProgressIndicator(Modifier.fillMaxWidth()) }
            if (session == null) {
                item(key = "offline") {
                    Column {
                        Text("Not connected to a server.")
                        TextButton(onClick = { vm.open(Screen.Server) }) { Text("Server settings") }
                    }
                }
            }
            state?.error?.let { error -> item(key = "error") { Text(error, color = MaterialTheme.colorScheme.error) } }
            if (state?.gone == true) {
                item(key = "gone") { Text("The server no longer has this job. Its history was cleared or the server was restarted; files it saved are still in the output folder.") }
            }
            if (detail != null) {
                val results = detail.results
                val files = results.flatMap(::filesOf).distinct()
                item(key = "summary") { Summary(detail.row) }
                detail.error?.let { error ->
                    item(key = "failure") {
                        var expanded by rememberSaveable(id) { mutableStateOf(false) }
                        Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer), modifier = Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(12.dp)) {
                                Text(listOfNotNull(error.nodeType, error.nodeId?.let { "node $it" }).joinToString(", ").ifEmpty { "Error" }, style = MaterialTheme.typography.titleSmall)
                                Text(error.message, style = MaterialTheme.typography.bodyMedium)
                                if (error.traceback.isNotEmpty()) {
                                    TextButton(onClick = { expanded = !expanded }) { Text(if (expanded) "Hide details" else "Show details") }
                                    if (expanded) Text(error.traceback.joinToString(""), fontFamily = FontFamily.Monospace, fontSize = 12.sp, lineHeight = 16.sp)
                                }
                            }
                        }
                    }
                }
                item(key = "actions") {
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            if (detail.row.isActive) {
                                OutlinedButton(onClick = { if (asksBeforeCancel(detail.row.status)) stopping = true else vm.cancelJob(id) }) { Text("Cancel") }
                            } else {
                                Button(onClick = { reuseProblem = vm.reuse(detail) }) { Text("Reuse settings") }
                            }
                            if (files.isNotEmpty()) {
                                OutlinedButton(onClick = { vm.saveToPhone(files) }, enabled = exporting == null) { Text(if (files.size == 1) "Save" else "Save all") }
                                OutlinedButton(onClick = { vm.share(files) }, enabled = exporting == null) { Text(if (files.size == 1) "Share" else "Share all") }
                            }
                        }
                        exporting?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
                        reuseProblem?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error) }
                    }
                }
                if (results.isEmpty() && !detail.row.isActive && detail.error == null) {
                    item(key = "nothing") { Text("This job produced nothing to show.", color = MaterialTheme.colorScheme.onSurfaceVariant) }
                }
                itemsIndexed(results, key = { index, item -> "result:$index:${item.hashCode()}" }) { index, item -> Result(vm, item) { viewing = index } }
            }
        }
    }
    if (stopping && detail != null && asksBeforeCancel(detail.row.status)) {
        StopRunQuestion(jobTitle(detail.row, names[detail.row.workflowId]), onStop = { vm.cancelJob(id) }, onDismiss = { stopping = false })
    }
    val open = viewing
    if (open != null && detail != null) ResultViewer(vm, detail.results, open) { viewing = null }
}

@Composable
private fun Summary(row: JobRow) {
    val now = System.currentTimeMillis()
    val status =
        when (row.status) {
            "in_progress" -> "Running"
            "pending" -> "Waiting in the queue"
            "completed" -> "Finished"
            "failed" -> "Failed"
            "cancelled" -> "Cancelled"
            else -> row.status
        }
    val parts = ArrayList<String>()
    row.createTime?.let { parts += "queued " + DateUtils.getRelativeTimeSpanString(it, now, DateUtils.MINUTE_IN_MILLIS) }
    val start = row.executionStartTime
    val end = row.executionEndTime
    if (start != null && end != null) parts += "took " + seconds((end - start) / 1000.0)
    Column {
        Text(status, style = MaterialTheme.typography.titleMedium)
        if (parts.isNotEmpty()) Text(parts.joinToString(" · "), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

internal fun seconds(value: Double): String =
    if (value < 60) "%.1f s".format(value) else "%d min %d s".format((value / 60).toInt(), (value % 60).toInt())

@Composable
private fun Result(vm: AppViewModel, item: ResultItem, onOpen: () -> Unit) {
    val shape = RoundedCornerShape(10.dp)
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        when {
            item is ResultItem.Media && item.output.kind == JobOutput.File.Kind.IMAGE ->
                RemoteImage(
                    vm.images, vm.images?.thumbnailUrl(item.output.file), 1024, item.output.file.filename,
                    Modifier.fillMaxWidth().height(320.dp).clip(shape).background(MaterialTheme.colorScheme.surfaceVariant).clickable(onClick = onOpen),
                    contentScale = ContentScale.Fit,
                )
            item is ResultItem.Text ->
                Card(Modifier.fillMaxWidth().clickable(onClick = onOpen)) {
                    Text(item.text, style = MaterialTheme.typography.bodyMedium, maxLines = 10, overflow = TextOverflow.Ellipsis, modifier = Modifier.padding(12.dp))
                }
            else -> ResultTile(vm.images, item, 1024, Modifier.fillMaxWidth().height(if (item is ResultItem.Compare) 240.dp else 88.dp).clip(shape).clickable(onClick = onOpen))
        }
        val caption =
            when (item) {
                is ResultItem.Media -> item.output.file.filename + if (item.output.file.type != "output") " · preview, not saved on the server" else ""
                is ResultItem.Compare -> "Before / after"
                is ResultItem.Text -> null
            }
        caption?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
    }
}
