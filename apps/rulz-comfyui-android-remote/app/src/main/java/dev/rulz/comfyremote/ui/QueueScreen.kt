package dev.rulz.comfyremote.ui

import android.text.format.DateUtils
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.rulz.comfy.client.JobRow
import dev.rulz.comfyremote.AppViewModel
import dev.rulz.comfyremote.QueueState
import dev.rulz.comfyremote.Screen

/** Nothing has been listed yet, so the queue cannot be called empty. */
private val QueueState.firstLoad: Boolean get() = loading && active.isEmpty() && recent.isEmpty()

/** The heading over the jobs that are not finished; none while it is not known whether there are any. */
internal fun activeHeader(queue: QueueState): String? =
    when {
        queue.active.isNotEmpty() -> "Running and waiting (${queue.active.size})"
        queue.error == null && !queue.firstLoad -> "Nothing running or waiting"
        else -> null
    }

/** Running and pending jobs from every client, with cancel; the last few finished ones below. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun QueueScreen(vm: AppViewModel) {
    val queue by vm.queue.collectAsStateWithLifecycle()
    val mine = vm.queuedHere()
    val names by vm.workflowIds.collectAsStateWithLifecycle()
    val server by vm.server.collectAsStateWithLifecycle()
    var stopping by rememberSaveable { mutableStateOf<String?>(null) }
    LaunchedEffect(server.connectedTo) { vm.refreshQueue() }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Queue") },
                navigationIcon = { IconButton(onClick = { vm.back() }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
                actions = { TextButton(onClick = { vm.open(Screen.Gallery()) }) { Text("Gallery") } },
            )
        },
    ) { padding ->
        // The list also reloads by itself as jobs start and end; the spinner is only for a pull, and
        // for a load with nothing to show yet (which would otherwise read as an empty queue).
        PullToRefreshBox(isRefreshing = queue.pulled || queue.firstLoad, onRefresh = { vm.refreshQueue(byUser = true) }, modifier = Modifier.fillMaxSize().padding(padding)) {
            LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
                queue.error?.let { error ->
                    item { Text(error, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(16.dp)) }
                }
                if (server.connectedTo == null) {
                    item {
                        Column(Modifier.padding(horizontal = 16.dp, vertical = 8.dp)) {
                            Text(if (server.connecting) "Connecting to the server…" else "Not connected to a server.", style = MaterialTheme.typography.bodyLarge)
                            TextButton(onClick = { vm.open(Screen.Server) }) { Text("Server settings") }
                        }
                    }
                } else {
                    activeHeader(queue)?.let { header -> item { Header(header) } }
                }
                items(queue.active, key = { "a:" + it.id }) { job ->
                    JobItem(vm, job, names[job.workflowId], job.id in mine) {
                        if (asksBeforeCancel(job.status)) stopping = job.id else vm.cancelJob(job.id)
                    }
                }
                if (queue.recent.isNotEmpty()) {
                    item { Header("Recently finished") }
                    items(queue.recent, key = { "r:" + it.id }) { job -> JobItem(vm, job, names[job.workflowId], job.id in mine) {} }
                    item { TextButton(onClick = { vm.open(Screen.Gallery()) }, modifier = Modifier.padding(horizontal = 8.dp)) { Text("All finished jobs") } }
                }
                item {
                    Text(
                        "Jobs started on the desktop show here too, but their live preview only reaches the desktop.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(16.dp),
                    )
                }
            }
        }
    }
    // Gone by itself when the job ends while it is asked about.
    queue.active.firstOrNull { it.id == stopping && asksBeforeCancel(it.status) }?.let { job ->
        StopRunQuestion(jobTitle(job, names[job.workflowId]), onStop = { vm.cancelJob(job.id) }, onDismiss = { stopping = null })
    }
}

@Composable
private fun Header(text: String) {
    Text(text, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary, modifier = Modifier.padding(start = 16.dp, top = 16.dp, bottom = 4.dp))
}

@Composable
private fun JobItem(vm: AppViewModel, job: JobRow, path: String?, fromThisPhone: Boolean, onCancel: () -> Unit) {
    val name = jobTitle(job, path)
    Row(
        Modifier.fillMaxWidth().clickable { vm.open(Screen.Job(job.id)) }.padding(horizontal = 16.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (!job.isActive) {
            JobThumb(vm.images, job, 192, Modifier.size(48.dp).clip(RoundedCornerShape(6.dp)))
            Spacer(Modifier.width(12.dp))
        }
        Column(Modifier.weight(1f)) {
            Text(name, style = MaterialTheme.typography.bodyLarge)
            val status = when (job.status) {
                "in_progress" -> "running"
                "pending" -> "waiting"
                else -> job.status
            }
            val time = job.createTime?.let { " · queued " + DateUtils.getRelativeTimeSpanString(it, System.currentTimeMillis(), DateUtils.SECOND_IN_MILLIS) }.orEmpty()
            val took = if (job.executionStartTime != null && job.executionEndTime != null) " · took %.0f s".format((job.executionEndTime!! - job.executionStartTime!!) / 1000.0) else ""
            Text(
                status + (if (fromThisPhone) " · from this phone" else "") + time + took,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        if (job.isActive) TextButton(onClick = onCancel, modifier = Modifier.semantics { contentDescription = "Cancel, $name" }) { Text("Cancel") }
    }
    HorizontalDivider()
}
