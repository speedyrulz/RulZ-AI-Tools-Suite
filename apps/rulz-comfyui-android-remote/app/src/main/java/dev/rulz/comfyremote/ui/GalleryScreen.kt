package dev.rulz.comfyremote.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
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
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.rulz.comfy.client.JobOutput
import dev.rulz.comfy.client.JobRow
import dev.rulz.comfyremote.AppViewModel
import dev.rulz.comfyremote.GalleryState
import dev.rulz.comfyremote.ImageLoader
import dev.rulz.comfyremote.Screen

/**
 * Finished jobs from every client, newest first, as a grid of their main result. More rows load as
 * the grid is scrolled. With [workflowId] only the jobs of that workflow are listed.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GalleryScreen(vm: AppViewModel, workflowId: String?) {
    val session by vm.session.collectAsStateWithLifecycle()
    val state by vm.gallery.collectAsStateWithLifecycle()
    val names by vm.workflowIds.collectAsStateWithLifecycle()
    LaunchedEffect(workflowId, session) { vm.loadGallery(workflowId) }
    // Until the load for this filter starts, the state still holds the previous filter's rows.
    val gallery = if (state.workflowId == workflowId) state else GalleryState(workflowId, loading = session != null)
    val workflowName = names[workflowId]?.substringAfterLast('/')?.removeSuffix(".json")

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(if (workflowId == null) "Gallery" else workflowName ?: "Results", maxLines = 1, overflow = TextOverflow.Ellipsis) },
                navigationIcon = { IconButton(onClick = { vm.back() }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
                actions = { if (workflowId != null) TextButton(onClick = { vm.open(Screen.Gallery()) }) { Text("All workflows") } },
            )
        },
    ) { padding ->
        PullToRefreshBox(
            isRefreshing = gallery.loading && gallery.jobs.isEmpty(),
            onRefresh = { vm.loadGallery(workflowId, force = true) },
            modifier = Modifier.fillMaxSize().padding(padding),
        ) {
            LazyVerticalGrid(
                columns = GridCells.Adaptive(108.dp),
                modifier = Modifier.fillMaxSize(),
                contentPadding = PaddingValues(start = 8.dp, end = 8.dp, top = 4.dp, bottom = 24.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                val wide: (androidx.compose.foundation.lazy.grid.LazyGridItemSpanScope.() -> GridItemSpan) = { GridItemSpan(maxLineSpan) }
                if (session == null) item(span = wide) { Text("Not connected to a server.", modifier = Modifier.padding(8.dp)) }
                gallery.error?.let { error ->
                    item(span = wide) {
                        androidx.compose.foundation.layout.Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(error, color = MaterialTheme.colorScheme.error, modifier = Modifier.weight(1f).padding(8.dp))
                            TextButton(onClick = vm::retryGallery) { Text("Retry") }
                        }
                    }
                }
                if (gallery.loaded && gallery.jobs.isEmpty()) {
                    item(span = wide) {
                        Text(
                            if (workflowId == null) "No finished jobs in the server's history." else "No finished jobs of this workflow in the server's history.",
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(8.dp),
                        )
                    }
                }
                items(gallery.jobs, key = { it.id }) { job ->
                    Box(Modifier.aspectRatio(1f).clip(RoundedCornerShape(6.dp)).clickable { vm.open(Screen.Job(job.id)) }) {
                        JobThumb(vm.images, job, 256, Modifier.fillMaxSize())
                        if (job.status != "completed") Badge(if (job.status == "failed") "failed" else job.status, Modifier.align(Alignment.BottomStart))
                        if (job.outputsCount > 1) Badge("${job.outputsCount}", Modifier.align(Alignment.TopEnd))
                    }
                }
                if (gallery.hasMore && gallery.error == null) {
                    item(span = wide) {
                        // Reaching the end of what is loaded asks for the next page.
                        LaunchedEffect(gallery.nextOffset) { vm.loadMoreGallery() }
                        Box(Modifier.fillMaxWidth().padding(16.dp), contentAlignment = Alignment.Center) {
                            CircularProgressIndicator(Modifier.size(24.dp), strokeWidth = 2.dp)
                        }
                    }
                } else if (gallery.jobs.isNotEmpty()) {
                    item(span = wide) {
                        Text(
                            "${gallery.jobs.size} jobs. The server keeps a limited history; older jobs are gone from this list, their saved files are not.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(8.dp),
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun Badge(text: String, modifier: Modifier) {
    Text(
        text,
        color = Color.White,
        style = MaterialTheme.typography.labelSmall,
        modifier = modifier.padding(4.dp).clip(RoundedCornerShape(4.dp)).background(Color.Black.copy(alpha = 0.6f)).padding(horizontal = 5.dp, vertical = 1.dp),
    )
}

/** What the queue and the gallery call a job: its workflow's name when the workflow is saved on the server. */
fun jobTitle(job: JobRow, path: String?): String =
    path?.substringAfterLast('/')?.removeSuffix(".json") ?: job.workflowId?.let { "Workflow ${it.take(8)}" } ?: "Job ${job.id.take(8)}"

/** The picture that stands for a job: its main image, or a label for a video, text or a job without output. */
@Composable
fun JobThumb(loader: ImageLoader?, job: JobRow, maxPx: Int, modifier: Modifier = Modifier) {
    val preview = job.previewOutput
    val file = preview?.file
    if (file != null && preview.kind == JobOutput.File.Kind.IMAGE) {
        RemoteImage(loader, loader?.thumbnailUrl(file), maxPx, file.filename, modifier)
        return
    }
    val label =
        when {
            file != null && preview.kind == JobOutput.File.Kind.VIDEO -> "▶ " + file.filename
            file != null && preview.kind == JobOutput.File.Kind.AUDIO -> "♪ " + file.filename
            file != null -> file.filename
            preview?.content != null -> preview.content.orEmpty()
            job.status == "failed" -> "✕"
            else -> "—"
        }
    Box(modifier.background(MaterialTheme.colorScheme.surfaceVariant), contentAlignment = Alignment.Center) {
        Text(
            label,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 4,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(4.dp),
        )
    }
}
