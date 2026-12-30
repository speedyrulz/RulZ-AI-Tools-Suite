package dev.rulz.comfyremote.ui

import android.text.format.DateUtils
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Clear
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.rulz.comfyremote.AppViewModel
import dev.rulz.comfyremote.LibraryState
import dev.rulz.comfyremote.Screen
import dev.rulz.comfyremote.SocketState

/** Whether an empty list may be explained. After a failed first load nothing is known about what the server has. */
internal fun listIsKnown(library: LibraryState): Boolean = !library.loading && (library.error == null || library.files.isNotEmpty())

/** The workflows saved on the server, newest first, with search. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LibraryScreen(vm: AppViewModel) {
    val library by vm.library.collectAsStateWithLifecycle()
    val server by vm.server.collectAsStateWithLifecycle()
    val shared by vm.shared.collectAsStateWithLifecycle()
    val query = library.query.trim()
    val files = if (query.isEmpty()) library.files else library.files.filter { it.path.contains(query, ignoreCase = true) }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Workflows") },
                actions = {
                    TextButton(onClick = { vm.open(Screen.Gallery()) }) { Text("Gallery") }
                    TextButton(onClick = { vm.open(Screen.Queue) }) {
                        Text(server.queueRemaining?.let { if (it == 0) "Queue: idle" else "Queue: $it" } ?: "Queue")
                    }
                    IconButton(onClick = { vm.open(Screen.Server) }) {
                        Box {
                            Icon(Icons.Filled.Settings, "Server")
                            SocketDot(server.socket, Modifier.align(Alignment.TopEnd))
                        }
                    }
                },
            )
        },
    ) { padding ->
        Column(Modifier.fillMaxSize().padding(padding)) {
            if (server.connectedTo == null) NotConnected(server.connecting, server.error, vm::connect) { vm.open(Screen.Server) }
            else if (server.socket != SocketState.Connected) {
                Text(
                    "Live connection lost; reconnecting…",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.tertiary,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
                )
            }
            if (shared.isNotEmpty()) {
                Card(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp)) {
                    Row(Modifier.padding(start = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            (if (shared.size == 1) "1 file was" else "${shared.size} files were") + " shared to this app. Open the workflow that should use " + (if (shared.size == 1) "it." else "them."),
                            style = MaterialTheme.typography.bodySmall,
                            modifier = Modifier.weight(1f).padding(vertical = 8.dp),
                        )
                        TextButton(onClick = vm::clearShared) { Text("Dismiss") }
                    }
                }
            }
            OutlinedTextField(
                value = library.query,
                onValueChange = vm::onQueryChange,
                placeholder = { Text("Search workflows") },
                leadingIcon = { Icon(Icons.Filled.Search, null) },
                trailingIcon = {
                    if (library.query.isNotEmpty()) IconButton(onClick = { vm.onQueryChange("") }) { Icon(Icons.Filled.Clear, "Clear search") }
                },
                singleLine = true,
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
            )
            library.error?.let {
                Row(Modifier.padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
                    TextButton(onClick = vm::refreshLibrary) { Text("Retry") }
                }
            }
            PullToRefreshBox(isRefreshing = library.loading, onRefresh = vm::refreshLibrary, modifier = Modifier.fillMaxSize()) {
                LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
                    if (files.isEmpty() && listIsKnown(library) && server.connectedTo != null) {
                        item {
                            Text(
                                if (query.isEmpty()) "No saved workflows on this server." else "Nothing matches \"$query\".",
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.padding(16.dp),
                            )
                        }
                    }
                    items(files, key = { it.path }) { file ->
                        val name = file.path.substringAfterLast('/').removeSuffix(".json")
                        val folder = file.path.substringBeforeLast('/', "")
                        Column(
                            Modifier.fillMaxWidth().clickable { vm.open(Screen.Run(file.path)) }.padding(horizontal = 16.dp, vertical = 12.dp),
                        ) {
                            Text(name, style = MaterialTheme.typography.titleMedium)
                            Row {
                                if (folder.isNotEmpty()) {
                                    Text(folder, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.primary)
                                    Spacer(Modifier.width(8.dp))
                                }
                                Text(
                                    "Saved " + DateUtils.getRelativeTimeSpanString(file.modified, System.currentTimeMillis(), DateUtils.MINUTE_IN_MILLIS),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                        }
                        HorizontalDivider()
                    }
                }
            }
        }
    }
}

@Composable
private fun NotConnected(connecting: Boolean, error: String?, onRetry: () -> Unit, onSettings: () -> Unit) {
    Card(Modifier.fillMaxWidth().padding(16.dp)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(if (connecting) "Connecting to the server…" else "Not connected", style = MaterialTheme.typography.titleMedium)
            error?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error) }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = onRetry, enabled = !connecting) { Text("Retry") }
                TextButton(onClick = onSettings) { Text("Server settings") }
            }
        }
    }
}
