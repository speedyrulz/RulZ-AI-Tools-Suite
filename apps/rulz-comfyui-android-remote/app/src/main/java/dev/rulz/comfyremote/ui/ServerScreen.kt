package dev.rulz.comfyremote.ui

import android.content.Intent
import android.provider.Settings
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.material3.Switch
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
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
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.Button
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
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.app.NotificationManagerCompat
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.rulz.comfy.core.ServerAddress
import dev.rulz.comfyremote.AppViewModel
import dev.rulz.comfyremote.ServerState
import dev.rulz.comfyremote.SocketState
import java.util.Locale

/** Server address, connection state, server load, a model-free test job, and the raw event log. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ServerScreen(vm: AppViewModel, canGoBack: Boolean) {
    val state by vm.server.collectAsStateWithLifecycle()
    val log by vm.eventLog.collectAsStateWithLifecycle()
    val activity by vm.activity.collectAsStateWithLifecycle()
    LaunchedEffect(Unit) { vm.refreshStats() }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Server") },
                navigationIcon = {
                    if (canGoBack) IconButton(onClick = { vm.back() }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") }
                },
            )
        },
    ) { padding ->
        LazyColumn(
            modifier = Modifier.fillMaxSize().padding(padding),
            contentPadding = PaddingValues(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item { AddressCard(state, vm::onAddressChange, vm::connect) }
            if (state.saved.isNotEmpty()) item { SavedServersCard(state, activity.open, vm::connectTo, vm::forgetServer) }
            if (state.stats != null) item { ServerCard(state, vm::freeMemory) }
            item { BackgroundCard(state.background, vm::setBackground) }
            if (state.connectedTo != null) item { TestJobCard(state, vm::queueTestJob) }
            item {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Event log", style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                    TextButton(onClick = vm::clearLog) { Text("Clear") }
                }
            }
            items(log) { line ->
                Text(
                    "${line.time}  ${line.text}",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 11.sp,
                    lineHeight = 14.sp,
                    fontWeight = if (line.important) FontWeight.Medium else FontWeight.Normal,
                    color = if (line.important) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun AddressCard(state: ServerState, onChange: (String) -> Unit, onConnect: () -> Unit) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(
                value = state.addressInput,
                onValueChange = onChange,
                label = { Text("Server address") },
                placeholder = { Text("your-pc.your-tailnet.ts.net") },
                singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri, imeAction = ImeAction.Go),
                keyboardActions = KeyboardActions(onGo = { onConnect() }),
                modifier = Modifier.fillMaxWidth(),
            )
            if (!state.vpnActive) {
                Text(
                    "No VPN is active. If you connect through Tailscale, turn it on in the Tailscale app.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.tertiary,
                )
            }
            state.error?.let {
                Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
            }
            Button(onClick = onConnect, enabled = !state.connecting, modifier = Modifier.fillMaxWidth()) {
                Text(if (state.connecting) "Connecting…" else if (state.connectedTo != null) "Reconnect" else "Connect")
            }
        }
    }
}

/** Whether [saved], as it was typed, is the server at [connectedTo], whatever stands in the address box now. */
internal fun isConnectedTo(saved: String, connectedTo: String?): Boolean =
    connectedTo != null && ServerAddress.parse(saved).getOrNull()?.toString() == connectedTo

/** The addresses used before: tap one to switch to it. */
@Composable
private fun SavedServersCard(state: ServerState, openRuns: Int, onConnect: (String) -> Unit, onForget: (String) -> Unit) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(start = 16.dp, end = 8.dp, top = 12.dp, bottom = 8.dp)) {
            Text("Saved servers", style = MaterialTheme.typography.titleMedium)
            if (openRuns > 0) {
                Text(
                    "Switching stops following the $openRuns run${if (openRuns == 1) "" else "s"} in progress. They keep running on their server.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.tertiary,
                )
            }
            for (address in state.saved) {
                val current = isConnectedTo(address, state.connectedTo)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f).clickable(enabled = !state.connecting) { onConnect(address) }.padding(vertical = 10.dp)) {
                        Text(address, style = MaterialTheme.typography.bodyMedium, fontWeight = if (current) FontWeight.SemiBold else FontWeight.Normal, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        if (current) Text("Connected", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
                    }
                    TextButton(onClick = { onForget(address) }, modifier = Modifier.semantics { contentDescription = "Remove $address" }) { Text("Remove") }
                }
            }
        }
    }
}

@Composable
private fun BackgroundCard(enabled: Boolean, onChange: (Boolean) -> Unit) {
    val context = LocalContext.current
    var allowed by remember { mutableStateOf(NotificationManagerCompat.from(context).areNotificationsEnabled()) }
    // Looked up again on every return to the app, which may be from Android's settings.
    LifecycleResumeEffect(Unit) {
        allowed = NotificationManagerCompat.from(context).areNotificationsEnabled()
        onPauseOrDispose { }
    }
    Card(Modifier.fillMaxWidth()) {
        Row(
            Modifier.toggleable(value = enabled, role = Role.Switch, onValueChange = onChange).padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
                Text("Follow runs in the background", style = MaterialTheme.typography.titleMedium)
                Text(
                    "While a run started on this phone is in progress, a notification shows its progress and live preview with the screen off, " +
                        "and another one tells you when it is done. Off: the app catches up when you open it.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Spacer(Modifier.width(12.dp))
            Switch(checked = enabled, onCheckedChange = null)
        }
        if (enabled && !allowed) {
            Column(Modifier.padding(start = 16.dp, end = 16.dp, bottom = 8.dp)) {
                Text(
                    "Notifications are not allowed for this app yet, or are turned off, so none are shown.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.tertiary,
                )
                TextButton(onClick = {
                    context.startActivity(Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, context.packageName))
                }) { Text("Notification settings") }
            }
        }
    }
}

@Composable
private fun ServerCard(state: ServerState, onFree: (alsoCache: Boolean) -> Unit) {
    val stats = state.stats ?: return
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                SocketDot(state.socket)
                Spacer(Modifier.width(8.dp))
                Text("ComfyUI ${stats.system.comfyuiVersion ?: "?"}", style = MaterialTheme.typography.titleMedium)
                Spacer(Modifier.weight(1f))
                Text(state.socket.name.lowercase(Locale.US), style = MaterialTheme.typography.labelMedium)
            }
            Text(state.connectedTo.orEmpty(), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (state.connectedTo?.startsWith("http://") == true) {
                Text(
                    "Plain http: this app does not encrypt the connection. Over Tailscale it is still encrypted between the devices.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }
            HorizontalDivider(Modifier.padding(vertical = 6.dp))
            stats.devices.forEach { d ->
                Stat(shortGpuName(d.name), "${gb(d.vramFree)} free of ${gb(d.vramTotal)}")
            }
            Stat("RAM", "${gb(stats.system.ramFree)} free of ${gb(stats.system.ramTotal)}")
            state.monitor?.let { m ->
                Stat("CPU · RAM load", "${pct(m.cpuPercent)} · ${pct(m.ramPercent)}")
                m.gpus.forEach { g ->
                    val temp = g.temperatureC?.let { " · ${it.toInt()}°C" } ?: ""
                    Stat("GPU ${g.index} load", "${pct(g.utilizationPercent)}$temp · VRAM ${pct(g.vramPercent)}")
                }
            }
            Stat("Queue", state.queueRemaining?.let { if (it == 0) "Idle" else "$it remaining" } ?: "—")
            Stat("Live preview method", state.previewMethod ?: "—")
            HorizontalDivider(Modifier.padding(vertical = 6.dp))
            Text("Free the server's memory", style = MaterialTheme.typography.labelLarge)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { onFree(false) }, modifier = Modifier.weight(1f)) { Text("Unload models") }
                OutlinedButton(onClick = { onFree(true) }, modifier = Modifier.weight(1f)) { Text("Models and cache") }
            }
            Text(
                "The same as the two buttons on the desktop. The next run loads its models again.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun TestJobCard(state: ServerState, onQueue: () -> Unit) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Connection test job", style = MaterialTheme.typography.titleMedium)
            Text(
                "Queues Empty Image → Preview Image: no models, finishes instantly once it reaches the " +
                    "front of the queue. Checks queueing, events and thumbnails.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            OutlinedButton(onClick = onQueue, modifier = Modifier.fillMaxWidth()) { Text("Queue test job") }
            state.testJobState?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
            state.testOutput?.let {
                Image(it, contentDescription = "Test job output", modifier = Modifier.size(96.dp).clip(RoundedCornerShape(8.dp)))
            }
        }
    }
}

/** Green when the socket is open, amber while (re)connecting, red when there is none. */
@Composable
fun SocketDot(socket: SocketState, modifier: Modifier = Modifier) {
    val color = when (socket) {
        SocketState.Connected -> Color(0xFF3B9E4A)
        SocketState.Connecting, SocketState.Reconnecting -> Color(0xFFD69A1A)
        SocketState.Disconnected -> Color(0xFFB3261E)
    }
    Box(modifier.size(10.dp).clip(CircleShape).background(color))
}

@Composable
private fun Stat(label: String, value: String) {
    Row(Modifier.fillMaxWidth()) {
        Text(label, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f))
        Text(value, style = MaterialTheme.typography.bodyMedium)
    }
}

private fun gb(bytes: Long): String = String.format(Locale.US, "%.1f GB", bytes / 1_073_741_824.0)

private fun pct(value: Double?): String = value?.let { "${Math.round(it)}%" } ?: "—"

/** `cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync` -> `RTX 5060 Ti`. */
private fun shortGpuName(raw: String): String = raw.substringBefore(" : ")
    .replace(Regex("^\\w+:\\d+\\s+"), "")
    .removePrefix("NVIDIA ")
    .removePrefix("GeForce ")
    .removePrefix("AMD ")
    .removePrefix("Radeon ")
    .trim()
    .ifEmpty { raw }
