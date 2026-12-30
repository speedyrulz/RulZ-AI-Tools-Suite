package dev.rulz.comfyremote.ui

import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable

/** Asked before something is thrown away. Back, Esc and a tap outside keep it. */
@Composable
internal fun ConfirmDialog(title: String, text: String, confirm: String, keep: String, onConfirm: () -> Unit, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title) },
        text = { Text(text) },
        confirmButton = {
            TextButton(onClick = {
                onConfirm()
                onDismiss()
            }) { Text(confirm) }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text(keep) } },
    )
}

/** Cancel on a running job: the server throws away what it has done so far. */
@Composable
internal fun StopRunQuestion(name: String, onStop: () -> Unit, onDismiss: () -> Unit) {
    ConfirmDialog("Stop this run?", "“$name” is running. What it has done so far is lost.", "Stop run", "Keep running", onStop, onDismiss)
}
