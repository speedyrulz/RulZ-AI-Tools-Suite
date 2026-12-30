package dev.rulz.comfyremote.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.selectable
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.rulz.comfy.core.workflow.Control
import dev.rulz.comfy.core.workflow.FieldItem
import dev.rulz.comfy.core.workflow.LayoutItem
import dev.rulz.comfy.core.workflow.RunLayout
import dev.rulz.comfy.core.workflow.SectionKind
import dev.rulz.comfy.core.workflow.SizeItem
import dev.rulz.comfy.core.workflow.ToggleItem
import dev.rulz.comfy.core.workflow.ValueKey
import dev.rulz.comfyremote.ImageLoader
import dev.rulz.comfyremote.RunController
import dev.rulz.comfyremote.RunUiState
import dev.rulz.comfy.core.workflow.ImageBatch
import dev.rulz.comfy.core.workflow.WorkflowEditor
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive

/** Sections folded away until opened: the long tail that the primary screen leaves out. */
private val FOLDED = setOf(SectionKind.MODELS, SectionKind.ADVANCED, SectionKind.HIDDEN)

/**
 * The generated run screen: inputs, prompts, settings and switches open; models, advanced values
 * and hidden items folded. [open] holds the ids of opened sections and advanced groups.
 */
internal fun LazyListScope.runLayout(
    layout: RunLayout,
    state: RunUiState,
    controller: RunController,
    images: ImageLoader?,
    open: SnapshotStateList<String>,
) {
    // A value the server complained about is never left inside a folded section.
    val flagged = state.fieldProblems.keys
    fun hasProblem(items: List<LayoutItem>) = flagged.isNotEmpty() && items.any { item -> item.valueKeys().any { it in flagged } }
    for (section in layout.sections) {
        val kind = section.kind
        val folded = kind in FOLDED
        val sectionOpen = !folded || "s:${kind.name}" in open || hasProblem(section.items)
        item(key = "section:${kind.name}") {
            SectionHeader(
                title = kind.title,
                detail = when (kind) {
                    SectionKind.MODELS -> if (sectionOpen) null else modelSummary(section.items, state)
                    SectionKind.ADVANCED, SectionKind.HIDDEN -> "${section.items.size}"
                    else -> null
                },
                folded = if (folded) !sectionOpen else null,
                onToggle = { toggle(open, "s:${kind.name}") },
            )
        }
        if (!sectionOpen) continue
        for (group in section.groups) {
            val title = group.title
            if (kind == SectionKind.ADVANCED && title != null) {
                val id = "g:$title"
                val groupOpen = id in open || hasProblem(group.items)
                item(key = "group:${kind.name}:$title") {
                    GroupHeader(title, "${group.items.size}", folded = !groupOpen) { toggle(open, id) }
                }
                if (!groupOpen) continue
            } else if (title != null) {
                item(key = "group:${kind.name}:$title") { GroupHeader(title, null, folded = null) {} }
            }
            items(group.items, key = { "item:${kind.name}:${it.id}" }) { item -> ItemView(item, kind, state, controller, images) }
        }
    }
}

private fun LayoutItem.valueKeys(): List<ValueKey> =
    when (this) {
        is FieldItem -> listOf(field.key)
        is SizeItem -> listOf(width.key, height.key)
        is ToggleItem -> children.map { it.field.key }
    }

/** The workflow's file inputs, which can take files shared from another app. */
internal fun RunLayout.fileInputs(): List<FieldItem> =
    items.flatMap { item ->
        when (item) {
            is FieldItem -> listOf(item)
            is ToggleItem -> item.children
            is SizeItem -> emptyList()
        }
    }.filter { it.control == Control.MEDIA || it.control == Control.IMAGE_BATCH }.distinctBy { it.id }

private fun toggle(list: SnapshotStateList<String>, id: String) {
    if (!list.remove(id)) list.add(id)
}

private fun modelSummary(items: List<LayoutItem>, state: RunUiState): String =
    items.filterIsInstance<FieldItem>().filter { it.control == Control.MODEL }
        .joinToString(" · ") { display(state.valueOf(it.field)).substringAfterLast('/').substringBeforeLast('.') }

@Composable
private fun SectionHeader(title: String, detail: String?, folded: Boolean?, onToggle: () -> Unit) {
    Column(
        Modifier.fillMaxWidth().let { if (folded != null) it.clickable(onClick = onToggle) else it }
            .padding(start = 16.dp, end = 8.dp, top = 20.dp, bottom = 4.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(title, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary, modifier = Modifier.weight(1f))
            if (folded != null) Icon(if (folded) Icons.Filled.KeyboardArrowDown else Icons.Filled.KeyboardArrowUp, if (folded) "Show" else "Hide")
        }
        if (detail != null && folded != false) {
            Text(detail, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 2, overflow = TextOverflow.Ellipsis)
        }
    }
}

@Composable
private fun GroupHeader(title: String, detail: String?, folded: Boolean?, onToggle: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().let { if (folded != null) it.clickable(onClick = onToggle) else it }.padding(start = 16.dp, end = 8.dp, top = 10.dp, bottom = 2.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(title, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.secondary, modifier = Modifier.weight(1f), maxLines = 2, overflow = TextOverflow.Ellipsis)
        detail?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        if (folded != null) Icon(if (folded) Icons.Filled.KeyboardArrowDown else Icons.Filled.KeyboardArrowUp, if (folded) "Show" else "Hide")
    }
}

@Composable
private fun ItemView(item: LayoutItem, section: SectionKind, state: RunUiState, controller: RunController, images: ImageLoader?) {
    when (item) {
        is FieldItem -> FieldView(item, section, state, controller, images)
        is SizeItem -> {
            val changed = item.width.key in state.values || item.height.key in state.values
            val problem = listOfNotNull(state.fieldProblems[item.width.key], state.fieldProblems[item.height.key]).joinToString("\n").ifEmpty { null }
            ItemFrame(item, section, controller, changed, problem = problem, onReset = {
                controller.resetValue(item.width.key)
                controller.resetValue(item.height.key)
            }) {
                SizeControl(
                    item.width, item.height, state.valueOf(item.width), state.valueOf(item.height),
                    onWidth = { controller.setValue(item.width.key, it) },
                    onHeight = { controller.setValue(item.height.key, it) },
                )
            }
        }
        is ToggleItem -> {
            var menu by remember { mutableStateOf(false) }
            Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp)) {
                Box {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        ToggleRow(
                            item.label, item.summary, item.enabled,
                            onToggle = { controller.setEnabled(item.node, it, item.offMode) },
                            modifier = Modifier.weight(1f).opensOptions { menu = true },
                        )
                        OptionsButton(item) { menu = true }
                    }
                    ItemMenu(item, section, controller, menu) { menu = false }
                }
                if (item.node.key in state.values) {
                    TextButton(onClick = { controller.resetValue(item.node.key) }) { Text("Back to the desktop's setting") }
                }
                if (item.children.isNotEmpty()) {
                    Column(Modifier.padding(start = 12.dp)) {
                        for (child in item.children) FieldView(child, section, state, controller, images, inset = true)
                    }
                }
            }
        }
    }
}

@Composable
private fun FieldView(item: FieldItem, section: SectionKind, state: RunUiState, controller: RunController, images: ImageLoader?, inset: Boolean = false) {
    val field = item.field
    val value = state.valueOf(field)
    val set: (kotlinx.serialization.json.JsonElement) -> Unit = { controller.setValue(field.key, it) }
    val changed = field.key in state.values ||
        (item.control == Control.IMAGE_BATCH && state.values.keys.any { it.graph == field.key.graph && it.nodeId == field.key.nodeId })
    ItemFrame(
        item, section, controller, changed,
        problem = state.fieldProblems[field.key],
        onReset = {
            if (item.control == Control.IMAGE_BATCH) {
                state.values.keys.filter { it.graph == field.key.graph && it.nodeId == field.key.nodeId }.forEach(controller::resetValue)
            } else {
                controller.resetValue(field.key)
            }
        },
        inset = inset,
        trailing = {
            if (item.control == Control.BOOLEAN) {
                Switch(
                    checked = (value as? JsonPrimitive)?.content == "true",
                    onCheckedChange = { set(JsonPrimitive(it)) },
                    modifier = Modifier.semantics { contentDescription = item.label },
                )
            }
        },
    ) {
        when (item.control) {
            Control.TEXT -> TextValue(field, item.label, value, set)
            Control.PROMPT -> PromptField(field, item.label, value, set)
            Control.NUMBER -> NumberFrame(item) { NumberControl(field, value, set) }
            Control.SEED ->
                NumberFrame(item) {
                    SeedControl(
                        field, value, state.controlOf(field), state.lastUsed[field.key], set,
                        onControl = { mode -> field.control?.let { controller.setValue(it, JsonPrimitive(mode)) } },
                    )
                }
            Control.BOOLEAN -> {}
            Control.COMBO -> ComboField(field, item.label, value, set)
            Control.MODEL -> ModelField(field, item.label, value, set)
            Control.MEDIA -> MediaField(controller, field, item.label, value, images, state.uploading != null, set)
            Control.IMAGE_BATCH -> {
                // Read straight from the stored list: parsing the whole workflow on every keystroke is slow.
                val queueKey = ImageBatch.queueKey(field.key.graph, field.key.nodeId)
                val stored = state.values[queueKey] ?: state.baseWorkflow?.let { WorkflowEditor.valueOf(it, queueKey) }
                val queue = (stored as? JsonArray).orEmpty().mapNotNull { (it as? JsonPrimitive)?.takeIf { p -> p.isString }?.content }
                ImageBatchField(controller, field, item.label, value, queue, images, state.uploading != null)
            }
            Control.READ_ONLY ->
                Text(
                    display(value) + "  (change this on the desktop)",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 3,
                    overflow = TextOverflow.Ellipsis,
                )
        }
    }
}

/** What a [NumberField] and the row around it tell each other: the item's name, and why the text in a narrow box cannot be used. */
internal class NumberBox(val label: String) {
    var problem by mutableStateOf<String?>(null)
}

internal val LocalNumberBox = staticCompositionLocalOf<NumberBox?> { null }

/** A number's control, with the box's message under the whole row when the box is too narrow for it (beside a slider). */
@Composable
private fun NumberFrame(item: FieldItem, content: @Composable () -> Unit) {
    val box = remember(item.field.key, item.label) { NumberBox(item.label) }
    CompositionLocalProvider(LocalNumberBox provides box, content = content)
    box.problem?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error) }
}

/** A tap or a long press on a label row opens the same menu as its ⋮ button. */
private fun Modifier.opensOptions(onOpen: () -> Unit): Modifier =
    combinedClickable(onClickLabel = "Show options", onLongClickLabel = "Show options", onLongClick = onOpen, onClick = onOpen)

@Composable
private fun OptionsButton(item: LayoutItem, onOpen: () -> Unit) {
    IconButton(onClick = onOpen) { Icon(Icons.Filled.MoreVert, "Options for ${item.label}", tint = MaterialTheme.colorScheme.outline) }
}

/** Label row (tap, long-press or ⋮ for pin, hide, rename, move), a reset once changed, then the control. */
@Composable
private fun ItemFrame(
    item: LayoutItem,
    section: SectionKind,
    controller: RunController,
    changed: Boolean,
    onReset: () -> Unit,
    inset: Boolean = false,
    /** What the server said about this value when it refused the last run. */
    problem: String? = null,
    trailing: @Composable () -> Unit = {},
    content: @Composable () -> Unit,
) {
    var menu by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxWidth().padding(horizontal = if (inset) 0.dp else 16.dp, vertical = 4.dp)) {
        Box {
            Row(
                Modifier.fillMaxWidth().opensOptions { menu = true },
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    item.label,
                    style = MaterialTheme.typography.labelLarge,
                    color = if (problem != null) MaterialTheme.colorScheme.error else if (changed) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                    fontWeight = if (changed || problem != null) FontWeight.SemiBold else FontWeight.Normal,
                    modifier = Modifier.weight(1f).padding(vertical = 6.dp),
                )
                trailing()
                if (changed) TextButton(onClick = onReset) { Text("Reset") }
                OptionsButton(item) { menu = true }
            }
            ItemMenu(item, section, controller, menu) { menu = false }
        }
        content()
        if (problem != null) Text(problem, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(top = 2.dp))
    }
}

@Composable
private fun ItemMenu(item: LayoutItem, section: SectionKind, controller: RunController, expanded: Boolean, onDismiss: () -> Unit) {
    var renaming by remember { mutableStateOf(false) }
    var moving by remember { mutableStateOf(false) }
    DropdownMenu(expanded = expanded, onDismissRequest = onDismiss) {
        Text(
            "From ${item.origin}",
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp),
        )
        HorizontalDivider()
        val entries = buildList<Pair<String, () -> Unit>> {
            when (section) {
                SectionKind.PINNED -> add("Unpin" to { controller.unpin(item.id) })
                SectionKind.HIDDEN -> add("Show again" to { controller.unhide(item.id) })
                else -> add("Pin to the top" to { controller.pin(item.id) })
            }
            if (section != SectionKind.HIDDEN) add("Hide" to { controller.hide(item.id) })
            add("Rename…" to { renaming = true })
            add("Move to section…" to { moving = true })
        }
        for ((text, action) in entries) {
            DropdownMenuItem(text = { Text(text) }, onClick = {
                action()
                onDismiss()
            })
        }
    }
    if (renaming) RenameDialog(item, onDone = { label ->
        controller.rename(item.id, label)
        renaming = false
    }, onDismiss = { renaming = false })
    if (moving) MoveDialog(item, section, onPick = { target ->
        controller.move(item.id, target)
        moving = false
    }, onDismiss = { moving = false })
}

@Composable
private fun RenameDialog(item: LayoutItem, onDone: (String?) -> Unit, onDismiss: () -> Unit) {
    var text by remember { mutableStateOf(item.label) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Rename") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(value = text, onValueChange = { text = it }, singleLine = true, modifier = Modifier.fillMaxWidth())
                Text("Only on this phone. The original name is “${item.defaultLabel}”.", style = MaterialTheme.typography.bodySmall)
            }
        },
        confirmButton = { TextButton(onClick = { onDone(text.takeIf { it.isNotBlank() && it != item.defaultLabel }) }) { Text("Save") } },
        dismissButton = {
            Row {
                if (item.label != item.defaultLabel) TextButton(onClick = { onDone(null) }) { Text("Use original") }
                TextButton(onClick = onDismiss) { Text("Cancel") }
            }
        },
    )
}

@Composable
private fun MoveDialog(item: LayoutItem, section: SectionKind, onPick: (SectionKind?) -> Unit, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Move “${item.label}”") },
        text = {
            Column {
                val options = listOf<SectionKind?>(null) + SectionKind.MOVABLE
                for (option in options) {
                    val selected = if (option == null) section == item.home else section == option
                    Row(
                        Modifier.fillMaxWidth().selectable(selected = selected, onClick = { onPick(option) }).padding(vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        RadioButton(selected = selected, onClick = null)
                        Text(if (option == null) "Automatic (${item.home.title})" else option.title, modifier = Modifier.padding(start = 8.dp))
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Close") } },
    )
}
