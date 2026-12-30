package dev.rulz.comfyremote.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.selection.selectable
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Search
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconToggleButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import dev.rulz.comfy.client.OutputFile
import dev.rulz.comfy.core.workflow.FieldKind
import dev.rulz.comfy.core.workflow.FormField
import dev.rulz.comfy.core.workflow.LayoutEngine
import dev.rulz.comfy.core.workflow.ValueControl
import dev.rulz.comfyremote.ImageLoader
import dev.rulz.comfyremote.RunController
import java.math.BigDecimal
import java.math.RoundingMode
import kotlin.random.Random
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonPrimitive

// region Numbers

private fun option(field: FormField, name: String): BigDecimal? = (field.spec?.options?.get(name) as? JsonPrimitive)?.content?.toBigDecimalOrNull()

private fun numberOf(value: JsonElement): BigDecimal? = (value as? JsonPrimitive)?.takeUnless { it.isString || it is JsonNull }?.content?.toBigDecimalOrNull()

/** A number as JSON: whole numbers for INT inputs, otherwise rounded to the input's step. */
private fun numberJson(field: FormField, number: BigDecimal): JsonPrimitive =
    if (field.kind == FieldKind.INT) JsonPrimitive(number.setScale(0, RoundingMode.HALF_UP).toBigInteger())
    else JsonPrimitive(number.stripTrailingZeros().toDouble())

private fun stepOf(field: FormField): BigDecimal =
    option(field, "step")?.takeIf { it.signum() > 0 } ?: if (field.kind == FieldKind.INT) BigDecimal.ONE else BigDecimal("0.01")

/**
 * Snaps [raw] to `min + k * step` and to the step's decimals, so a slider gives 0.35, not 0.3500001.
 * The step nearest to [max] can lie above it, when the range is not a whole number of steps.
 */
internal fun snap(field: FormField, raw: BigDecimal, min: BigDecimal, max: BigDecimal? = null): BigDecimal {
    val step = stepOf(field)
    val k = raw.subtract(min).divide(step, 0, RoundingMode.HALF_UP)
    return min.add(step.multiply(k)).setScale(maxOf(step.stripTrailingZeros().scale(), 0), RoundingMode.HALF_UP).let { if (max != null && it > max) max else it }
}

/** A slider with exact entry when the range is short (denoise, CFG, strength); steppers otherwise. */
@Composable
internal fun NumberControl(field: FormField, value: JsonElement, onValue: (JsonElement) -> Unit) {
    val min = option(field, "min")
    val max = option(field, "max")
    val current = numberOf(value)
    val name = LocalNumberBox.current?.label ?: field.name
    val span = if (min != null && max != null) max.subtract(min) else null
    val sliding = span != null && span.signum() > 0 && span <= BigDecimal(if (field.kind == FieldKind.INT) 200 else 100)
    if (sliding && min != null && max != null) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            val position = (current ?: min).coerceIn(min, max).toFloat()
            val steps = span!!.divide(stepOf(field), 0, RoundingMode.DOWN).toInt().let { if (it in 2..200) it - 1 else 0 }
            Slider(
                value = position,
                onValueChange = { onValue(numberJson(field, snap(field, BigDecimal(it.toDouble()), min, max))) },
                valueRange = min.toFloat()..max.toFloat(),
                steps = steps,
                modifier = Modifier.weight(1f).semantics {
                    contentDescription = name
                    stateDescription = display(value)
                },
            )
            Spacer(Modifier.width(8.dp))
            NumberField(field, value, onValue, Modifier.width(110.dp), showRange = false)
        }
    } else {
        Row(verticalAlignment = Alignment.Top) {
            NumberField(field, value, onValue, Modifier.weight(1f))
            Spacer(Modifier.width(6.dp))
            Stepper(name, field, current, min, max, onValue)
        }
    }
}

@Composable
private fun Stepper(name: String, field: FormField, current: BigDecimal?, min: BigDecimal?, max: BigDecimal?, onValue: (JsonElement) -> Unit) {
    val step = stepOf(field)
    fun move(by: BigDecimal) {
        var next = (current ?: min ?: BigDecimal.ZERO).add(by)
        if (min != null && next < min) next = min
        if (max != null && next > max) next = max
        onValue(numberJson(field, next))
    }
    Row(Modifier.padding(top = 4.dp)) {
        OutlinedButton(onClick = { move(step.negate()) }, modifier = Modifier.size(48.dp).semantics { contentDescription = "Decrease $name" }, contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp)) { Text("−") }
        Spacer(Modifier.width(4.dp))
        OutlinedButton(onClick = { move(step) }, modifier = Modifier.size(48.dp).semantics { contentDescription = "Increase $name" }, contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp)) { Text("+") }
    }
}

/** A seed: exact entry, a dice for a new random value now, what happens after each run, and the last used value. */
@Composable
internal fun SeedControl(
    field: FormField,
    value: JsonElement,
    mode: String?,
    lastUsed: JsonElement?,
    onValue: (JsonElement) -> Unit,
    onControl: (String) -> Unit,
) {
    Column {
        Row(verticalAlignment = Alignment.Top) {
            NumberField(field, value, onValue, Modifier.weight(1f))
            IconButton(onClick = {
                val spec = field.spec ?: return@IconButton
                ValueControl.next(spec, value, ValueControl.RANDOMIZE, Random.Default)?.let(onValue)
            }, modifier = Modifier.padding(top = 4.dp)) { Icon(Icons.Filled.Refresh, "New random seed") }
            if (mode != null) ControlMenu(mode, onControl, Modifier.padding(top = 8.dp))
        }
        if (lastUsed != null && display(lastUsed) != display(value)) {
            TextButton(onClick = { onValue(lastUsed) }) { Text("Use last run's: ${display(lastUsed)}") }
        }
    }
}

/** Width × height with swap and an aspect lock that keeps the ratio while one side changes. */
@Composable
internal fun SizeControl(
    width: FormField,
    height: FormField,
    widthValue: JsonElement,
    heightValue: JsonElement,
    onWidth: (JsonElement) -> Unit,
    onHeight: (JsonElement) -> Unit,
) {
    var ratio by remember { mutableStateOf<BigDecimal?>(null) }
    fun scaled(field: FormField, number: BigDecimal): JsonElement {
        var v = snap(field, number, BigDecimal.ZERO)
        option(field, "min")?.let { if (v < it) v = it }
        option(field, "max")?.let { if (v > it) v = it }
        return numberJson(field, v)
    }
    Row(verticalAlignment = Alignment.Top) {
        NumberField(width, widthValue, { v ->
            onWidth(v)
            val r = ratio
            val w = numberOf(v)
            if (r != null && w != null && r.signum() > 0) onHeight(scaled(height, w.divide(r, 6, RoundingMode.HALF_UP)))
        }, Modifier.weight(1f))
        Text("×", modifier = Modifier.padding(horizontal = 6.dp, vertical = 16.dp))
        NumberField(height, heightValue, { v ->
            onHeight(v)
            val r = ratio
            val h = numberOf(v)
            if (r != null && h != null) onWidth(scaled(width, h.multiply(r)))
        }, Modifier.weight(1f))
        IconButton(onClick = {
            onWidth(heightValue)
            onHeight(widthValue)
            ratio = ratio?.let { if (it.signum() > 0) BigDecimal.ONE.divide(it, 6, RoundingMode.HALF_UP) else it }
        }, modifier = Modifier.padding(top = 4.dp).semantics { contentDescription = "Swap width and height" }) { Text("⇄", style = MaterialTheme.typography.titleMedium) }
        IconToggleButton(checked = ratio != null, onCheckedChange = { lock ->
            val w = numberOf(widthValue)
            val h = numberOf(heightValue)
            ratio = if (lock && w != null && h != null && h.signum() > 0) w.divide(h, 6, RoundingMode.HALF_UP) else null
        }, modifier = Modifier.padding(top = 4.dp)) {
            Icon(Icons.Filled.Lock, if (ratio != null) "Aspect ratio locked" else "Lock aspect ratio", tint = if (ratio != null) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outline)
        }
    }
}

// endregion
// region Text

/** A prompt box that grows to a few lines, with a full-screen editor for long prompts. */
@Composable
internal fun PromptField(field: FormField, label: String, value: JsonElement, onValue: (JsonElement) -> Unit) {
    val external = (value as? JsonPrimitive)?.takeUnless { it is JsonNull }?.content.orEmpty()
    val (text, setText) = rememberSyncedText(field.key, external)
    var full by rememberOverlay<Boolean>(field.key.toString())
    OutlinedTextField(
        value = text,
        onValueChange = {
            setText(it)
            onValue(JsonPrimitive(it))
        },
        minLines = 3,
        maxLines = 8,
        trailingIcon = { IconButton(onClick = { full = true }) { Icon(Icons.Filled.Edit, "Edit in full screen") } },
        modifier = Modifier.fillMaxWidth().semantics { contentDescription = spokenField(label, text) },
    )
    if (full == true) {
        Dialog(onDismissRequest = { full = false }, properties = DialogProperties(usePlatformDefaultWidth = false)) {
            Surface(Modifier.fillMaxSize()) {
                Column(Modifier.fillMaxSize().imePadding().padding(16.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(label, style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
                        TextButton(onClick = { full = false }) { Text("Done") }
                    }
                    OutlinedTextField(
                        value = text,
                        onValueChange = {
                            setText(it)
                            onValue(JsonPrimitive(it))
                        },
                        modifier = Modifier.fillMaxWidth().weight(1f).semantics { contentDescription = spokenField(label, text) },
                    )
                    Text("${text.length} characters", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
    }
}

// endregion
// region Models

/** A model file: shown by name with its folder; picked from a searchable list grouped by folder. */
@Composable
internal fun ModelField(field: FormField, label: String, value: JsonElement, onValue: (JsonElement) -> Unit) {
    var open by remember { mutableStateOf(false) }
    val path = display(value)
    OutlinedCard(onClick = { open = true }, modifier = Modifier.fillMaxWidth().semantics { contentDescription = spokenField(label, path) }) {
        Row(Modifier.padding(horizontal = 16.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(path.substringAfterLast('/'), style = MaterialTheme.typography.bodyLarge, maxLines = 2, overflow = TextOverflow.Ellipsis)
                LayoutEngine.folderOf(path).takeIf { it.isNotEmpty() }?.let {
                    Text(it, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            Icon(Icons.Filled.ArrowDropDown, null)
        }
    }
    if (open) {
        ModelPicker(label, field.choices, value, onPick = {
            onValue(it)
            open = false
        }, onDismiss = { open = false })
    }
}

@Composable
private fun ModelPicker(title: String, choices: List<JsonElement>, current: JsonElement, onPick: (JsonElement) -> Unit, onDismiss: () -> Unit) {
    var query by remember { mutableStateOf("") }
    val currentFolder = LayoutEngine.folderOf(display(current))
    var folder by remember { mutableStateOf<String?>(null) }
    val folders = remember(choices) { choices.map { LayoutEngine.folderOf(display(it)) }.distinct().sorted() }
    val shown = remember(query, folder, choices) {
        val q = query.trim()
        choices.filter { c ->
            val name = display(c)
            (folder == null || LayoutEngine.folderOf(name) == folder) && (q.isEmpty() || name.contains(q, ignoreCase = true))
        }.groupBy { LayoutEngine.folderOf(display(it)) }.toSortedMap()
    }
    PickerDialog(title, onDismiss) {
        OutlinedTextField(
            value = query,
            onValueChange = { query = it },
            placeholder = { Text(searchFiles(choices.size)) },
            leadingIcon = { Icon(Icons.Filled.Search, null) },
            singleLine = true,
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp),
        )
        if (folders.size > 1) {
            LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp), contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 16.dp)) {
                item { FilterChip(selected = folder == null, onClick = { folder = null }, label = { Text("All") }) }
                items(folders.sortedByDescending { it == currentFolder }) { f ->
                    FilterChip(selected = folder == f, onClick = { folder = if (folder == f) null else f }, label = { Text(f.ifEmpty { "(top)" }) })
                }
            }
        }
        LazyColumn(Modifier.weight(1f)) {
            nothingToPick(query, choices.size, shown.size)?.let { item { NothingToPick(it) } }
            for ((group, items) in shown) {
                if (folder == null && folders.size > 1) {
                    item(key = "h:$group") {
                        Text(
                            group.ifEmpty { "(top folder)" },
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surface).padding(horizontal = 20.dp, vertical = 8.dp),
                        )
                    }
                }
                items(items, key = { "m:" + display(it) }) { choice ->
                    val selected = display(choice) == display(current)
                    Text(
                        display(choice).substringAfterLast('/'),
                        fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal,
                        color = if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.fillMaxWidth().selectable(selected = selected) { onPick(choice) }.padding(horizontal = 24.dp, vertical = 12.dp),
                    )
                    HorizontalDivider()
                }
            }
        }
    }
}

@Composable
internal fun NothingToPick(text: String) {
    Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(horizontal = 20.dp, vertical = 12.dp))
}

@Composable
private fun PickerDialog(title: String, onDismiss: () -> Unit, content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit) {
    Dialog(onDismissRequest = onDismiss, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Surface(shape = MaterialTheme.shapes.extraLarge, tonalElevation = 6.dp, modifier = Modifier.fillMaxWidth(0.94f).fillMaxHeight(0.85f)) {
            Column(Modifier.padding(vertical = 16.dp)) {
                Text(title, style = MaterialTheme.typography.titleLarge, modifier = Modifier.padding(horizontal = 20.dp, vertical = 4.dp))
                content()
                Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp), horizontalArrangement = Arrangement.End) {
                    TextButton(onClick = onDismiss) { Text("Cancel") }
                }
            }
        }
    }
}

// endregion
// region Input files

internal enum class MediaKind { IMAGE, VIDEO, AUDIO }

internal fun mediaKind(field: FormField): MediaKind {
    val options = field.spec?.options?.keys.orEmpty()
    return when {
        options.any { it.startsWith("video") } -> MediaKind.VIDEO
        options.any { it.startsWith("audio") } -> MediaKind.AUDIO
        else -> MediaKind.IMAGE
    }
}

private val IMAGE_FILE = Regex("""\.(png|jpe?g|webp|bmp|gif|tiff?|jfif|heic|heif)$""", RegexOption.IGNORE_CASE)

internal fun inputFile(path: String): OutputFile =
    OutputFile(path.substringAfterLast('/'), path.substringBeforeLast('/', ""), "input")

@Composable
private fun InputThumb(images: ImageLoader?, path: String, size: androidx.compose.ui.unit.Dp, modifier: Modifier = Modifier) {
    val shape = RoundedCornerShape(8.dp)
    if (IMAGE_FILE.containsMatchIn(path)) {
        RemoteImage(images, images?.thumbnailUrl(inputFile(path)), 256, path, modifier.size(size).clip(shape))
    } else {
        Box(modifier.size(size).clip(shape).background(MaterialTheme.colorScheme.secondaryContainer), contentAlignment = Alignment.Center) {
            Text(path.substringAfterLast('.').uppercase().take(5), style = MaterialTheme.typography.labelSmall)
        }
    }
}

/**
 * Launches the phone's picker for [kind]: the photo picker for images and videos (no permission
 * needed), the document picker for audio. [multiple] allows several images at once.
 */
@Composable
private fun rememberPhonePicker(kind: MediaKind, multiple: Boolean, onPicked: (List<android.net.Uri>) -> Unit): () -> Unit {
    val many = rememberLauncherForActivityResult(ActivityResultContracts.PickMultipleVisualMedia()) { onPicked(it) }
    val one = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri -> uri?.let { onPicked(listOf(it)) } }
    val doc = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> uri?.let { onPicked(listOf(it)) } }
    return {
        when (kind) {
            MediaKind.AUDIO -> doc.launch(arrayOf("audio/*"))
            MediaKind.VIDEO -> one.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
            MediaKind.IMAGE ->
                if (multiple) many.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                else one.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
    }
}

/** An input file: the current one, a new one from the phone (uploaded), or one already on the server. */
@Composable
internal fun MediaField(controller: RunController, field: FormField, label: String, value: JsonElement, images: ImageLoader?, uploading: Boolean, onValue: (JsonElement) -> Unit) {
    val kind = mediaKind(field)
    var browsing by remember { mutableStateOf(false) }
    val pick = rememberPhonePicker(kind, multiple = false) { uris -> controller.upload(uris) { _, paths -> onValue(JsonPrimitive(paths.first())) } }
    val path = display(value)
    Row(verticalAlignment = Alignment.CenterVertically) {
        InputThumb(images, path, 72.dp)
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            Text(path.substringAfterLast('/'), style = MaterialTheme.typography.bodyMedium, maxLines = 2, overflow = TextOverflow.Ellipsis)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = pick, enabled = !uploading) { Text("From phone") }
                OutlinedButton(onClick = { browsing = true }) { Text("On server") }
            }
        }
    }
    if (browsing) {
        ServerFiles(label, field.choices.map(::display), images, kind == MediaKind.IMAGE, path, onPick = {
            onValue(JsonPrimitive(it))
            browsing = false
        }, onDismiss = { browsing = false })
    }
}

/** RulZ "Load Image Batch (HEIC)": the list of images still to run, one per run, as on the desktop. */
@Composable
internal fun ImageBatchField(controller: RunController, field: FormField, label: String, value: JsonElement, queue: List<String>, images: ImageLoader?, uploading: Boolean) {
    var browsing by remember { mutableStateOf(false) }
    var clearing by remember { mutableStateOf(false) }
    val pick = rememberPhonePicker(MediaKind.IMAGE, multiple = true) { uris -> controller.upload(uris) { _, paths -> controller.addToBatch(field, paths) } }
    val current = display(value)
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            InputThumb(images, current, 88.dp)
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text(current.substringAfterLast('/'), style = MaterialTheme.typography.bodyMedium, maxLines = 2, overflow = TextOverflow.Ellipsis)
                Text(
                    when (queue.size) {
                        0 -> "No list: every run uses this image."
                        1 -> "1 image in the list. Images you add replace it after it has run."
                        else -> "${queue.size} images in the list. Each run takes the next one."
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        if (queue.size > 1) {
            LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                itemsIndexed(queue) { index, path ->
                    val first = Modifier.border(BorderStroke(2.dp, MaterialTheme.colorScheme.primary), RoundedCornerShape(8.dp))
                    InputThumb(images, path, 56.dp, if (index == 0) first else Modifier)
                }
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = pick, enabled = !uploading) { Text("Add from phone") }
            OutlinedButton(onClick = { browsing = true }) { Text("From server") }
            // One image is quick to add again; a longer list is asked about.
            if (queue.isNotEmpty()) TextButton(onClick = { if (queue.size > 1) clearing = true else controller.clearBatch(field) }) { Text("Clear list") }
        }
    }
    if (clearing) {
        ConfirmDialog(
            "Clear the list?", "The ${queue.size} images leave the list. The files stay on the server.",
            "Clear list", "Keep list", onConfirm = { controller.clearBatch(field) }, onDismiss = { clearing = false },
        )
    }
    if (browsing) {
        ServerFiles(label, field.choices.map(::display), images, true, current, onPick = {
            controller.addToBatch(field, listOf(it))
            browsing = false
        }, onDismiss = { browsing = false })
    }
}

/** The server's input files as a searchable thumbnail grid (some folders hold a thousand files). */
@Composable
private fun ServerFiles(title: String, files: List<String>, images: ImageLoader?, thumbnails: Boolean, current: String, onPick: (String) -> Unit, onDismiss: () -> Unit) {
    var query by remember { mutableStateOf("") }
    val shown = remember(query, files) {
        val q = query.trim()
        // Newest uploads are usually wanted; the server lists by name, so show the list reversed.
        (if (q.isEmpty()) files else files.filter { it.contains(q, ignoreCase = true) }).reversed()
    }
    PickerDialog(title, onDismiss) {
        OutlinedTextField(
            value = query,
            onValueChange = { query = it },
            placeholder = { Text(searchFiles(files.size)) },
            leadingIcon = { Icon(Icons.Filled.Search, null) },
            singleLine = true,
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp),
        )
        val nothing = nothingToPick(query, files.size, shown.size)
        if (nothing != null) {
            Column(Modifier.weight(1f)) { NothingToPick(nothing) }
        } else if (thumbnails) {
            LazyVerticalGrid(GridCells.Adaptive(104.dp), Modifier.weight(1f).padding(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                items(shown, key = { it }) { path ->
                    val selected = path == current
                    Column(Modifier.selectable(selected = selected) { onPick(path) }) {
                        InputThumb(images, path, 104.dp, Modifier.aspectRatio(1f).let { if (selected) it.border(BorderStroke(3.dp, MaterialTheme.colorScheme.primary), RoundedCornerShape(8.dp)) else it })
                        Text(path.substringAfterLast('/'), style = MaterialTheme.typography.labelSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    }
                }
            }
        } else {
            LazyColumn(Modifier.weight(1f)) {
                items(shown, key = { it }) { path ->
                    Text(path, modifier = Modifier.fillMaxWidth().selectable(selected = path == current) { onPick(path) }.padding(horizontal = 20.dp, vertical = 12.dp))
                    HorizontalDivider()
                }
            }
        }
    }
}

// endregion

/** A node switch: on, or bypassed (muted, for a node the desktop had muted). */
@Composable
internal fun ToggleRow(label: String, summary: String?, enabled: Boolean, onToggle: (Boolean) -> Unit, modifier: Modifier = Modifier) {
    Row(modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(label, style = MaterialTheme.typography.bodyLarge, color = if (enabled) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant)
            Text(
                listOfNotNull(summary, if (enabled) null else "off").joinToString(" · ").ifEmpty { "on" },
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
        }
        Switch(checked = enabled, onCheckedChange = onToggle, modifier = Modifier.semantics { contentDescription = label })
    }
}
