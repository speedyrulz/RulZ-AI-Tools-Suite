package dev.rulz.comfyremote.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Lock
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectable
import androidx.compose.ui.semantics.selected
import androidx.compose.material.icons.filled.Search
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.error
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import dev.rulz.comfy.core.workflow.FieldKind
import dev.rulz.comfy.core.workflow.FormField
import dev.rulz.comfy.core.workflow.ValueControl
import java.math.BigDecimal
import java.math.BigInteger
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonPrimitive

/**
 * Text that the user is typing must not be overwritten by the state coming back a frame later, but
 * changes made elsewhere (reset, the seed moving on after a run) must show. Values this field sent
 * itself are remembered and ignored when they come back.
 *
 * [same] says when two texts stand for one value. A typed "5" in a decimal field is stored as the
 * number 5.0 and comes back as "5.0"; without this that would replace the text under the cursor and
 * the next key (the "." of "5.5", say) would land in the wrong place.
 */
@Composable
internal fun rememberSyncedText(key: Any, external: String, same: (String, String) -> Boolean = { a, b -> a == b }): Pair<String, (String) -> Unit> {
    var text by remember(key) { mutableStateOf(external) }
    val sent = remember(key) { HashSet<String>() }
    LaunchedEffect(key, external) {
        if (!same(text, external) && sent.none { same(it, external) }) text = external
        if (same(external, text)) sent.clear()
    }
    return text to { new: String ->
        text = new
        sent += new
    }
}

/** "5", "5.0" and " 5.00" are one number; texts that are not numbers are only the same when equal. */
internal fun sameNumber(a: String, b: String): Boolean {
    if (a == b) return true
    val x = a.trim().toBigDecimalOrNull() ?: return false
    val y = b.trim().toBigDecimalOrNull() ?: return false
    return x.compareTo(y) == 0
}

@Composable
internal fun NumberField(field: FormField, value: JsonElement, onValue: (JsonElement) -> Unit, modifier: Modifier, showRange: Boolean = true) {
    val external = (value as? JsonPrimitive)?.takeUnless { it is JsonNull }?.content.orEmpty()
    val (text, setText) = rememberSyncedText(field.key, external, ::sameNumber)
    val options = field.spec?.options
    val min = (options?.get("min") as? JsonPrimitive)?.content?.toBigDecimalOrNull()
    val max = (options?.get("max") as? JsonPrimitive)?.content?.toBigDecimalOrNull()
    val isInt = field.kind == FieldKind.INT

    fun parse(input: String): JsonElement? {
        val trimmed = input.trim()
        val number = trimmed.toBigDecimalOrNull() ?: return null
        if (min != null && number < min) return null
        if (max != null && number > max) return null
        return if (isInt) {
            // BigInteger keeps 64-bit seeds exact; a Long would overflow above 2^63.
            runCatching { JsonPrimitive(BigInteger(trimmed)) }.getOrNull()
        } else {
            JsonPrimitive(number.toDouble())
        }
    }

    val problem = if (parse(text) == null) numberProblem(isInt, min, max, external.takeIf { parse(it) != null }.orEmpty()) else null
    val box = LocalNumberBox.current
    if (box != null && !showRange) {
        DisposableEffect(box, problem) {
            box.problem = problem
            onDispose { box.problem = null }
        }
    }
    OutlinedTextField(
        value = text,
        onValueChange = { input ->
            setText(input)
            parse(input)?.let(onValue)
        },
        singleLine = true,
        isError = problem != null,
        supportingText = problem?.takeIf { showRange }?.let { { Text(it) } },
        keyboardOptions = KeyboardOptions(
            keyboardType = when {
                min != null && min.signum() >= 0 -> if (isInt) KeyboardType.Number else KeyboardType.Decimal
                // Number keyboards often have no minus sign.
                else -> KeyboardType.Text
            },
        ),
        modifier = modifier.semantics {
            contentDescription = spokenField(box?.label ?: field.name, text)
            if (problem != null) error(problem)
        },
    )
}

/**
 * What a screen reader says for a value whose label is drawn outside its control. The value is part
 * of it, because a description can be read instead of the text in the box.
 */
internal fun spokenField(name: String, value: String): String = if (value.isEmpty()) name else "$name, $value"

/** Text that cannot be used is never sent, so say what is expected and which value a run takes meanwhile. */
internal fun numberProblem(isInt: Boolean, min: BigDecimal?, max: BigDecimal?, used: String): String =
    rangeText(isInt, min, max) + "." + if (used.isEmpty()) "" else " Until then runs use $used."

private fun rangeText(isInt: Boolean, min: BigDecimal?, max: BigDecimal?): String {
    val kind = if (isInt) "A whole number" else "A number"
    return when {
        min != null && max != null -> "$kind from ${min.toPlainString()} to ${max.toPlainString()}"
        min != null -> "$kind of at least ${min.toPlainString()}"
        max != null -> "$kind up to ${max.toPlainString()}"
        else -> kind
    }
}

/** fixed / increment / decrement / randomize: what happens to the value after each run. */
@Composable
internal fun ControlMenu(mode: String, onControl: (String) -> Unit, modifier: Modifier) {
    var open by remember { mutableStateOf(false) }
    OutlinedButton(onClick = { open = true }, modifier = modifier.semantics { contentDescription = "After each run: $mode" }) {
        if (mode == ValueControl.FIXED) {
            Icon(Icons.Filled.Lock, null, Modifier.padding(end = 4.dp).size(18.dp))
        }
        Text(mode, maxLines = 1)
        Icon(Icons.Filled.ArrowDropDown, null)
    }
    DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
        Text(
            "After each run",
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp),
        )
        for (option in ValueControl.MODES) {
            DropdownMenuItem(
                text = { Text(option, fontWeight = if (option == mode) FontWeight.Bold else FontWeight.Normal) },
                modifier = Modifier.semantics { selected = option == mode },
                onClick = {
                    onControl(option)
                    open = false
                },
            )
        }
    }
}

@Composable
internal fun TextValue(field: FormField, label: String, value: JsonElement, onValue: (JsonElement) -> Unit) {
    val external = (value as? JsonPrimitive)?.takeUnless { it is JsonNull }?.content.orEmpty()
    val (text, setText) = rememberSyncedText(field.key, external)
    val multiline = field.kind == FieldKind.MULTILINE_TEXT
    OutlinedTextField(
        value = text,
        onValueChange = {
            setText(it)
            onValue(JsonPrimitive(it))
        },
        singleLine = !multiline,
        minLines = if (multiline) 2 else 1,
        maxLines = if (multiline) 10 else 1,
        modifier = Modifier.fillMaxWidth().semantics { contentDescription = spokenField(label, text) },
    )
}

@Composable
internal fun ComboField(field: FormField, label: String, value: JsonElement, onValue: (JsonElement) -> Unit) {
    var open by remember { mutableStateOf(false) }
    OutlinedCard(
        onClick = { open = true },
        modifier = Modifier.fillMaxWidth().semantics { contentDescription = spokenField(label, display(value)) },
    ) {
        Row(Modifier.padding(horizontal = 16.dp, vertical = 14.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(display(value), style = MaterialTheme.typography.bodyLarge, maxLines = 2, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
            Icon(Icons.Filled.ArrowDropDown, null)
        }
    }
    if (open) {
        ChoiceDialog(label, field.choices, value, onPick = {
            onValue(it)
            open = false
        }, onDismiss = { open = false })
    }
}

/** A searchable list; some combos list a thousand input files. */
@Composable
private fun ChoiceDialog(title: String, choices: List<JsonElement>, current: JsonElement, onPick: (JsonElement) -> Unit, onDismiss: () -> Unit) {
    var query by remember { mutableStateOf("") }
    val shown = remember(query, choices) {
        val q = query.trim()
        if (q.isEmpty()) choices else choices.filter { display(it).contains(q, ignoreCase = true) }
    }
    Dialog(onDismissRequest = onDismiss, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Surface(
            shape = MaterialTheme.shapes.extraLarge,
            tonalElevation = 6.dp,
            modifier = Modifier.fillMaxWidth(0.94f).fillMaxHeight(0.85f),
        ) {
            Column(Modifier.padding(vertical = 16.dp)) {
                Text(title, style = MaterialTheme.typography.titleLarge, modifier = Modifier.padding(horizontal = 20.dp))
                if (choices.size > 8) {
                    OutlinedTextField(
                        value = query,
                        onValueChange = { query = it },
                        placeholder = { Text("Search ${choices.size} choices") },
                        leadingIcon = { Icon(Icons.Filled.Search, null) },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
                    )
                }
                LazyColumn(Modifier.weight(1f)) {
                    nothingToPick(query, choices.size, shown.size, empty = "Nothing to choose from.")?.let { item { NothingToPick(it) } }
                    items(shown) { choice ->
                        val selected = display(choice) == display(current)
                        Text(
                            display(choice),
                            style = MaterialTheme.typography.bodyLarge,
                            fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal,
                            color = if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
                            modifier = Modifier.fillMaxWidth().selectable(selected = selected) { onPick(choice) }.padding(horizontal = 20.dp, vertical = 12.dp),
                        )
                        HorizontalDivider()
                    }
                }
                Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp), horizontalArrangement = Arrangement.End) {
                    TextButton(onClick = onDismiss) { Text("Cancel") }
                }
            }
        }
    }
}

/** A value as a person reads it: strings without quotes, anything else as JSON. */
fun display(value: JsonElement): String = when (value) {
    is JsonNull -> "—"
    is JsonPrimitive -> value.content
    else -> value.toString().let { if (it.length > 200) it.take(200) + "…" else it }
}
