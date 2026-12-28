package dev.rulz.comfy.core.workflow

import kotlin.math.floor
import kotlin.random.Random
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonPrimitive

/**
 * What the desktop changes in its own copy of a workflow once a run has been queued, so that the
 * next run differs. The app applies the same changes to the phone's values.
 *
 * - `control_after_generate` (frontend 1.58.5 `valueControl.ts`): increment, decrement or
 *   randomize the widget it belongs to, mostly seeds. Without this, a second run sends the same
 *   prompt and the server answers from its cache without sampling anything.
 * - RulZ "Load Image Batch (HEIC)" (`ComfyUI-RulZnodes/web/heic_batch.js`): the node keeps a list
 *   of images in `properties.rulz_queue`; after each run it moves on to the next one, and once the
 *   last one has been queued it marks the list as spent.
 */
object AfterQueue {
    internal const val IMAGE_BATCH_NODE = "LoadImageBatchHEIC"
    internal const val IMAGE_QUEUE = "rulz_queue"
    internal const val IMAGE_QUEUE_SPENT = "rulz_spent"
    private const val CONTROL_FILTER = "control_filter_list"

    /**
     * The values to store after a run is queued. [workflow] holds the values as they are now, [sent]
     * those of the run. The form can be edited while the request is under way, so a value moves on
     * only while it still is the one that was sent; what the user set meanwhile is for the next run.
     */
    fun changes(workflow: Workflow, form: WorkflowForm, random: Random = Random.Default, sent: Workflow = workflow): Map<ValueKey, JsonElement> {
        val result = LinkedHashMap<ValueKey, JsonElement>()
        for (field in form.fields) {
            val control = field.control ?: continue
            val spec = field.spec ?: continue
            val mode = (WorkflowEditor.valueOf(workflow, control) as? JsonPrimitive)?.content ?: continue
            val current = WorkflowEditor.valueOf(workflow, field.key) ?: continue
            if (sent !== workflow && !WorkflowEditor.sameValue(WorkflowEditor.valueOf(sent, field.key), current)) continue
            val filter = (WorkflowEditor.valueOf(workflow, control.copy(name = CONTROL_FILTER)) as? JsonPrimitive)?.content
            ValueControl.next(spec, current, mode, random, filter)?.let { result[field.key] = it }
        }
        for (queueKey in form.imageBatchNodes) {
            val queue = WorkflowEditor.valueOf(workflow, queueKey) as? JsonArray ?: continue
            if (sent !== workflow && !continuesList(workflow, sent, queueKey)) continue
            when {
                queue.size > 1 -> {
                    val rest = JsonArray(queue.drop(1))
                    result[queueKey] = rest
                    result[ValueKey(queueKey.graph, queueKey.nodeId, "image")] = rest.first()
                }
                queue.size == 1 -> result[queueKey.copy(name = IMAGE_QUEUE_SPENT)] = JsonPrimitive(true)
            }
        }
        return result
    }

    /** Whether the list is the one that was sent, with nothing changed but images added at its end. */
    private fun continuesList(now: Workflow, sent: Workflow, queueKey: ValueKey): Boolean {
        val spentKey = queueKey.copy(name = IMAGE_QUEUE_SPENT)
        fun spent(workflow: Workflow) = InputSpec.isTruthy(WorkflowEditor.valueOf(workflow, spentKey))
        val before = WorkflowEditor.valueOf(sent, queueKey) as? JsonArray ?: return false
        val after = WorkflowEditor.valueOf(now, queueKey) as? JsonArray ?: return false
        // A spent list is replaced by the images that are picked next, so those are a new list.
        return spent(sent) == spent(now) && after.take(before.size) == before.toList()
    }
}

/** `control_after_generate`, as the desktop computes the next value. */
object ValueControl {
    const val FIXED = "fixed"
    const val INCREMENT = "increment"
    const val INCREMENT_WRAP = "increment-wrap"
    const val DECREMENT = "decrement"
    const val RANDOMIZE = "randomize"

    /** The modes the desktop offers in its dropdown. */
    val MODES = listOf(FIXED, INCREMENT, DECREMENT, RANDOMIZE)

    /** The frontend keeps numbers inside +-2^50 so that steps stay exact in a JavaScript double. */
    private const val SAFE_MAX = 1125899906842624.0
    private const val SAFE_MIN = -1125899906842624.0

    /** The next value, or null when [mode] leaves the value alone. */
    fun next(spec: InputSpec, current: JsonElement, mode: String, random: Random, filter: String? = null): JsonElement? {
        if (mode == FIXED) return null
        if (spec.type == InputSpec.COMBO) return nextChoice(spec.choices.orEmpty(), current, mode, random, filter)
        if (spec.type != InputSpec.INT && spec.type != InputSpec.FLOAT) return null
        val value = (current as? JsonPrimitive)?.takeUnless { it.isString || it is JsonNull }?.content?.toDoubleOrNull() ?: return null

        fun option(name: String) = (spec.options[name] as? JsonPrimitive)?.content?.toDoubleOrNull()
        // The widget's own limits, with the defaults the frontend's number widgets use.
        val max = minOf(SAFE_MAX, option("max") ?: 2048.0)
        val min = maxOf(SAFE_MIN, option("min") ?: 0.0)
        val step = (option("step") ?: if (spec.type == InputSpec.INT) 1.0 else 0.5).takeIf { it > 0 } ?: 1.0
        val next =
            when (mode) {
                INCREMENT, INCREMENT_WRAP -> value + step
                DECREMENT -> value - step
                RANDOMIZE -> floor(random.nextDouble() * ((max - min) / step)) * step + min
                else -> return null
            }
        // Raised to the minimum, then lowered to the maximum, in the frontend's order. Not coerceIn:
        // that throws when a node declares a minimum above the maximum (or above the default 2048
        // without declaring a maximum), where the desktop quietly ends up at the maximum.
        return number(minOf(maxOf(next, min), max))
    }

    private fun nextChoice(all: List<JsonElement>, current: JsonElement, mode: String, random: Random, filter: String?): JsonElement? {
        val choices = all.filter { it is JsonPrimitive && it !is JsonNull }
        val check = comboFilter(filter)
        val values = if (check == null) choices else choices.filter { check((it as JsonPrimitive).content) }
        if (values.isEmpty()) return null
        var index = values.indexOfFirst { (it as JsonPrimitive).content == (current as? JsonPrimitive)?.content }
        when (mode) {
            INCREMENT -> index += 1
            INCREMENT_WRAP -> index = if (index + 1 >= values.size) 0 else index + 1
            DECREMENT -> index -= 1
            RANDOMIZE -> index = random.nextInt(values.size)
            else -> return null
        }
        return values[index.coerceIn(0, values.size - 1)]
    }

    /** `/regex/` or a case-insensitive substring, as the desktop reads the combo filter box. */
    private fun comboFilter(filter: String?): ((String) -> Boolean)? {
        if (filter.isNullOrEmpty()) return null
        if (filter.length > 1 && filter.startsWith('/') && filter.endsWith('/')) {
            runCatching { Regex(filter.substring(1, filter.length - 1)) }.getOrNull()?.let { regex -> return { regex.containsMatchIn(it) } }
        }
        val lower = filter.lowercase()
        return { it.lowercase().contains(lower) }
    }

    /** Whole numbers are written without a decimal point, as JavaScript prints them. */
    private fun number(value: Double): JsonPrimitive =
        if (value == floor(value) && kotlin.math.abs(value) < 9.007199254740992E15) JsonPrimitive(value.toLong()) else JsonPrimitive(value)
}

/**
 * Adding images to a RulZ "Load Image Batch (HEIC)" node, as its `heic_batch.js` does when images
 * are picked, uploaded or dropped on the desktop: they go to the end of the node's list (or replace
 * it, once its last image has been queued), and the `image` widget shows the head of the list.
 */
object ImageBatch {
    const val NODE_TYPE = AfterQueue.IMAGE_BATCH_NODE
    private const val SPENT = "rulz_spent"

    fun queueKey(graph: String?, nodeId: String) = ValueKey(graph, nodeId, AfterQueue.IMAGE_QUEUE, ValueKey.Kind.PROPERTY)

    /** The node's list as stored in [workflow] (with the phone's values applied). */
    fun queue(workflow: Workflow, graph: String?, nodeId: String): List<String> =
        (WorkflowEditor.valueOf(workflow, queueKey(graph, nodeId)) as? JsonArray).orEmpty()
            .mapNotNull { (it as? JsonPrimitive)?.takeIf { p -> p.isString }?.content }

    fun isSpent(workflow: Workflow, graph: String?, nodeId: String): Boolean =
        (WorkflowEditor.valueOf(workflow, queueKey(graph, nodeId).copy(name = SPENT)) as? JsonPrimitive)?.content == "true"

    /** The values that add [paths] (server input paths, `sub/name.png`) to the node. */
    fun add(workflow: Workflow, graph: String?, nodeId: String, paths: List<String>): Map<ValueKey, JsonElement> {
        if (paths.isEmpty()) return emptyMap()
        val current = if (isSpent(workflow, graph, nodeId)) emptyList() else queue(workflow, graph, nodeId)
        val next = current + paths
        return mapOf(
            queueKey(graph, nodeId) to JsonArray(next.map(::JsonPrimitive)),
            queueKey(graph, nodeId).copy(name = SPENT) to JsonPrimitive(false),
            ValueKey(graph, nodeId, "image") to JsonPrimitive(next.first()),
        )
    }

    /** "clear list": empties the list; the selected image stays as it is. */
    fun clear(graph: String?, nodeId: String): Map<ValueKey, JsonElement> =
        mapOf(queueKey(graph, nodeId) to JsonArray(emptyList()), queueKey(graph, nodeId).copy(name = SPENT) to JsonPrimitive(false))
}
