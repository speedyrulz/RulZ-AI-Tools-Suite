package dev.rulz.comfy.core.workflow

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/** One input of a node class, from the server's `/object_info`. */
data class InputSpec(
    val name: String,
    /** `INT`, `IMAGE`, `COMBO`, ... A legacy option list is reported as `COMBO`. */
    val type: String,
    val options: JsonObject,
    val isOptional: Boolean,
    /** The choices of a combo, when the definition lists them. */
    val choices: List<JsonElement>?,
) {
    /** The input is a socket even though its type would normally get a widget. */
    val forceInput: Boolean get() = flag("forceInput")

    /** A type the stock frontend always draws as a widget, with the value saved in the workflow. */
    val isCoreWidget: Boolean get() = !forceInput && type in CORE_WIDGET_TYPES

    /** Inputs whose sockets and widgets the frontend creates at run time (V3 schema). */
    val isDynamic: Boolean get() = type.startsWith("COMFY_")

    fun flag(option: String): Boolean = isTruthy(options[option])

    /**
     * The value the desktop gives a freshly created widget of this type. Used only when a workflow
     * was saved before the input existed, which is the one case where the saved file has no value.
     */
    fun widgetDefault(): JsonElement? {
        val default = options["default"]?.takeUnless { it is JsonNull }
        return when (type) {
            INT, FLOAT -> default ?: JsonPrimitive(0)
            BOOLEAN -> default ?: JsonPrimitive(false)
            STRING -> default ?: JsonPrimitive("")
            COMBO -> default?.takeIf(::isTruthy) ?: choices?.firstOrNull()
            else -> null
        }
    }

    /**
     * The inputs that appear under a dynamic combo when [selected] is its value. Their full names
     * are `<this name>.<their name>`.
     */
    fun dynamicInputs(selected: String?): Map<String, InputSpec> {
        if (type != DYNAMIC_COMBO) return emptyMap()
        val all = (options["options"] as? JsonArray).orEmpty().filterIsInstance<JsonObject>()
        val matching = all.filter { (it["key"] as? JsonPrimitive)?.content == selected }
        // An unknown selection should not make its values look undeclared, so fall back to all of them.
        return matching.ifEmpty { all }
            .flatMap { parseInputs(it["inputs"] as? JsonObject, order = null) }
            .associateBy { it.name }
    }

    companion object {
        const val INT = "INT"
        const val FLOAT = "FLOAT"
        const val BOOLEAN = "BOOLEAN"
        const val STRING = "STRING"
        const val COMBO = "COMBO"
        const val DYNAMIC_COMBO = "COMFY_DYNAMICCOMBO_V3"

        private val CORE_WIDGET_TYPES = setOf(INT, FLOAT, BOOLEAN, STRING, COMBO, DYNAMIC_COMBO)

        /** JavaScript truthiness, which is what the frontend applies to option flags. */
        internal fun isTruthy(json: JsonElement?): Boolean =
            when (json) {
                null, JsonNull -> false
                is JsonPrimitive ->
                    if (json.isString) json.content.isNotEmpty()
                    else json.content != "false" && json.content.toDoubleOrNull() != 0.0 && json.content != "NaN"
                else -> true
            }

        /**
         * Reads an `{"required": {...}, "optional": {...}}` block in the order the frontend creates
         * the inputs: required ones in `input_order`, then optional ones, then any not listed.
         */
        internal fun parseInputs(input: JsonObject?, order: JsonObject?): List<InputSpec> {
            val specs = LinkedHashMap<String, InputSpec>()
            for ((section, optional) in listOf("required" to false, "optional" to true)) {
                for ((name, spec) in (input?.get(section) as? JsonObject).orEmpty()) {
                    specs.getOrPut(name) { parseSpec(name, spec, optional) }
                }
            }
            if (order == null) return specs.values.toList()

            val ordered = LinkedHashMap<String, InputSpec>()
            for ((section, optional) in listOf("required" to false, "optional" to true)) {
                for (name in (order[section] as? JsonArray).orEmpty()) {
                    val spec = specs[(name as? JsonPrimitive)?.content] ?: continue
                    if (spec.isOptional == optional) ordered.getOrPut(spec.name) { spec }
                }
            }
            for (spec in specs.values) ordered.getOrPut(spec.name) { spec }
            return ordered.values.toList()
        }

        private fun parseSpec(name: String, spec: JsonElement, optional: Boolean): InputSpec {
            val head = if (spec is JsonArray) spec.getOrNull(0) else spec
            val options = (spec as? JsonArray)?.getOrNull(1) as? JsonObject ?: JsonObject(emptyMap())
            return when (head) {
                is JsonArray -> InputSpec(name, COMBO, options, optional, head.toList())
                is JsonPrimitive ->
                    InputSpec(name, head.content, options, optional, (options["options"] as? JsonArray)?.toList())
                else -> InputSpec(name, "*", options, optional, null)
            }
        }
    }
}

/** What the server says about one node class. */
data class NodeDefinition(
    val name: String,
    val displayName: String,
    /** In the order the desktop creates them, which is also the order of positional widget values. */
    val inputs: List<InputSpec>,
    val isOutputNode: Boolean,
    /** Menu path such as `model/loaders` or `sampling`. Custom packs use their own names. */
    val category: String = "",
    /** Output types in slot order, such as `LATENT` or `IMAGE`. */
    val outputTypes: List<String> = emptyList(),
) {
    private val byName = inputs.associateBy { it.name }

    /** The title the desktop shows for a node that was never renamed. */
    val defaultTitle: String get() = displayName.ifEmpty { name }

    fun input(name: String): InputSpec? = byName[name]

    /**
     * Finds the definition of a widget by the name it is saved under. Besides plain inputs this
     * covers the inputs of a dynamic combo, saved as `combo.child` (and `combo.child.grandchild`
     * when combos are nested). [valueOf] returns the saved value of another widget on the same
     * node; it is how the selected option of each combo on the way is known.
     */
    fun widget(name: String, valueOf: (String) -> JsonElement?): InputSpec? {
        byName[name]?.let { return it }
        var scope = byName
        var prefix = ""
        var rest = name
        while (true) {
            // Try the longest parent name first, since input names may themselves contain dots.
            val parentName =
                generateSequence(rest.lastIndexOf('.')) { rest.lastIndexOf('.', it - 1) }
                    .takeWhile { it > 0 }
                    .map { rest.substring(0, it) }
                    .firstOrNull { scope[it]?.type == InputSpec.DYNAMIC_COMBO }
                    ?: return null
            val parent = scope.getValue(parentName)
            prefix += "$parentName."
            rest = rest.substring(parentName.length + 1)
            val selected = (valueOf(prefix.dropLast(1)) as? JsonPrimitive)?.content
            scope = parent.dynamicInputs(selected)
            scope[rest]?.let { return it }
        }
    }

    companion object {
        fun parse(name: String, json: JsonObject): NodeDefinition =
            NodeDefinition(
                name = name,
                // Some classes report `"display_name": null`; the desktop then shows the class name.
                displayName = (json["display_name"] as? JsonPrimitive)?.takeIf { it.isString }?.content.orEmpty(),
                inputs = InputSpec.parseInputs(json["input"] as? JsonObject, json["input_order"] as? JsonObject),
                isOutputNode = InputSpec.isTruthy(json["output_node"]),
                category = (json["category"] as? JsonPrimitive)?.takeIf { it.isString }?.content.orEmpty(),
                outputTypes = (json["output"] as? JsonArray).orEmpty().map { (it as? JsonPrimitive)?.content ?: "COMBO" },
            )
    }
}

/**
 * Node definitions for the classes a workflow uses. Unknown classes simply are not in it. Compared by
 * content, so a second answer from the server that says the same can be told from a changed one.
 */
data class NodeDefinitions(
    private val byClass: Map<String, NodeDefinition>,
    /** Classes the server has but failed to describe, because the node's own code raised an error. */
    val broken: Set<String> = emptySet(),
) {
    operator fun get(type: String): NodeDefinition? = byClass[type]

    val size: Int get() = byClass.size

    operator fun plus(other: NodeDefinitions): NodeDefinitions = NodeDefinitions(byClass + other.byClass, broken + other.broken)

    companion object {
        private val json = Json { isLenient = true }

        /** Parses a `/object_info` or `/object_info/<class>` response: an object keyed by class name. */
        fun parse(objectInfo: JsonObject): NodeDefinitions =
            NodeDefinitions(
                objectInfo.entries
                    .mapNotNull { (name, value) -> (value as? JsonObject)?.let { name to NodeDefinition.parse(name, it) } }
                    .toMap(),
            )

        fun parse(text: String): NodeDefinitions =
            parse(json.parseToJsonElement(text) as? JsonObject ?: JsonObject(emptyMap()))
    }
}
