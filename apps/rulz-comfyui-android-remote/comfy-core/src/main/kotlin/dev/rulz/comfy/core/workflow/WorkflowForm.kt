package dev.rulz.comfy.core.workflow

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/** Where one value is stored in the saved workflow file. */
data class ValueKey(
    /** The subgraph definition the node is in, or null for the top level of the workflow. */
    val graph: String?,
    val nodeId: String,
    val name: String,
    val kind: Kind = Kind.WIDGET,
) {
    enum class Kind {
        /** A widget value, saved in `widgets_values_named` and `widgets_values`. */
        WIDGET,

        /** An entry of the node's `properties`, where some node packs keep their own state. */
        PROPERTY,

        /** The node's `mode`: on, muted or bypassed. [name] is always `mode`. */
        MODE,
    }

    /** A stable text form, used to store layout preferences. */
    override fun toString(): String = "${graph.orEmpty()}|$nodeId|$name|$kind"

    companion object {
        fun mode(graph: String?, nodeId: String) = ValueKey(graph, nodeId, "mode", Kind.MODE)
    }
}

/**
 * A node the form walked through: one that sends something to the server, or a bypassed or muted
 * node that could be switched back on.
 */
class FormNode(
    /** Where the node's mode is stored. */
    val key: ValueKey,
    /** Node class, or the subgraph definition id for a subgraph instance. */
    val type: String,
    /** The title the desktop shows: the user's title, else the class's display name or subgraph name. */
    val title: String,
    /** Titles from the top level down to this node, for subgraph interiors. */
    val titlePath: List<String>,
    val serverId: String,
    val mode: Int,
    val isSubgraph: Boolean,
    /** The node itself and the subgraph instances it sits in, top level first. */
    val chain: List<ValueKey>,
    val definition: NodeDefinition?,
) {
    val isActive: Boolean get() = mode != NodeMode.NEVER && mode != NodeMode.BYPASS
}

/** The control a form field needs. Phase 2 draws one plain control per kind. */
enum class FieldKind { INT, FLOAT, BOOLEAN, TEXT, MULTILINE_TEXT, COMBO, READ_ONLY }

/** One value the user can see, and usually change, before running the workflow. */
class FormField(
    val key: ValueKey,
    /** The widget name, which is also the input name the server knows. */
    val name: String,
    val kind: FieldKind,
    /** The server's definition of the input, which gives limits, steps and combo choices. */
    val spec: InputSpec?,
    val savedValue: JsonElement,
    /**
     * The `control_after_generate` value that changes this field after each run (seeds, mostly).
     * For a value typed on a subgraph instance this lives on the node inside the subgraph.
     */
    val control: ValueKey?,
    /** The value is typed on a subgraph instance and feeds one or more nodes inside it. */
    val promoted: Boolean = false,
    /** The node the value is stored on (the subgraph instance, for a promoted value). */
    val node: FormNode? = null,
    /** The class of the node that uses the value: [node]'s class, or for a promoted value the inner node's. */
    val targetType: String? = null,
    /** For a promoted value: every input inside the subgraph that it feeds. */
    val feeds: List<Feed> = emptyList(),
    /** For the value of a legacy primitive node: every input beside it that it is wired to, each with a [Feed.path] of one node. */
    val wiredTo: List<Feed> = emptyList(),
) {
    val choices: List<JsonElement> get() = spec?.choices.orEmpty()

    /** The server marks the input as one most people leave alone. */
    val isAdvanced: Boolean get() = spec?.flag("advanced") == true

    /** The value belongs to a node inside a subgraph definition rather than to the top level. */
    val isInterior: Boolean get() = key.graph != null
}

/**
 * An input inside a subgraph that a value typed on the instance feeds. [path] is the node ids
 * below the instance (more than one when it goes through nested instances); on the server the node
 * is `<instance id>:<path joined by ":">`. [names] are the input's name and its widget name.
 */
class Feed(val path: List<String>, val names: Set<String>)

/** The fields of one node, or of one subgraph instance (the values typed on the instance itself). */
class FormSection(
    val title: String,
    /** The node's id on the server, once per subgraph instance it sits in (`7:2`, `9:2`, ...). */
    val nodeIds: List<String>,
    val fields: List<FormField>,
)

/**
 * Every widget of a workflow that ends up in the prompt and is not fed by a link, grouped by node,
 * in file order. This is the plain run screen of Phase 2; Phase 3 replaces the order and grouping.
 *
 * Which nodes count follows [PromptBuilder]: muted and bypassed nodes are left out, a muted or
 * bypassed subgraph instance at the top level is not opened, and nested instances always are. A
 * node inside a subgraph is listed once even when several instances use that subgraph, because its
 * values are stored once, in the subgraph definition.
 */
class WorkflowForm(val sections: List<FormSection>, val nodes: List<FormNode> = emptyList()) {
    val fields: List<FormField> get() = sections.flatMap { it.fields }

    /** Nodes whose state changes after each run (see [AfterQueue]). */
    internal val imageBatchNodes = ArrayList<ValueKey>()

    /**
     * The field that sets input [input] of the node the server calls [serverNodeId] (`7:2` inside
     * subgraphs): where a problem the server reports for that input (`node_errors`) is shown. For
     * an input fed by a value typed on a subgraph instance, that is the instance's field. Null when
     * the input is fed by a link or is not on the run screen.
     */
    fun fieldFor(serverNodeId: String, input: String?): FormField? {
        if (input == null) return null
        for (section in sections) {
            if (serverNodeId !in section.nodeIds) continue
            section.fields.firstOrNull { !it.promoted && it.key.name == input }?.let { return it }
        }
        for (section in sections) {
            for (field in section.fields) {
                if (field.wiredTo.isNotEmpty() && section.nodeIds.any { own ->
                        val beside = own.substringBeforeLast(':', "").let { if (it.isEmpty()) "" else "$it:" }
                        field.wiredTo.any { input in it.names && beside + it.path.single() == serverNodeId }
                    }) return field
                if (field.feeds.isEmpty()) continue
                for (instance in section.nodeIds) {
                    if (field.feeds.any { input in it.names && "$instance:${it.path.joinToString(":")}" == serverNodeId }) return field
                }
            }
        }
        return null
    }

    companion object {
        fun build(workflow: Workflow, definitions: NodeDefinitions): WorkflowForm = Builder(workflow, definitions).run()

        internal const val CONTROL = "control_after_generate"
        private const val CONTROL_FILTER = "control_filter_list"
        private const val MAX_DEPTH = 32
    }

    private class Builder(val workflow: Workflow, val definitions: NodeDefinitions) {
        private class Section(val title: String, val fields: List<FormField>) {
            val nodeIds = ArrayList<String>()
        }

        private val sections = LinkedHashMap<String, Section>()
        private val nodes = LinkedHashMap<ValueKey, FormNode>()
        private val batchNodes = LinkedHashSet<ValueKey>()

        fun run(): WorkflowForm {
            walk(workflow.root, null, emptyList(), emptyList(), emptyList(), emptySet())
            return WorkflowForm(
                sections.values.filter { it.fields.isNotEmpty() }.map { FormSection(it.title, it.nodeIds, it.fields) },
                nodes.values.toList(),
            ).also { it.imageBatchNodes += batchNodes }
        }

        private fun walk(graph: Graph, graphId: String?, path: List<String>, names: List<String>, chain: List<ValueKey>, enclosing: Set<String>) {
            if (path.size > MAX_DEPTH) return
            for (node in graph.nodes) {
                val serverId = (path + node.id).joinToString(":")
                val subgraph = workflow.subgraphs[node.type]
                val key = ValueKey.mode(graphId, node.id)
                if (subgraph != null) {
                    if (subgraph.id in enclosing) continue // PromptBuilder refuses this workflow anyway
                    val title = node.title ?: subgraph.name
                    val formNode = record(key, node, title, names + title, serverId, chain + key, null, isSubgraph = true)
                    if (path.isEmpty() && !isActive(node)) continue
                    add(graphId, node, serverId, names + title) { promotedFields(node, graphId, subgraph, formNode) }
                    walk(subgraph.graph, subgraph.id, path + node.id, names + title, chain + key, enclosing + subgraph.id)
                    continue
                }
                if (node.type == KnownNodes.PRIMITIVE) {
                    val title = node.title ?: "Primitive"
                    add(graphId, node, serverId, names + title) {
                        listOfNotNull(primitiveField(graph, node, graphId, FormNode(key, node.type, title, names + title, serverId, node.mode, false, chain + key, null)))
                    }
                    continue
                }
                if (node.type in KnownNodes.FRONTEND_ONLY) continue
                val definition = definitions[node.type] ?: continue
                val title = node.title ?: definition.defaultTitle
                val formNode = record(key, node, title, names + title, serverId, chain + key, definition, isSubgraph = false)
                if (!isActive(node)) continue
                if (node.type == AfterQueue.IMAGE_BATCH_NODE) batchNodes += ValueKey(graphId, node.id, AfterQueue.IMAGE_QUEUE, ValueKey.Kind.PROPERTY)
                add(graphId, node, serverId, names + title) { widgetFields(node, graphId, definition, formNode) }
            }
        }

        private fun record(
            key: ValueKey,
            node: GraphNode,
            title: String,
            titles: List<String>,
            serverId: String,
            chain: List<ValueKey>,
            definition: NodeDefinition?,
            isSubgraph: Boolean,
        ): FormNode = nodes.getOrPut(key) { FormNode(key, node.type, title, titles, serverId, node.mode, isSubgraph, chain, definition) }

        private fun add(graphId: String?, node: GraphNode, serverId: String, titles: List<String>, fields: () -> List<FormField>) {
            val section = sections.getOrPut("$graphId|${node.id}") { Section(titles.joinToString(" › "), fields()) }
            section.nodeIds += serverId
        }

        private fun isActive(node: GraphNode) = node.mode != NodeMode.NEVER && node.mode != NodeMode.BYPASS

        private fun widgetFields(node: GraphNode, graphId: String?, definition: NodeDefinition, formNode: FormNode): List<FormField> {
            // Old files without named values are rare; their fields are not offered until saved again.
            val named = node.namedWidgetValues ?: return emptyList()
            val names = named.keys.toList()
            val fields = ArrayList<FormField>()
            for ((index, name) in names.withIndex()) {
                if (name == CONTROL || name == CONTROL_FILTER) continue
                val spec = definition.widget(name) { named[it] } ?: continue
                if (isLinked(node, name) || KnownNodes.isDisplayOnly(node.type, name)) continue
                // The control widget is saved right after the widget it drives.
                val control = if (names.getOrNull(index + 1) == CONTROL) ValueKey(graphId, node.id, CONTROL) else null
                fields += FormField(ValueKey(graphId, node.id, name), name, kindOf(spec), spec, named.getValue(name), control, node = formNode, targetType = node.type)
            }
            return fields
        }

        /**
         * The value of a legacy primitive node, which [PromptBuilder] sends in place of the widgets it
         * is wired to. It is shown as the first of those that is sent, whose definition gives its
         * limits, as on the desktop. The primitive's own mode does not matter there either.
         */
        private fun primitiveField(graph: Graph, node: GraphNode, graphId: String?, formNode: FormNode): FormField? {
            val named = node.namedWidgetValues ?: return null
            val value = named["value"] ?: return null
            val wiredTo = ArrayList<Feed>()
            var shown: Triple<GraphNode, String, InputSpec>? = null
            for (link in graph.linksFrom(node.id)) {
                val target = graph.node(link.targetId)?.takeIf(::isActive) ?: continue
                val slot = target.inputs.firstOrNull { it.linkId == link.id } ?: continue
                val name = slot.widgetName ?: slot.name
                val spec = definitions[target.type]?.widget(name) { target.namedWidgetValues?.get(it) } ?: continue
                // The image batch node keeps its images in its own list, not in this value.
                if (target.type == AfterQueue.IMAGE_BATCH_NODE || KnownNodes.isDisplayOnly(target.type, name)) continue
                wiredTo += Feed(listOf(target.id), setOf(slot.name, name))
                if (shown == null) shown = Triple(target, name, spec)
            }
            val (target, name, spec) = shown ?: return null
            val control = if (CONTROL in named) ValueKey(graphId, node.id, CONTROL) else null
            return FormField(ValueKey(graphId, node.id, "value"), name, kindOf(spec), spec, value, control, node = formNode, targetType = target.type, wiredTo = wiredTo)
        }

        private fun isLinked(node: GraphNode, widget: String): Boolean =
            node.inputs.any { (it.name == widget || it.widgetName == widget) && it.linkId != null }

        /** The values typed on a subgraph instance for inputs that nothing is wired to. */
        private fun promotedFields(instance: GraphNode, graphId: String?, subgraph: SubgraphDefinition, formNode: FormNode): List<FormField> {
            val fields = ArrayList<FormField>()
            for ((index, port) in subgraph.inputs.withIndex()) {
                val slot = instance.input(port.name) ?: continue
                val widget = slot.widgetName ?: continue
                if (slot.linkId != null) continue
                val named = instance.namedWidgetValues?.get(widget)
                val value =
                    named
                        ?: instance.widgetValues?.getOrNull(instance.inputs.filter { it.widgetName != null }.indexOf(slot))
                        ?: continue
                // A value that is only in the positional list (an old file) can be shown but not
                // written back by name, so a change made on the phone would be shown and then not
                // sent. It is listed without a definition, which every control treats as read-only.
                val target = if (named == null) null else promotedTarget(subgraph, index, HashSet())
                val spec = target?.spec
                val feeds = ArrayList<Feed>().also { promotedFeeds(subgraph, index, emptyList(), it) }
                fields +=
                    FormField(
                        key = ValueKey(graphId, instance.id, widget),
                        name = slot.label ?: port.name,
                        kind = spec?.let(::kindOf) ?: FieldKind.READ_ONLY,
                        spec = spec,
                        savedValue = value,
                        control = target?.control,
                        promoted = true,
                        node = formNode,
                        targetType = target?.type,
                        feeds = feeds,
                    )
            }
            return fields
        }

        /** Every input that the subgraph's input number [port] is wired to, through nested instances. [path] is how to get to [subgraph] from the instance. */
        private fun promotedFeeds(subgraph: SubgraphDefinition, port: Int, path: List<String>, out: MutableList<Feed>) {
            if (path.size > MAX_DEPTH) return
            val graph = subgraph.graph
            for (link in graph.links.values) {
                if (link.originId != SubgraphDefinition.INPUT_NODE || link.originSlot != port) continue
                val node = graph.node(link.targetId) ?: continue
                val slot = node.inputs.firstOrNull { it.linkId == link.id } ?: node.inputs.getOrNull(link.targetSlot) ?: continue
                val nested = workflow.subgraphs[node.type]
                if (nested != null) {
                    val inner = nested.inputs.indexOfFirst { it.name == slot.name }
                    if (inner >= 0) promotedFeeds(nested, inner, path + node.id, out)
                    continue
                }
                out += Feed(path + node.id, setOfNotNull(slot.name, slot.widgetName))
            }
        }

        private class Target(val spec: InputSpec, val control: ValueKey?, val type: String)

        /** The widget inside a subgraph that the subgraph's input number [port] feeds, through nested instances. */
        private fun promotedTarget(subgraph: SubgraphDefinition, port: Int, visited: MutableSet<String>): Target? {
            if (!visited.add("${subgraph.id}:$port")) return null
            val graph = subgraph.graph
            for (link in graph.links.values) {
                if (link.originId != SubgraphDefinition.INPUT_NODE || link.originSlot != port) continue
                val node = graph.node(link.targetId) ?: continue
                val slot = node.inputs.firstOrNull { it.linkId == link.id } ?: node.inputs.getOrNull(link.targetSlot) ?: continue
                val nested = workflow.subgraphs[node.type]
                if (nested != null) {
                    val inner = nested.inputs.indexOfFirst { it.name == slot.name }
                    if (inner >= 0) promotedTarget(nested, inner, visited)?.let { return it }
                    continue
                }
                val definition = definitions[node.type] ?: continue
                val name = slot.widgetName ?: slot.name
                val named = node.namedWidgetValues
                val spec = definition.widget(name) { named?.get(it) } ?: continue
                val names = named?.keys?.toList().orEmpty()
                val hasControl = names.getOrNull(names.indexOf(name) + 1) == CONTROL && names.indexOf(name) >= 0
                return Target(spec, if (hasControl) ValueKey(subgraph.id, node.id, CONTROL) else null, node.type)
            }
            return null
        }

        private fun kindOf(spec: InputSpec): FieldKind =
            when (spec.type) {
                InputSpec.INT -> FieldKind.INT
                InputSpec.FLOAT -> FieldKind.FLOAT
                InputSpec.BOOLEAN -> FieldKind.BOOLEAN
                InputSpec.STRING -> if (spec.flag("multiline")) FieldKind.MULTILINE_TEXT else FieldKind.TEXT
                // An empty choice list (no files of that kind on the server) leaves nothing to pick.
                InputSpec.COMBO -> if (spec.choices.isNullOrEmpty()) FieldKind.READ_ONLY else FieldKind.COMBO
                // Changing a dynamic combo changes which inputs exist; that needs Phase 3's controls.
                else -> FieldKind.READ_ONLY
            }
    }
}

/** Reading and writing values in a workflow file without touching anything else in it. */
object WorkflowEditor {
    /** Whether the node [key] points at is in the file. */
    fun hasNode(workflow: Workflow, key: ValueKey): Boolean = node(workflow, key) != null

    internal fun node(workflow: Workflow, key: ValueKey): GraphNode? {
        val graph = if (key.graph == null) workflow.root else workflow.subgraphs[key.graph]?.graph ?: return null
        return graph.node(key.nodeId)
    }

    /** The value stored under [key], or null when the node or value is not in the file. */
    fun valueOf(workflow: Workflow, key: ValueKey): JsonElement? {
        val node = node(workflow, key) ?: return null
        return when (key.kind) {
            ValueKey.Kind.WIDGET -> node.namedWidgetValues?.get(key.name)
            ValueKey.Kind.PROPERTY -> node.properties[key.name]
            ValueKey.Kind.MODE -> JsonPrimitive(node.mode)
        }
    }

    /** JSON equality, except that numbers compare by value: `7` and `7.0` are the same seed. */
    fun sameValue(a: JsonElement?, b: JsonElement?): Boolean {
        if (a == b) return true
        if (a !is JsonPrimitive || b !is JsonPrimitive || a.isString || b.isString) return false
        val x = a.content.toBigDecimalOrNull() ?: return false
        val y = b.content.toBigDecimalOrNull() ?: return false
        return x.compareTo(y) == 0
    }

    /**
     * A copy of [source] with [values] written in. A widget value goes into `widgets_values_named`
     * and, when the positional list lines up with it (the desktop writes both in the same order),
     * into `widgets_values` too, so the desktop shows the same value if the file is opened there.
     * Keys whose node is not in the file are ignored.
     */
    fun apply(source: JsonObject, values: Map<ValueKey, JsonElement>): JsonObject {
        if (values.isEmpty()) return source
        val byGraph = values.entries.groupBy({ it.key.graph }, { it.key to it.value })
        var result = source
        byGraph[null]?.let { result = withNodes(result, it) }

        val definitions = result["definitions"] as? JsonObject ?: return result
        val subgraphs = definitions["subgraphs"] as? JsonArray ?: return result
        val changed =
            subgraphs.map { entry ->
                val subgraph = entry as? JsonObject ?: return@map entry
                val id = (subgraph["id"] as? JsonPrimitive)?.content
                byGraph[id]?.let { withNodes(subgraph, it) } ?: subgraph
            }
        return JsonObject(result + ("definitions" to JsonObject(definitions + ("subgraphs" to JsonArray(changed)))))
    }

    private fun withNodes(graph: JsonObject, values: List<Pair<ValueKey, JsonElement>>): JsonObject {
        val nodes = graph["nodes"] as? JsonArray ?: return graph
        val byNode = values.groupBy { it.first.nodeId }
        val changed =
            nodes.map { entry ->
                val node = entry as? JsonObject ?: return@map entry
                val id = (node["id"] as? JsonPrimitive)?.content
                byNode[id]?.let { withValues(node, it) } ?: node
            }
        return JsonObject(graph + ("nodes" to JsonArray(changed)))
    }

    private fun withValues(node: JsonObject, values: List<Pair<ValueKey, JsonElement>>): JsonObject {
        val fields = LinkedHashMap(node)
        val originalNamed = node["widgets_values_named"] as? JsonObject
        val named = originalNamed?.let { LinkedHashMap<String, JsonElement>(it) }
        val positional = (node["widgets_values"] as? JsonArray)?.toMutableList()
        val packObject = (node["widgets_values"] as? JsonObject)?.let { LinkedHashMap<String, JsonElement>(it) }
        var properties = (node["properties"] as? JsonObject)?.let { LinkedHashMap<String, JsonElement>(it) }
        val keys = originalNamed?.keys?.toList()
        val aligned = keys != null && positional != null && keys.size == positional.size

        for ((key, value) in values) {
            when (key.kind) {
                ValueKey.Kind.PROPERTY -> {
                    if (properties == null) properties = LinkedHashMap()
                    properties[key.name] = value
                }
                ValueKey.Kind.MODE -> fields["mode"] = value
                ValueKey.Kind.WIDGET -> {
                    when {
                        named != null -> {
                            named[key.name] = value
                            val index = keys!!.indexOf(key.name)
                            if (aligned && index >= 0) positional!![index] = value
                        }
                        packObject != null -> packObject[key.name] = value
                    }
                }
            }
        }
        named?.let { fields["widgets_values_named"] = JsonObject(it) }
        positional?.let { fields["widgets_values"] = JsonArray(it) }
        packObject?.let { fields["widgets_values"] = JsonObject(it) }
        properties?.let { fields["properties"] = JsonObject(it) }
        return JsonObject(fields)
    }
}
