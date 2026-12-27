package dev.rulz.comfy.core.workflow

import dev.rulz.comfy.core.workflow.ConversionIssue.Kind
import java.time.LocalDateTime
import kotlin.random.Random
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/** The two things about a conversion that are not in the workflow: chance and the clock. */
class PromptOptions(
    /** Picks the option for `{a|b|c}` dynamic prompts. */
    val random: Random = Random.Default,
    /** Local time for `%date:...%` in file name prefixes. */
    val now: () -> LocalDateTime = LocalDateTime::now,
)

/**
 * Turns a graph-format workflow into the API prompt the server runs, the way the desktop frontend
 * does when you press Queue (frontend 1.58.5 `graphToPrompt`).
 *
 * In short: every active node becomes one entry holding its widget values and, for each connected
 * input, the id and output slot of the node that feeds it. Getting there means flattening subgraph
 * instances (inner node 2 of instance 7 becomes `7:2`), passing links through bypassed nodes and
 * reroutes, dropping links from muted nodes, and using the value typed on a subgraph instance for
 * inputs it exposes.
 *
 * The converter does not guess. When it meets something it has no verified rule for, the result is
 * [ConversionResult.Refused] with the node and the reason.
 */
class PromptBuilder(
    private val definitions: NodeDefinitions,
    private val options: PromptOptions = PromptOptions(),
) {
    fun build(workflow: Workflow): ConversionResult = Conversion(workflow).run()

    /** Raised while following one input's links; the input is skipped and the issue recorded. */
    private class Refusal(val issue: ConversionIssue) : Exception()

    /** One graph being walked: the root, or the inside of one particular subgraph instance. */
    private class Scope(
        val graph: Graph,
        /** Ids of the subgraph instances entered to get here, outermost first. */
        val path: List<String>,
        val definition: SubgraphDefinition?,
        val instance: Node?,
    )

    /** An input as it exists on the live node in the desktop, which is not always how it was saved. */
    private class LiveInput(val index: Int, val name: String, val type: String, val linkId: String?)

    /** Where an input gets its data from once every bypass, reroute and subgraph border is resolved. */
    private sealed interface Source {
        class Output(val nodeId: String, val slot: Int) : Source

        class Value(val value: JsonElement) : Source
    }

    private class Node(val saved: GraphNode, val scope: Scope, val subgraph: SubgraphDefinition?, val definition: NodeDefinition?) {
        /** The id the server knows the node by. */
        val id: String = (scope.path + saved.id).joinToString(":")
        val isFrontendOnly: Boolean get() = subgraph != null || saved.type in KnownNodes.FRONTEND_ONLY
        val isActive: Boolean get() = saved.mode != NodeMode.NEVER && saved.mode != NodeMode.BYPASS
        val title: String get() = saved.title ?: definition?.defaultTitle ?: saved.type
        lateinit var inputs: List<LiveInput>

        fun describe(): String = "Node $id (${if (subgraph != null) "subgraph \"${subgraph.name}\"" else title})"
    }

    private inner class Conversion(private val workflow: Workflow) {
        private val nodes = LinkedHashMap<String, Node>()
        private val issues = ArrayList<ConversionIssue>()

        fun run(): ConversionResult {
            val root = Scope(workflow.root, emptyList(), null, null)
            for (saved in workflow.root.nodes) {
                val node = register(saved, root)
                // A muted or bypassed instance at the top level is not opened at all. Nested instances
                // are always opened; that asymmetry is the frontend's, and it is kept on purpose.
                if (node.isActive) expand(node, emptySet())
            }

            val prompt = LinkedHashMap<String, JsonObject>()
            for (node in nodes.values) {
                if (node.isFrontendOnly || !node.isActive) continue
                prompt[node.id] = emit(node) ?: continue
            }
            dropLinksToMissingNodes(prompt)

            val (problems, warnings) = issues.distinct().partition { it.kind.blocking }
            return if (problems.isEmpty()) ConversionResult.Success(inJavaScriptKeyOrder(prompt), warnings)
            else ConversionResult.Refused(problems, warnings)
        }

        private fun register(saved: GraphNode, scope: Scope): Node {
            val subgraph = workflow.subgraphs[saved.type]
            val node = Node(saved, scope, subgraph, if (subgraph == null) definitions[saved.type] else null)
            node.inputs = liveInputs(node)
            nodes[node.id] = node
            return node
        }

        private fun expand(instance: Node, enclosing: Set<String>) {
            val definition = instance.subgraph ?: return
            if (definition.id in enclosing) {
                report(Kind.CIRCULAR_REFERENCE, instance, "${instance.describe()} contains itself.")
                return
            }
            val proxies = instance.saved.properties["proxyWidgets"]
            if (proxies is JsonArray && proxies.isNotEmpty()) {
                report(
                    Kind.UNSUPPORTED,
                    instance,
                    "${instance.describe()} exposes inner widgets in the old \"proxyWidgets\" form. " +
                        "Open and save the workflow on the desktop to convert it to the current form.",
                )
            }
            val scope = Scope(definition.graph, instance.scope.path + instance.saved.id, definition, instance)
            for (saved in definition.graph.nodes) expand(register(saved, scope), enclosing + definition.id)
        }

        // region Inputs as the live node has them

        /**
         * The desktop rebuilds a node's inputs from its class definition when it loads a workflow:
         * plain sockets first, then the sockets of widgets, both in definition order, then whatever
         * else was saved. The order matters only for bypassed nodes, where "the input opposite this
         * output" is a position. Rebuilding it here also restores inputs that the frontend strips
         * from the copy of the workflow it embeds in images and history.
         */
        private fun liveInputs(node: Node): List<LiveInput> {
            val saved = node.saved.inputs
            val subgraph = node.subgraph
            val definition = node.definition
            val inputs: List<Triple<String, String, String?>> =
                when {
                    // An instance has exactly the inputs its definition declares, matched by name.
                    subgraph != null -> subgraph.inputs.map { Triple(it.name, it.type, node.saved.input(it.name)?.linkId) }
                    definition != null -> {
                        // Autogrow and match-type inputs make their own sockets; they count as "whatever else".
                        val declared = definition.inputs.filter { !it.isDynamic || it.type == InputSpec.DYNAMIC_COMBO }
                        val (widgets, sockets) =
                            declared.partition { it.isCoreWidget || node.saved.input(it.name)?.widgetName != null }
                        val ordered = sockets + widgets
                        val names = ordered.mapTo(HashSet()) { it.name }
                        ordered.map { Triple(it.name, it.type, node.saved.input(it.name)?.linkId) } +
                            saved.filter { it.name !in names }.map { Triple(it.name, it.type, it.linkId) }
                    }
                    else -> saved.map { Triple(it.name, it.type, it.linkId) }
                }
            return inputs.mapIndexed { index, (name, type, linkId) -> LiveInput(index, name, type, linkId) }
        }

        // endregion
        // region Following links

        private fun resolveInput(node: Node, input: LiveInput, visited: MutableSet<String>, wantedType: String?): Source? {
            val scope = node.scope
            guard(visited, "${scope.definition?.id}:${node.saved.id}[I]${input.index}", node)
            val linkId = input.linkId ?: return null
            val link =
                scope.graph.links[linkId]
                    ?: refuse(Kind.BROKEN_LINK, node, "${node.describe()}: input \"${input.name}\" uses link $linkId, which is not in the file.")
            if (link.targetId != node.saved.id) {
                refuse(Kind.BROKEN_LINK, node, "${node.describe()}: input \"${input.name}\" uses link $linkId, which belongs to node ${link.targetId}.")
            }

            // The link comes from the subgraph's input node: continue outside, on the instance.
            val instance = scope.instance
            if (instance != null && link.originId == SubgraphDefinition.INPUT_NODE) {
                val port =
                    scope.definition?.inputs?.getOrNull(link.originSlot)
                        ?: refuse(Kind.BROKEN_LINK, node, "${node.describe()}: input \"${input.name}\" uses subgraph input ${link.originSlot}, which does not exist.")
                val outer = instance.inputs.first { it.name == port.name }
                if (outer.linkId == null) return promotedValue(instance, port)
                return resolveInput(instance, outer, visited, null)
            }

            val origin =
                scope.graph.node(link.originId)?.let { nodes[(scope.path + it.id).joinToString(":")] }
                    ?: refuse(Kind.BROKEN_LINK, node, "${node.describe()}: input \"${input.name}\" is linked to node ${link.originId}, which is not in the file.")
            return resolveOutput(origin, link.originSlot, wantedType ?: input.type, visited)
        }

        /**
         * The value typed on a subgraph instance for an input nobody is wired to. Null when the
         * instance has no widget for that input; the inner node then keeps its own value.
         */
        private fun promotedValue(instance: Node, port: SubgraphPort): Source? {
            val saved = instance.saved
            val slot = saved.input(port.name)
            val named = saved.namedWidgetValues
            if (named != null) {
                // The embedded copy of a workflow leaves out unconnected widget inputs, so a missing
                // slot with a saved value is a widget too.
                val isWidget = slot?.widgetName != null || (slot == null && port.name in named)
                if (!isWidget) return null
                return named[slot?.widgetName ?: port.name]?.let { Source.Value(it) }
            }
            // Old files: values are in the order of the instance's widget inputs.
            if (slot?.widgetName == null) return null
            val position = saved.inputs.filter { it.widgetName != null }.indexOf(slot)
            return saved.widgetValues?.getOrNull(position)?.let { Source.Value(it) }
        }

        private fun resolveOutput(node: Node, slot: Int, wantedType: String, visited: MutableSet<String>): Source? {
            guard(visited, "${node.scope.definition?.id}:${node.saved.id}[O]$slot", node)
            if (node.saved.mode == NodeMode.NEVER) return null
            if (node.saved.mode == NodeMode.BYPASS) {
                val through = bypassInput(node, slot, wantedType) ?: return null
                return resolveInput(node, through, visited, null)
            }

            val subgraph = node.subgraph
            if (subgraph != null) {
                val port =
                    subgraph.outputs.getOrNull(slot)
                        ?: refuse(Kind.BROKEN_LINK, node, "${node.describe()} has no output $slot.")
                val inner =
                    port.linkIds.firstNotNullOfOrNull { subgraph.graph.links[it] }
                        ?: subgraph.graph.links.values.firstOrNull {
                            it.targetId == SubgraphDefinition.OUTPUT_NODE && it.targetSlot == slot
                        }
                        ?: return null
                if (inner.originId == SubgraphDefinition.INPUT_NODE) {
                    refuse(
                        Kind.UNSUPPORTED,
                        node,
                        "${node.describe()} wires its input straight to its output \"${port.name}\". " +
                            "The desktop cannot queue that either; put a node in between.",
                    )
                }
                val origin =
                    subgraph.graph.node(inner.originId)?.let { nodes["${node.id}:${it.id}"] }
                        ?: refuse(Kind.BROKEN_LINK, node, "${node.describe()}: output \"${port.name}\" comes from node ${inner.originId}, which is not in the subgraph.")
                return resolveOutput(origin, inner.originSlot, wantedType, visited)
            }

            if (node.saved.type in KnownNodes.FRONTEND_ONLY) {
                // A reroute hands on whatever arrives at the input with the same number.
                val through = node.inputs.getOrNull(slot)?.takeIf { it.linkId != null } ?: return null
                return resolveInput(node, through, visited, wantedType)
            }
            return Source.Output(node.id, slot)
        }

        /**
         * Which input of a bypassed node stands in for output [slot]. The input opposite the output is
         * preferred when its type fits; otherwise the first input of exactly the wanted type, then the
         * first compatible one. Returning an unconnected input is a real outcome: nothing is passed on.
         */
        private fun bypassInput(node: Node, slot: Int, wantedType: String): LiveInput? {
            val inputs = node.inputs
            val outputType =
                node.saved.outputs.getOrNull(slot)?.type
                    ?: node.subgraph?.outputs?.getOrNull(slot)?.type
                    ?: refuse(Kind.BROKEN_LINK, node, "${node.describe()} has no output $slot.")
            if (wantedType == "*" || wantedType.isEmpty()) return inputs.getOrNull(if (inputs.size > slot) slot else 0)

            val opposite = inputs.getOrNull(slot)
            if (opposite != null &&
                SlotTypes.isValidConnection(opposite.type, outputType) &&
                SlotTypes.isValidConnection(opposite.type, wantedType)
            ) {
                return opposite
            }
            return inputs.firstOrNull { it.type == wantedType }
                ?: inputs.firstOrNull {
                    SlotTypes.isValidConnection(it.type, outputType) && SlotTypes.isValidConnection(it.type, wantedType)
                }
        }

        private fun guard(visited: MutableSet<String>, key: String, node: Node) {
            if (!visited.add(key)) {
                refuse(Kind.CIRCULAR_REFERENCE, node, "${node.describe()} is part of a loop of links that leads back to itself.")
            }
        }

        // endregion
        // region Building one node's entry

        private fun emit(node: Node): JsonObject? {
            val type = node.saved.type
            val definition = node.definition
            if (definition == null) {
                report(
                    Kind.UNKNOWN_NODE_TYPE,
                    node,
                    if (type in definitions.broken) "${node.describe()} has type \"$type\", which the server could not describe: the node's own code failed. The ComfyUI console says why."
                    else "${node.describe()} has type \"$type\", which is not installed on the server and is not a node this app knows how to skip.",
                )
                return null
            }
            if (type in KnownNodes.NEEDS_DESKTOP) {
                report(Kind.NEEDS_DESKTOP, node, "${node.describe()} takes its input from the desktop interface when the job is queued, so it cannot be run from here.")
                return null
            }

            val inputs = LinkedHashMap<String, JsonElement>()
            // Widgets first, links second: a connected input replaces the widget value, and when the
            // link leads nowhere (a muted source, say) the widget value is what the desktop sends.
            addWidgetValues(node, definition, inputs)
            for (input in node.inputs) {
                val source =
                    try {
                        resolveInput(node, input, HashSet(), null)
                    } catch (refusal: Refusal) {
                        issues += refusal.issue
                        null
                    }
                when (source) {
                    null -> {}
                    is Source.Value -> inputs[input.name] = boxed(source.value)
                    is Source.Output -> inputs[input.name] = JsonArray(listOf(JsonPrimitive(source.nodeId), JsonPrimitive(source.slot)))
                }
            }

            val properties = node.saved.properties
            val meta = LinkedHashMap<String, JsonElement>()
            meta["title"] = JsonPrimitive(node.title)
            PackMetadata.cnrId(properties.text("cnr_id"))?.let { meta["cnr_id"] = JsonPrimitive(it) }
            PackMetadata.auxId(properties.text("aux_id"))?.let { meta["aux_id"] = JsonPrimitive(it) }
            PackMetadata.version(properties.text("ver"))?.let { meta["ver"] = JsonPrimitive(it) }

            return JsonObject(
                linkedMapOf("inputs" to JsonObject(inputs), "class_type" to JsonPrimitive(type), "_meta" to JsonObject(meta)),
            )
        }

        private fun addWidgetValues(node: Node, definition: NodeDefinition, inputs: MutableMap<String, JsonElement>) {
            val saved = node.saved
            val named = saved.namedWidgetValues ?: namedFromPositional(node, definition)
            val fromPrimitives = legacyPrimitiveValues(node)

            for ((name, savedValue) in named.orEmpty()) {
                val value = fromPrimitives[name] ?: savedValue
                val spec = definition.widget(name) { named?.get(it) }
                when {
                    spec != null -> inputs[name] = outgoing(node, spec, name, value)
                    isFrontendControl(saved, definition, name) || KnownNodes.isDisplayOnly(saved.type, name) -> {}
                    else -> {
                        // An extension's own widget. The frontend sends these unless the extension opts out.
                        inputs[name] = boxed(KnownNodes.outgoing(saved.type, name, value))
                        if (!KnownNodes.isSentAsSaved(saved.type, name)) {
                            report(
                                Kind.UNDECLARED_WIDGET,
                                node,
                                "${node.describe()}: widget \"$name\" is not an input the server declares for ${saved.type}. " +
                                    "It is sent as saved, which the server ignores unless the node reads extra inputs.",
                            )
                        }
                    }
                }
            }
            for ((name, value) in KnownNodes.unsavedValues(saved.type)) inputs.putIfAbsent(name, value)

            // A widget the class has but the file does not: the class gained an input after the save.
            for (spec in definition.inputs) {
                if (!spec.isCoreWidget || spec.type == InputSpec.DYNAMIC_COMBO || spec.name in inputs) continue
                val value = fromPrimitives[spec.name] ?: spec.widgetDefault() ?: continue
                inputs[spec.name] = outgoing(node, spec, spec.name, value)
                if (saved.input(spec.name)?.linkId == null) {
                    report(
                        Kind.DEFAULT_USED,
                        node,
                        "${node.describe()}: the workflow has no value for \"${spec.name}\", so the default ${JsonText.write(value)} is used. " +
                            "Saving the workflow on the desktop stores a value.",
                    )
                }
            }
        }

        /** Applies what the frontend does to a widget's value at queue time. */
        private fun outgoing(node: Node, spec: InputSpec, name: String, value: JsonElement): JsonElement {
            var result = value
            if (value is JsonPrimitive && value.isString) {
                if (name == "filename_prefix" && node.saved.type in KnownNodes.SAVE_NODES) {
                    result = JsonPrimitive(FrontendText.replacePlaceholders(value.content, options.now(), ::widgetText))
                } else if (spec.flag("dynamicPrompts")) {
                    result = JsonPrimitive(FrontendText.dynamicPrompt(value.content, options.random))
                }
            }
            if (spec.type == "CURVE" && result !is JsonNull) {
                return JsonObject(linkedMapOf("__type__" to JsonPrimitive("CURVE"), "__value__" to result))
            }
            return boxed(result)
        }

        /**
         * In a prompt a two-item list means "output N of node X", so a widget whose value is itself a
         * list is wrapped. The server unwraps it.
         */
        private fun boxed(value: JsonElement): JsonElement =
            if (value is JsonArray) JsonObject(mapOf("__value__" to value)) else value

        /** Widgets the stock frontend adds next to a declared one and never sends. */
        private fun isFrontendControl(saved: GraphNode, definition: NodeDefinition, name: String): Boolean {
            if (name == "control_after_generate" || name == "control_filter_list") return true
            if (saved.input(name)?.type?.endsWith("UPLOAD") == true) return true
            return name == "upload" && definition.inputs.any { spec -> spec.options.keys.any { it.endsWith("_upload") && spec.flag(it) } }
        }

        /**
         * Old files have widget values only as a list in widget order. That order can be rebuilt for
         * plain node classes; anything less certain is refused rather than guessed.
         */
        private fun namedFromPositional(node: Node, definition: NodeDefinition): JsonObject? {
            val values = node.saved.widgetValues?.takeIf { it.isNotEmpty() } ?: return null
            val names = ArrayList<String>()
            var certain = definition.inputs.none { it.isDynamic }
            for (spec in definition.inputs.filter { it.isCoreWidget }) {
                names += spec.name
                if (spec.flag("control_after_generate")) {
                    names += "control_after_generate"
                    if (spec.type == InputSpec.COMBO) certain = false // may or may not be followed by a filter box
                }
            }
            // Upload buttons were not saved by older frontends, so allow the list with and without them.
            val uploadAfter = definition.inputs.filter { spec -> spec.options.keys.any { it.endsWith("_upload") && spec.flag(it) } }
            val withUploads = names.flatMap { name -> if (uploadAfter.any { it.name == name }) listOf(name, "upload") else listOf(name) }
            val match = listOf(names, withUploads).firstOrNull { it.size == values.size }
            if (!certain || match == null) {
                report(
                    Kind.AMBIGUOUS_WIDGET_VALUES,
                    node,
                    "${node.describe()} was saved by an old version of ComfyUI, and its ${values.size} widget values cannot be matched to inputs with certainty. " +
                        "Open and save the workflow on the desktop once.",
                )
                return null
            }
            return JsonObject(match.zip(values).toMap())
        }

        /** Values pushed into this node's widgets by legacy primitive nodes wired to them. */
        private fun legacyPrimitiveValues(node: Node): Map<String, JsonElement> {
            val result = HashMap<String, JsonElement>()
            for (slot in node.saved.inputs) {
                val link = node.scope.graph.links[slot.linkId ?: continue] ?: continue
                val primitive = node.scope.graph.node(link.originId)?.takeIf { it.type == KnownNodes.PRIMITIVE } ?: continue
                var value = primitive.namedWidgetValues?.get("value") ?: primitive.widgetValues?.firstOrNull() ?: continue
                if (value is JsonPrimitive && value.isString && InputSpec.isTruthy(primitive.properties[KnownNodes.PRIMITIVE_REPLACE_PROPERTY])) {
                    value = JsonPrimitive(FrontendText.replacePlaceholders(value.content, options.now(), ::widgetText))
                }
                result[slot.widgetName ?: slot.name] = value
            }
            return result
        }

        /** Looks up `%Node.widget%`: by "Node name for S&R" first, then by title; the first node found wins. */
        private fun widgetText(nodeName: String, widget: String): String? {
            val all = workflow.graphs.flatMap { it.nodes }
            val node =
                all.firstOrNull { it.properties.text("Node name for S&R") == nodeName }
                    ?: all.firstOrNull { (it.title ?: definitions[it.type]?.defaultTitle ?: it.type) == nodeName }
                    ?: return null
            return when (val value = node.namedWidgetValues?.get(widget) ?: return null) {
                is JsonNull -> ""
                is JsonPrimitive -> value.content
                is JsonArray -> value.joinToString(",") { (it as? JsonPrimitive)?.content ?: "[object Object]" }
                is JsonObject -> "[object Object]"
            }
        }

        // endregion

        /** Inputs that point at a node that did not make it into the prompt are removed, as the frontend does. */
        private fun dropLinksToMissingNodes(prompt: MutableMap<String, JsonObject>) {
            for (id in prompt.keys.toList()) {
                val entry = prompt.getValue(id)
                val inputs = entry.getValue("inputs") as JsonObject
                // Widget values that are lists were boxed above, so a bare two-item list is always a link.
                val kept = inputs.filterValues { it !is JsonArray || it.size != 2 || prompt.containsKey((it[0] as? JsonPrimitive)?.content.orEmpty()) }
                if (kept.size != inputs.size) prompt[id] = JsonObject(entry + ("inputs" to JsonObject(kept)))
            }
        }

        /**
         * A JavaScript object lists whole-number keys first, in numeric order, then the rest in the
         * order they were added. The frontend's prompt is such an object, so top-level nodes come
         * before nodes inside subgraphs. The server does not depend on it; matching it keeps the two
         * prompts comparable line by line.
         */
        private fun inJavaScriptKeyOrder(prompt: Map<String, JsonObject>): JsonObject {
            val (numbers, others) = prompt.keys.partition { key -> ARRAY_INDEX.matches(key) && key.toLong() < 4294967295L }
            return JsonObject((numbers.sortedBy { it.toLong() } + others).associateWithTo(LinkedHashMap()) { prompt.getValue(it) })
        }

        private fun report(kind: Kind, node: Node, message: String) {
            issues += ConversionIssue(kind, node.id, node.saved.type, message)
        }

        private fun refuse(kind: Kind, node: Node, message: String): Nothing =
            throw Refusal(ConversionIssue(kind, node.id, node.saved.type, message))
    }

    private companion object {
        val ARRAY_INDEX = Regex("0|[1-9][0-9]{0,9}")

        fun JsonObject.text(key: String): String? = (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.content
    }
}
