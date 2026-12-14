package dev.rulz.comfy.core.workflow

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/** The `mode` numbers litegraph stores on a node. */
object NodeMode {
    const val ALWAYS = 0

    /** Muted: the node does not run and gives nothing to the nodes after it. */
    const val NEVER = 2

    /** Bypassed: the node does not run and its inputs are passed straight to the nodes after it. */
    const val BYPASS = 4
}

/** An input socket on a node, as saved. A socket that belongs to a widget carries [widgetName]. */
class InputSlot(
    val name: String,
    val type: String,
    val linkId: String?,
    val widgetName: String?,
    val label: String?,
)

class OutputSlot(val name: String, val type: String)

class GraphLink(
    val id: String,
    val originId: String,
    val originSlot: Int,
    val targetId: String,
    val targetSlot: Int,
    val type: String,
)

class GraphNode(
    val id: String,
    /** A node class name such as `KSampler`, or the id of a subgraph definition. */
    val type: String,
    val mode: Int,
    /** Only present when the user renamed the node. */
    val title: String?,
    val inputs: List<InputSlot>,
    val outputs: List<OutputSlot>,
    /** Widget values in widget order. Old files have only this form. */
    val widgetValues: JsonArray?,
    /** Widget values by widget name, written by current frontends. */
    val namedWidgetValues: JsonObject?,
    val properties: JsonObject,
    /** Canvas position of the node's top-left corner, when saved. */
    val pos: CanvasPoint? = null,
) {
    fun input(name: String): InputSlot? = inputs.lastOrNull { it.name == name }
}

class CanvasPoint(val x: Double, val y: Double)

/** A titled box drawn on the canvas around some nodes. */
class GraphGroup(val title: String, val x: Double, val y: Double, val width: Double, val height: Double) {
    fun contains(point: CanvasPoint): Boolean = point.x >= x && point.y >= y && point.x <= x + width && point.y <= y + height
}

class Graph(val nodes: List<GraphNode>, val links: Map<String, GraphLink>, val groups: List<GraphGroup> = emptyList()) {
    private val byId = nodes.associateBy { it.id }

    fun node(id: String): GraphNode? = byId[id]

    /** Links that leave [nodeId], in link order. */
    fun linksFrom(nodeId: String): List<GraphLink> = outgoing[nodeId].orEmpty()

    private val outgoing: Map<String, List<GraphLink>> by lazy { links.values.groupBy { it.originId } }
}

/** One input or output of a subgraph, as seen from outside it. */
class SubgraphPort(val name: String, val type: String, val linkIds: List<String>)

class SubgraphDefinition(
    val id: String,
    val name: String,
    val inputs: List<SubgraphPort>,
    val outputs: List<SubgraphPort>,
    val graph: Graph,
) {
    companion object {
        /** Node id that interior links use for "comes from a subgraph input". */
        const val INPUT_NODE = "-10"

        /** Node id that interior links use for "goes to a subgraph output". */
        const val OUTPUT_NODE = "-20"
    }
}

class WorkflowFormatException(message: String) : IllegalArgumentException(message)

/**
 * A workflow in ComfyUI's graph format: what the desktop saves under `userdata/workflows` and what
 * it embeds in generated images. This is not the API format that `POST /prompt` takes;
 * [PromptBuilder] produces that.
 */
class Workflow(
    val root: Graph,
    val subgraphs: Map<String, SubgraphDefinition>,
    /** The file as parsed, for sending back as `extra_pnginfo.workflow`. */
    val source: JsonObject,
) {
    /** Every graph in the file: the root, then each subgraph definition. */
    val graphs: List<Graph> get() = listOf(root) + subgraphs.values.map { it.graph }

    /**
     * Widgets the author pinned for App Mode (`extra.linearData.inputs`), as `(node id, widget name)`.
     * The node id is the server id, `7:2` for a node inside subgraph instance 7.
     */
    val appModePins: List<Pair<String, String>> by lazy {
        val inputs = ((source["extra"] as? JsonObject)?.get("linearData") as? JsonObject)?.get("inputs") as? JsonArray
        inputs.orEmpty().mapNotNull { entry ->
            val row = entry as? JsonArray ?: return@mapNotNull null
            val node = scalar(row.getOrNull(0)) ?: return@mapNotNull null
            val widget = scalar(row.getOrNull(1)) ?: return@mapNotNull null
            node to widget
        }
    }

    /** Node class names used anywhere in the file. These are the definitions a converter needs. */
    fun nodeTypes(): Set<String> =
        graphs.flatMap { graph -> graph.nodes.map { it.type } }.filterNot { it in subgraphs }.toSortedSet()

    companion object {
        /** ComfyUI's Python side can write `NaN` and `Infinity`, which strict JSON forbids. */
        private val json = Json { isLenient = true }

        fun parse(text: String): Workflow {
            val element =
                try {
                    json.parseToJsonElement(text)
                } catch (e: IllegalArgumentException) {
                    throw WorkflowFormatException("Not valid JSON: ${e.message}")
                }
            return parse(element as? JsonObject ?: throw WorkflowFormatException("A workflow must be a JSON object."))
        }

        fun parse(source: JsonObject): Workflow {
            if (source["nodes"] !is JsonArray) {
                throw WorkflowFormatException(
                    "This is not a graph-format workflow (it has no \"nodes\" list). " +
                        "It may already be in API format.",
                )
            }
            val definitions = (source["definitions"] as? JsonObject)?.get("subgraphs") as? JsonArray
            val subgraphs = LinkedHashMap<String, SubgraphDefinition>()
            for (entry in definitions.orEmpty()) {
                val definition = parseSubgraph(entry as? JsonObject ?: continue)
                subgraphs[definition.id] = definition
            }
            return Workflow(parseGraph(source), subgraphs, source)
        }

        private fun parseSubgraph(json: JsonObject): SubgraphDefinition =
            SubgraphDefinition(
                id = json.string("id") ?: throw WorkflowFormatException("A subgraph definition has no id."),
                name = json.string("name").orEmpty(),
                inputs = json.objects("inputs").map(::parsePort),
                outputs = json.objects("outputs").map(::parsePort),
                graph = parseGraph(json),
            )

        private fun parsePort(json: JsonObject): SubgraphPort =
            SubgraphPort(
                name = json.string("name").orEmpty(),
                type = slotType(json["type"]),
                linkIds = (json["linkIds"] as? JsonArray).orEmpty().mapNotNull(::scalar),
            )

        private fun parseGraph(json: JsonObject): Graph {
            val links = LinkedHashMap<String, GraphLink>()
            for (entry in (json["links"] as? JsonArray).orEmpty()) {
                val link = parseLink(entry) ?: continue
                links[link.id] = link
            }
            val groups =
                json.objects("groups").mapNotNull { group ->
                    val box = (group["bounding"] as? JsonArray)?.mapNotNull { scalar(it)?.toDoubleOrNull() }
                    if (box == null || box.size < 4) null
                    else GraphGroup(group.string("title").orEmpty(), box[0], box[1], box[2], box[3])
                }
            return Graph(json.objects("nodes").map(::parseNode), links, groups)
        }

        /** Links are `[id, origin, originSlot, target, targetSlot, type]` at the root, objects in subgraphs. */
        private fun parseLink(json: JsonElement): GraphLink? {
            val fields: List<JsonElement?> =
                when (json) {
                    is JsonArray -> List(6) { json.getOrNull(it) }
                    is JsonObject ->
                        listOf("id", "origin_id", "origin_slot", "target_id", "target_slot", "type").map { json[it] }
                    else -> return null
                }
            return GraphLink(
                id = scalar(fields[0]) ?: return null,
                originId = scalar(fields[1]) ?: return null,
                originSlot = scalar(fields[2])?.toIntOrNull() ?: return null,
                targetId = scalar(fields[3]) ?: return null,
                targetSlot = scalar(fields[4])?.toIntOrNull() ?: return null,
                type = slotType(fields[5]),
            )
        }

        private fun parseNode(json: JsonObject): GraphNode {
            val values = json["widgets_values"]
            return GraphNode(
                id = scalar(json["id"]) ?: throw WorkflowFormatException("A node has no id."),
                type = json.string("type").orEmpty(),
                mode = scalar(json["mode"])?.toIntOrNull() ?: NodeMode.ALWAYS,
                title = json.string("title"),
                inputs =
                    json.objects("inputs").map { slot ->
                        InputSlot(
                            name = slot.string("name").orEmpty(),
                            type = slotType(slot["type"]),
                            linkId = scalar(slot["link"]),
                            widgetName = (slot["widget"] as? JsonObject)?.string("name"),
                            label = slot.string("label"),
                        )
                    },
                outputs = json.objects("outputs").map { OutputSlot(it.string("name").orEmpty(), slotType(it["type"])) },
                widgetValues = values as? JsonArray,
                // A few node packs save their values as an object in the positional field instead.
                namedWidgetValues = json["widgets_values_named"] as? JsonObject ?: values as? JsonObject,
                properties = json["properties"] as? JsonObject ?: JsonObject(emptyMap()),
                pos = parsePoint(json["pos"]),
            )
        }

        /** `[x, y]` in current files, `{"0": x, "1": y}` in some old ones. */
        private fun parsePoint(json: JsonElement?): CanvasPoint? {
            val values =
                when (json) {
                    is JsonArray -> json.take(2).map { scalar(it)?.toDoubleOrNull() }
                    is JsonObject -> listOf(scalar(json["0"])?.toDoubleOrNull(), scalar(json["1"])?.toDoubleOrNull())
                    else -> return null
                }
            val x = values.getOrNull(0) ?: return null
            val y = values.getOrNull(1) ?: return null
            return CanvasPoint(x, y)
        }

        /** Ids and slot numbers are numbers in most files and strings in some; treat both as text. */
        internal fun scalar(json: JsonElement?): String? =
            if (json is JsonPrimitive && json !is JsonNull) json.content else null

        /** Slot types are strings, but litegraph also allows numbers and (in old files) option lists. */
        private fun slotType(json: JsonElement?): String =
            when (json) {
                is JsonArray -> json.mapNotNull(::scalar).joinToString(",")
                else -> scalar(json).orEmpty()
            }

        private fun JsonObject.string(key: String): String? =
            (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.content

        private fun JsonObject.objects(key: String): List<JsonObject> =
            (this[key] as? JsonArray).orEmpty().filterIsInstance<JsonObject>()
    }
}
