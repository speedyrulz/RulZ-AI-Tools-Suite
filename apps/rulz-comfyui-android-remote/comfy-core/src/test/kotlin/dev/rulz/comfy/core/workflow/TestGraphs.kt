package dev.rulz.comfy.core.workflow

import kotlin.test.fail
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

// Small builders so each test can state its graph in a few lines. They produce the same JSON shapes
// the desktop saves and go through the real parsers.

internal fun json(value: Any?): JsonElement =
    when (value) {
        null -> JsonNull
        is JsonElement -> value
        is String -> JsonPrimitive(value)
        is Number -> JsonPrimitive(value)
        is Boolean -> JsonPrimitive(value)
        is Map<*, *> -> JsonObject(value.entries.associate { it.key.toString() to json(it.value) })
        is Iterable<*> -> JsonArray(value.map(::json))
        else -> error("Cannot turn ${value::class} into JSON")
    }

/** A plain input socket. */
internal fun socket(name: String, type: String, link: Int? = null): Map<String, Any?> =
    mapOf("name" to name, "type" to type, "link" to link)

/** The input socket that belongs to a widget. */
internal fun widgetSocket(name: String, type: String, link: Int? = null): Map<String, Any?> =
    mapOf("name" to name, "type" to type, "widget" to mapOf("name" to name), "link" to link)

internal fun output(name: String, type: String): Map<String, Any?> = mapOf("name" to name, "type" to type)

internal class GraphBuilder(private val insideSubgraph: Boolean = false) {
    private class LinkRow(val id: Int, val from: Int, val fromSlot: Int, val to: Int, val toSlot: Int, val type: String)

    private val nodes = ArrayList<Any?>()
    private val links = ArrayList<LinkRow>()
    private val subgraphs = ArrayList<Any?>()

    /** [widgets] become `widgets_values_named`; [positional] writes only the old list form. */
    fun node(
        id: Int,
        type: String,
        inputs: List<Map<String, Any?>> = emptyList(),
        outputs: List<Map<String, Any?>> = emptyList(),
        widgets: Map<String, Any?>? = null,
        positional: List<Any?>? = null,
        mode: Int = NodeMode.ALWAYS,
        title: String? = null,
        properties: Map<String, Any?> = emptyMap(),
        pos: List<Number>? = null,
    ) {
        val node = LinkedHashMap<String, Any?>()
        if (pos != null) node["pos"] = pos
        node["id"] = id
        node["type"] = type
        node["mode"] = mode
        if (title != null) node["title"] = title
        node["inputs"] = inputs
        node["outputs"] = outputs
        node["properties"] = properties
        if (widgets != null) {
            node["widgets_values"] = widgets.values.toList()
            node["widgets_values_named"] = widgets
        }
        if (positional != null) node["widgets_values"] = positional
        nodes += node
    }

    fun link(id: Int, from: Int, fromSlot: Int, to: Int, toSlot: Int, type: String) {
        links += LinkRow(id, from, fromSlot, to, toSlot, type)
    }

    /** Declares a subgraph. Inside it, link from node -10 for its inputs and to node -20 for its outputs. */
    fun subgraph(
        id: String,
        inputs: List<Pair<String, String>> = emptyList(),
        outputs: List<Pair<String, String>> = emptyList(),
        build: GraphBuilder.() -> Unit,
    ) {
        val inner = GraphBuilder(insideSubgraph = true).apply(build)
        subgraphs +=
            mapOf(
                "id" to id,
                "name" to id,
                "inputs" to inputs.mapIndexed { slot, (name, type) ->
                    mapOf("name" to name, "type" to type, "linkIds" to inner.links.filter { it.from == -10 && it.fromSlot == slot }.map { it.id })
                },
                "outputs" to outputs.mapIndexed { slot, (name, type) ->
                    mapOf("name" to name, "type" to type, "linkIds" to inner.links.filter { it.to == -20 && it.toSlot == slot }.map { it.id })
                },
                "nodes" to inner.nodes,
                "links" to inner.linkJson(),
            )
    }

    /** The root saves links as rows; subgraphs save them as objects. */
    private fun linkJson(): List<Any?> =
        links.map {
            if (insideSubgraph) {
                mapOf("id" to it.id, "origin_id" to it.from, "origin_slot" to it.fromSlot, "target_id" to it.to, "target_slot" to it.toSlot, "type" to it.type)
            } else {
                listOf(it.id, it.from, it.fromSlot, it.to, it.toSlot, it.type)
            }
        }

    fun build(): Workflow =
        Workflow.parse(
            json(mapOf("nodes" to nodes, "links" to linkJson(), "definitions" to mapOf("subgraphs" to subgraphs), "version" to 0.4)) as JsonObject,
        )
}

internal fun workflow(build: GraphBuilder.() -> Unit): Workflow = GraphBuilder().apply(build).build()

/** An input spec as `/object_info` gives it: `[type, options]`. */
internal fun spec(type: String, vararg options: Pair<String, Any?>): List<Any?> = listOf(type, options.toMap())

/** A legacy combo: `[[choices], options]`. */
internal fun combo(vararg choices: String): List<Any?> = listOf(choices.toList(), emptyMap<String, Any?>())

internal class DefinitionsBuilder {
    val classes = LinkedHashMap<String, Any?>()

    fun node(
        name: String,
        required: List<Pair<String, List<Any?>>> = emptyList(),
        optional: List<Pair<String, List<Any?>>> = emptyList(),
        displayName: String? = name,
        category: String = "",
        outputs: List<String> = emptyList(),
    ) {
        classes[name] =
            mapOf(
                "name" to name,
                "display_name" to displayName,
                "input" to mapOf("required" to required.toMap(), "optional" to optional.toMap()),
                "input_order" to mapOf("required" to required.map { it.first }, "optional" to optional.map { it.first }),
                "output_node" to false,
                "category" to category,
                "output" to outputs,
            )
    }
}

internal fun definitions(build: DefinitionsBuilder.() -> Unit): NodeDefinitions =
    NodeDefinitions.parse(json(DefinitionsBuilder().apply(build).classes) as JsonObject)

internal fun ConversionResult.promptOrFail(): JsonObject =
    when (this) {
        is ConversionResult.Success -> prompt
        is ConversionResult.Refused -> fail("Expected a prompt, but the conversion was refused:\n" + problems.joinToString("\n"))
    }

internal fun ConversionResult.problemsOrFail(): List<ConversionIssue> =
    when (this) {
        is ConversionResult.Refused -> problems
        is ConversionResult.Success -> fail("Expected a refusal, but got a prompt: $prompt")
    }

internal fun JsonObject.inputsOf(nodeId: String): JsonObject =
    ((this[nodeId] ?: fail("Node $nodeId is not in the prompt; it has ${keys}")) as JsonObject).getValue("inputs") as JsonObject

/** A connection as it appears in a prompt: `["<node id>", <output slot>]`. */
internal fun from(nodeId: String, slot: Int): JsonElement = json(listOf(nodeId, slot))
