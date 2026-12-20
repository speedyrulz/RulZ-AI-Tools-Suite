package dev.rulz.comfy.core.workflow

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonPrimitive

/**
 * "Reuse settings": the phone values that make a workflow run again the way a past job ran.
 *
 * Every job carries the graph it was queued from (`extra_pnginfo.workflow`), which is the workflow
 * file with that run's values in it. The server's file may have changed since, so nothing is copied
 * wholesale: for each value the run screen can set now, the past value is looked up by node id and
 * value name, and kept as a phone value where it differs from the file. The file itself, its wiring
 * and its nodes stay as they are on the server today.
 */
object PastRun {
    class Result(
        /** The complete set of phone values: with these on top of the server file, the run screen shows the past run. */
        val values: Map<ValueKey, JsonElement>,
        /** Values that differed in the past run but that the phone cannot set (dynamic combos), as "Node › value". */
        val notSettable: List<String>,
        /** Nodes of today's workflow that the past run did not have, or had as another class; they keep the file's values. */
        val newNodes: Int,
    )

    fun values(server: Workflow, past: Workflow, definitions: NodeDefinitions): Result {
        val values = LinkedHashMap<ValueKey, JsonElement>()
        val newNodes = HashSet<ValueKey>()

        fun sameNode(key: ValueKey): Boolean {
            val now = WorkflowEditor.node(server, key) ?: return false
            return WorkflowEditor.node(past, key)?.type == now.type
        }

        // Which nodes were on. Switching a top-level subgraph on brings its inner nodes into the
        // form, so this repeats until nothing new shows up.
        var form = WorkflowForm.build(server, definitions)
        val seen = HashSet<ValueKey>()
        for (round in 0 until MAX_ROUNDS) {
            var switched = false
            for (node in form.nodes) {
                if (!seen.add(node.key)) continue
                if (!sameNode(node.key)) {
                    newNodes += node.key
                    continue
                }
                val was = WorkflowEditor.valueOf(past, node.key) ?: continue
                if (was != WorkflowEditor.valueOf(server, node.key)) {
                    values[node.key] = was
                    switched = true
                }
            }
            if (!switched) break
            form = WorkflowForm.build(Workflow.parse(WorkflowEditor.apply(server.source, values)), definitions)
        }

        val notSettable = ArrayList<String>()
        fun copy(key: ValueKey, field: FormField?) {
            if (!sameNode(key)) return
            val was = WorkflowEditor.valueOf(past, key) ?: return
            if (WorkflowEditor.sameValue(was, WorkflowEditor.valueOf(server, key))) return
            // A combo without choices (no input files on the server yet) is read-only as a list, but
            // its value is plain text and the run screen sets it by uploading. Dynamic combos are not:
            // their value decides which other inputs exist.
            if (field != null && field.kind == FieldKind.READ_ONLY && field.spec?.type != InputSpec.COMBO) {
                notSettable += listOfNotNull(field.node?.title, field.name).joinToString(" › ")
            } else {
                values[key] = was
            }
        }
        for (field in form.fields) {
            copy(field.key, field)
            if (field.kind != FieldKind.READ_ONLY) field.control?.let { copy(it, null) }
        }

        // The image batch node's list and its "spent" flag go with the image it had selected.
        for (queueKey in form.imageBatchNodes) {
            if (!sameNode(queueKey)) continue
            val spentKey = queueKey.copy(name = AfterQueue.IMAGE_QUEUE_SPENT)
            val queue = WorkflowEditor.valueOf(past, queueKey) ?: JsonArray(emptyList())
            val spent = WorkflowEditor.valueOf(past, spentKey) ?: JsonPrimitive(false)
            val sameQueue = WorkflowEditor.sameValue(queue, WorkflowEditor.valueOf(server, queueKey) ?: JsonArray(emptyList()))
            val sameSpent = WorkflowEditor.sameValue(spent, WorkflowEditor.valueOf(server, spentKey) ?: JsonPrimitive(false))
            if (sameQueue && sameSpent) continue
            // All three are stored even where one equals the file, so that a later desktop change to
            // any of them drops the phone's copy of the whole state (see the app's OverrideStore).
            values[queueKey] = queue
            values[spentKey] = spent
            val imageKey = ValueKey(queueKey.graph, queueKey.nodeId, "image")
            WorkflowEditor.valueOf(past, imageKey)?.let { values[imageKey] = it }
        }
        return Result(values, notSettable, newNodes.size)
    }

    private const val MAX_ROUNDS = 8
}
