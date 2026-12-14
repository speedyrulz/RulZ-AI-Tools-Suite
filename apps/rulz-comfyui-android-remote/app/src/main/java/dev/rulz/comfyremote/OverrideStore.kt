package dev.rulz.comfyremote

import dev.rulz.comfy.client.ComfyJson
import dev.rulz.comfy.core.workflow.LayoutPrefs
import dev.rulz.comfy.core.workflow.SectionKind
import dev.rulz.comfy.core.workflow.ValueKey
import dev.rulz.comfy.core.workflow.Workflow
import dev.rulz.comfy.core.workflow.WorkflowEditor
import java.io.File
import java.security.MessageDigest
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull

/**
 * A value the phone uses instead of the one in the server's file. [base] is what the server file
 * held when the phone value was set; if the desktop has changed that value since, the desktop's
 * newer value wins and the phone value is dropped.
 */
@Serializable
data class StoredValue(
    val graph: String? = null,
    val node: String,
    val name: String,
    val property: Boolean = false,
    val value: JsonElement,
    val base: JsonElement = JsonNull,
    /** The node's on/off mode rather than a value. */
    val mode: Boolean = false,
) {
    val key: ValueKey
        get() = ValueKey(graph, node, name, when {
            mode -> ValueKey.Kind.MODE
            property -> ValueKey.Kind.PROPERTY
            else -> ValueKey.Kind.WIDGET
        })

    companion object {
        fun of(key: ValueKey, value: JsonElement, base: JsonElement) =
            StoredValue(key.graph, key.nodeId, key.name, key.kind == ValueKey.Kind.PROPERTY, value, base, key.kind == ValueKey.Kind.MODE)
    }
}

@Serializable
private data class StoredWorkflow(val server: String, val path: String, val values: List<StoredValue>)

/**
 * The phone's values for each workflow, one small JSON file per server and workflow path in the
 * app's private storage. Server files are never written (decision D6 in PLAN.md).
 */
class OverrideStore(private val dir: File) {
    private companion object {
        val BATCH_STATE = setOf("rulz_queue", "rulz_spent")
    }

    private fun file(server: String, path: String): File = storeFile(dir, server, path)

    /** The stored values that still apply to [workflow], as it is on the server now. */
    fun load(server: String, path: String, workflow: Workflow): Map<ValueKey, StoredValue> {
        val stored =
            runCatching { ComfyJson.decodeFromString<StoredWorkflow>(file(server, path).readText()) }.getOrNull()
                ?: return emptyMap()
        val (kept, dropped) =
            stored.values.partition { WorkflowEditor.hasNode(workflow, it.key) && WorkflowEditor.sameValue(WorkflowEditor.valueOf(workflow, it.key) ?: JsonNull, it.base) }
        // The image batch node's list, its "spent" flag and its selected image describe one state;
        // if the desktop changed any of them, the phone's copy of all three is out of date.
        val staleBatchNodes = dropped.filter { it.property && it.name in BATCH_STATE }.map { it.graph to it.node }.toSet() +
            dropped.filter { !it.property && !it.mode && it.name == "image" }.map { it.graph to it.node }
                .filter { node -> stored.values.any { it.property && it.name in BATCH_STATE && (it.graph to it.node) == node } }
        return kept.filterNot { (it.graph to it.node) in staleBatchNodes && (it.name in BATCH_STATE || it.name == "image") }
            .associateBy { it.key }
    }

    fun save(server: String, path: String, values: Collection<StoredValue>) {
        dir.mkdirs()
        val target = file(server, path)
        if (values.isEmpty()) {
            target.delete()
            return
        }
        writeAtomically(target, ComfyJson.encodeToString(StoredWorkflow.serializer(), StoredWorkflow(server, path, values.toList())))
    }
}

/** One file per server and workflow path; the name is a hash so any path is a valid file name. */
internal fun storeFile(dir: File, server: String, path: String): File {
    val digest = MessageDigest.getInstance("SHA-256").digest("$server\n$path".toByteArray())
    return File(dir, digest.take(12).joinToString("") { "%02x".format(it) } + ".json")
}

internal fun writeAtomically(target: File, text: String) {
    target.parentFile?.mkdirs()
    val temp = File(target.parentFile, target.name + ".tmp")
    temp.writeText(text)
    if (!temp.renameTo(target)) {
        target.delete()
        temp.renameTo(target)
    }
}

@Serializable
private data class StoredLayout(
    val server: String,
    val path: String,
    val pinned: List<String> = emptyList(),
    val unpinned: List<String> = emptyList(),
    val hidden: List<String> = emptyList(),
    val renamed: Map<String, String> = emptyMap(),
    val moved: Map<String, String> = emptyMap(),
)

/**
 * How the user arranged each workflow's run screen on the phone (pin, hide, rename, move), keyed by
 * node id and value name so it survives desktop edits that keep those nodes.
 */
class LayoutStore(private val dir: File) {
    fun load(server: String, path: String): LayoutPrefs {
        val stored = runCatching { ComfyJson.decodeFromString<StoredLayout>(storeFile(dir, server, path).readText()) }.getOrNull()
            ?: return LayoutPrefs()
        return LayoutPrefs(
            pinned = stored.pinned,
            unpinned = stored.unpinned.toSet(),
            hidden = stored.hidden.toSet(),
            renamed = stored.renamed,
            moved = stored.moved.mapNotNull { (k, v) -> SectionKind.entries.firstOrNull { it.name == v }?.let { k to it } }.toMap(),
        )
    }

    fun save(server: String, path: String, prefs: LayoutPrefs) {
        val target = storeFile(dir, server, path)
        if (prefs.isEmpty) {
            target.delete()
            return
        }
        val stored = StoredLayout(server, path, prefs.pinned, prefs.unpinned.toList(), prefs.hidden.toList(), prefs.renamed, prefs.moved.mapValues { it.value.name })
        writeAtomically(target, ComfyJson.encodeToString(StoredLayout.serializer(), stored))
    }
}
