package dev.rulz.comfyremote

import dev.rulz.comfy.client.ComfyJson
import dev.rulz.comfy.client.WorkflowFile
import java.io.File
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull

/**
 * Which saved workflow a job came from. A job only names the `id` written inside the workflow file
 * it was queued from, and the server's file list does not include that id, so each file is read
 * once and remembered here until the desktop saves it again.
 */
class WorkflowIndex(private val file: File) {
    @Serializable
    private data class Entry(val server: String, val path: String, val modified: Long, val id: String? = null)

    @Serializable
    private data class Stored(val entries: List<Entry> = emptyList())

    private var entries: List<Entry>? = null

    private fun loaded(): List<Entry> =
        entries ?: (runCatching { ComfyJson.decodeFromString<Stored>(file.readText()).entries }.getOrNull() ?: emptyList()).also { entries = it }

    /** Workflow id to path for [server]; when two files share an id, the one saved last. */
    @Synchronized
    fun ids(server: String): Map<String, String> =
        loaded().filter { it.server == server && it.id != null }.sortedBy { it.modified }.associate { it.id!! to it.path }

    /**
     * Brings the index in line with [files], the server's current list, reading only the files that
     * are new or were saved since. A file that cannot be read is tried again next time.
     */
    suspend fun update(server: String, files: List<WorkflowFile>, read: suspend (String) -> String): Map<String, String> {
        val known = synchronized(this) { loaded().filter { it.server == server }.associateBy { it.path } }
        val fresh =
            coroutineScope {
                val gate = Semaphore(PARALLEL)
                files.map { f ->
                    async {
                        known[f.path]?.takeIf { it.modified == f.modified }
                            ?: gate.withPermit { runCatching { Entry(server, f.path, f.modified, idOf(read(f.path))) }.getOrNull() }
                    }
                }.awaitAll().filterNotNull()
            }
        synchronized(this) {
            val all = loaded().filter { it.server != server } + fresh
            entries = all
            runCatching { writeAtomically(file, ComfyJson.encodeToString(Stored.serializer(), Stored(all))) }
        }
        return ids(server)
    }

    companion object {
        private const val PARALLEL = 4

        fun idOf(workflowText: String): String? =
            ((ComfyJson.parseToJsonElement(workflowText) as? JsonObject)?.get("id") as? JsonPrimitive)?.takeIf { it.isString }?.contentOrNull
    }
}
