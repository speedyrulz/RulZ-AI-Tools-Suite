package dev.rulz.comfyremote

import dev.rulz.comfy.client.WorkflowFile
import java.io.File
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.runBlocking

class WorkflowIndexTest {
    private val dir: File = Files.createTempDirectory("index").toFile()

    private fun text(id: String?) = if (id == null) """{"nodes":[]}""" else """{"id":"$id","revision":0,"nodes":[{"id":1}]}"""

    @Test
    fun filesAreReadOnceAndAgainOnlyAfterTheyAreSaved() = runBlocking {
        val file = File(dir, "index.json")
        val reads = ArrayList<String>()
        val contents = hashMapOf("a.json" to text("id-a"), "sub/b.json" to text("id-b"), "old.json" to text(null))
        suspend fun read(path: String): String {
            reads += path
            return contents.getValue(path)
        }

        val files = listOf(WorkflowFile("a.json", modified = 10), WorkflowFile("sub/b.json", modified = 20), WorkflowFile("old.json", modified = 5))
        assertEquals(mapOf("id-a" to "a.json", "id-b" to "sub/b.json"), WorkflowIndex(file).update("s", files, ::read))
        assertEquals(3, reads.size)

        // A new instance reads the stored index; nothing changed, so no file is fetched.
        reads.clear()
        val again = WorkflowIndex(file)
        assertEquals(mapOf("id-a" to "a.json", "id-b" to "sub/b.json"), again.ids("s"))
        again.update("s", files, ::read)
        assertEquals(emptyList(), reads)

        // Saved again on the desktop under a new id, and one file deleted.
        contents["a.json"] = text("id-a2")
        val ids = again.update("s", listOf(WorkflowFile("a.json", modified = 11), WorkflowFile("old.json", modified = 5)), ::read)
        assertEquals(listOf("a.json"), reads)
        assertEquals(mapOf("id-a2" to "a.json"), ids)
        assertEquals(emptyMap(), again.ids("another server"))
    }

    @Test
    fun aCopyWithTheSameIdLosesToTheFileSavedLast() = runBlocking {
        val index = WorkflowIndex(File(dir, "copies.json"))
        val ids = index.update("s", listOf(WorkflowFile("new.json", modified = 30), WorkflowFile("orig.json", modified = 10))) { text("same") }
        assertEquals(mapOf("same" to "new.json"), ids)
    }

    @Test
    fun aFileThatCannotBeReadIsTriedAgainNextTime() = runBlocking {
        val index = WorkflowIndex(File(dir, "retry.json"))
        val files = listOf(WorkflowFile("a.json", modified = 1))
        assertEquals(emptyMap(), index.update("s", files) { error("offline") })
        assertEquals(mapOf("x" to "a.json"), index.update("s", files) { text("x") })
    }
}
