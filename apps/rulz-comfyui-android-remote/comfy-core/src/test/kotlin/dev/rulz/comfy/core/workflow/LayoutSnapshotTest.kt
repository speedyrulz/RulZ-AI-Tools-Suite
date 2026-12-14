package dev.rulz.comfy.core.workflow

import java.io.File
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlin.test.fail
import org.junit.Assume.assumeTrue

/**
 * The generated run screen of every recorded workflow, dumped as text next to the fixtures
 * (`fixtures/<set>/layouts/<name>.txt`). A rule change shows up as a diff to review. Run with
 * `-Dlayout.update=true` (or delete the files) to accept the new layouts.
 */
class LayoutSnapshotTest {
    private val root = File(System.getProperty("comfy.fixtures") ?: "fixtures")
    private val update = System.getProperty("layout.update") == "true" || System.getenv("LAYOUT_UPDATE") == "true"

    @Test
    fun syntheticLayoutsMatchTheirSnapshots() = check(File(root, "synthetic"))

    @Test
    fun savedWorkflowLayoutsMatchTheirSnapshots() {
        val local = File(root, "local")
        assumeTrue("fixtures/local is not present", File(local, "workflows").isDirectory)
        check(local)
    }

    private fun check(set: File) {
        val definitions = NodeDefinitions.parse(File(set, "object_info.json").readText())
        val workflows = File(set, "workflows").listFiles { f -> f.extension == "json" }.orEmpty().sortedBy { it.name }
        assertTrue(workflows.isNotEmpty(), "no workflows in $set")
        val out = File(set, "layouts").apply { mkdirs() }
        val differences = ArrayList<String>()
        val summary = StringBuilder()
        for (file in workflows) {
            val workflow = Workflow.parse(file.readText())
            val form = WorkflowForm.build(workflow, definitions)
            val layout = LayoutEngine(workflow, form, definitions).build()
            val text = layout.dump()
            summary.appendLine("${file.nameWithoutExtension}: ${layout.primaryCount} primary rows of ${layout.items.size}")
            val snapshot = File(out, file.nameWithoutExtension + ".txt")
            if (update || !snapshot.exists()) {
                snapshot.writeText(text)
            } else if (snapshot.readText().replace("\r\n", "\n") != text.replace("\r\n", "\n")) {
                differences += snapshot.name
            }
            // Every editable value must be somewhere on the screen.
            val shown = layout.items.flatMap { item ->
                when (item) {
                    is FieldItem -> listOf(item.field.key)
                    is SizeItem -> listOf(item.width.key, item.height.key)
                    is ToggleItem -> item.children.map { it.field.key }
                }
            }.toSet()
            val missing = form.fields.map { it.key }.filterNot { it in shown }
            if (missing.isNotEmpty()) fail("${file.name}: not on the screen: $missing")
        }
        println(summary)
        if (differences.isNotEmpty()) fail("Layouts changed: $differences. Review the diff and rerun with -Dlayout.update=true to accept.")
    }
}
