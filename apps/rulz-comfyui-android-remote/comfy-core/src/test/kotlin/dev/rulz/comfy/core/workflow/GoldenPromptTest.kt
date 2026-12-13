package dev.rulz.comfy.core.workflow

import java.io.File
import java.math.BigDecimal
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlin.test.fail
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import org.junit.Assume.assumeTrue

/**
 * Compares the converter with the real ComfyUI frontend.
 *
 * `tools/fixtures/generate.mjs` loads workflows into the frontend and records the prompt it builds
 * for each. These tests convert the same workflows and require the same prompt: the same nodes in
 * the same order, the same class types, links, values and `_meta`.
 *
 * There are two sets. `fixtures/synthetic` holds hand-written workflows, one per rule, and is in
 * git. `fixtures/local` holds the workflows saved on a real server plus jobs the desktop actually
 * queued; those are private, are not in git, and their tests are skipped when the folder is absent.
 */
class GoldenPromptTest {
    private val json = Json { isLenient = true }
    private val fixtures = File(System.getProperty("comfy.fixtures") ?: "../fixtures")

    private fun read(file: File): JsonObject = json.parseToJsonElement(file.readText()) as JsonObject

    private fun files(folder: File): List<File> =
        folder.listFiles { file -> file.extension == "json" }.orEmpty().sortedBy { it.name }

    @Test
    fun syntheticWorkflowsConvertLikeTheFrontend() {
        val root = File(fixtures, "synthetic")
        val count = checkSavedWorkflows(root)
        assertTrue(count >= 8, "Expected the synthetic fixtures in $root, found $count")
    }

    @Test
    fun savedWorkflowsConvertLikeTheFrontend() {
        val root = File(fixtures, "local")
        assumeTrue("No local fixtures; run tools/fixtures/generate.mjs", files(File(root, "workflows")).isNotEmpty())
        println("${checkSavedWorkflows(root)} saved workflows match the frontend")
    }

    @Test
    fun queuedWorkflowsConvertLikeTheFrontend() {
        val root = File(fixtures, "local")
        val pairs = files(File(root, "history"))
        assumeTrue("No local history fixtures", pairs.isNotEmpty())
        val definitions = NodeDefinitions.parse(read(File(root, "object_info.json")))
        val failures =
            pairs.mapNotNull { file ->
                val pair = read(file)
                compare(file.name, definitions, Workflow.parse(pair.getValue("graph") as JsonObject), pair.getValue("prompt") as JsonObject)
            }
        if (failures.isNotEmpty()) fail(failures.joinToString("\n\n"))
        println("${pairs.size} queued workflows match the frontend")
    }

    @Test
    fun localFixturesCoverTheHardCases() {
        val workflows = files(File(fixtures, "local/workflows"))
        assumeTrue("No local fixtures", workflows.isNotEmpty())
        val parsed = workflows.map { Workflow.parse(it.readText()) }
        val nodes = parsed.flatMap { workflow -> workflow.graphs.flatMap { it.nodes } }
        // If the library ever stops exercising these, the golden tests prove less than they seem to.
        assertTrue(parsed.any { it.subgraphs.isNotEmpty() }, "no workflow uses a subgraph")
        assertTrue(nodes.any { it.mode == NodeMode.BYPASS }, "no workflow has a bypassed node")
        assertTrue(nodes.any { node -> node.namedWidgetValues?.keys?.any { '.' in it } == true }, "no dynamic combo")
    }

    /** Converts every workflow under [root] and fails with all differences. Returns how many were checked. */
    private fun checkSavedWorkflows(root: File): Int {
        val definitions = NodeDefinitions.parse(read(File(root, "object_info.json")))
        val workflows = files(File(root, "workflows"))
        val failures =
            workflows.mapNotNull { file ->
                val expected = File(root, "prompts/${file.name}")
                if (!expected.exists()) return@mapNotNull "${file.name}: the frontend's prompt was not recorded"
                compare(file.name, definitions, Workflow.parse(file.readText()), read(expected))
            }
        if (failures.isNotEmpty()) fail(failures.joinToString("\n\n"))
        return workflows.size
    }

    /** Returns a description of every difference, or null when the prompts are the same. */
    private fun compare(name: String, definitions: NodeDefinitions, workflow: Workflow, expected: JsonObject): String? {
        val result = PromptBuilder(definitions).build(workflow)
        val actual =
            when (result) {
                is ConversionResult.Success -> result.prompt
                is ConversionResult.Refused -> return "$name: refused\n  " + result.problems.joinToString("\n  ")
            }
        val differences = ArrayList<String>()
        if (actual.keys.toList() != expected.keys.toList()) {
            differences += "node order: got ${actual.keys.toList()}, frontend sent ${expected.keys.toList()}"
        }
        for (id in expected.keys + actual.keys) {
            val want = expected[id] as? JsonObject
            val got = actual[id] as? JsonObject
            when {
                want == null -> differences += "node $id (${got?.get("class_type")}) should not be in the prompt"
                got == null -> differences += "node $id (${want["class_type"]}) is missing"
                else -> {
                    if (got["class_type"] != want["class_type"]) differences += "node $id class_type: ${got["class_type"]} != ${want["class_type"]}"
                    if (!same(got["_meta"], want["_meta"])) differences += "node $id _meta: got ${got["_meta"]}, frontend sent ${want["_meta"]}"
                    val wantInputs = want.getValue("inputs") as JsonObject
                    val gotInputs = got.getValue("inputs") as JsonObject
                    for (input in wantInputs.keys + gotInputs.keys) {
                        if (!same(gotInputs[input], wantInputs[input])) {
                            differences += "node $id (${want["class_type"]}) input \"$input\": got ${brief(gotInputs[input])}, frontend sent ${brief(wantInputs[input])}"
                        }
                    }
                }
            }
        }
        // A warning means the converter was unsure about something the frontend handled silently.
        differences += result.warnings.map { "unexpected warning: $it" }
        return if (differences.isEmpty()) null else "$name:\n  " + differences.joinToString("\n  ")
    }

    private fun brief(element: JsonElement?): String = element?.toString()?.let { if (it.length > 120) it.take(120) + "…" else it } ?: "nothing"

    /** Structural equality where numbers compare by value, so `1` and `1.0` count as the same. */
    private fun same(a: JsonElement?, b: JsonElement?): Boolean =
        when {
            a == null || b == null -> a == b
            a is JsonNull || b is JsonNull -> a is JsonNull && b is JsonNull
            a is JsonObject && b is JsonObject -> a.keys == b.keys && a.keys.all { same(a[it], b[it]) }
            a is JsonArray && b is JsonArray -> a.size == b.size && a.indices.all { same(a[it], b[it]) }
            a is JsonPrimitive && b is JsonPrimitive ->
                a.isString == b.isString &&
                    (a.content == b.content || (!a.isString && a.content.toBigDecimalOrNull().sameNumber(b.content.toBigDecimalOrNull())))
            else -> false
        }

    private fun BigDecimal?.sameNumber(other: BigDecimal?) = this != null && other != null && compareTo(other) == 0
}
