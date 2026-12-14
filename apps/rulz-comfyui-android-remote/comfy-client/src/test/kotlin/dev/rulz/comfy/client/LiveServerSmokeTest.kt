package dev.rulz.comfy.client

import dev.rulz.comfy.core.ServerAddress
import dev.rulz.comfy.core.workflow.ConversionResult
import dev.rulz.comfy.core.workflow.FieldKind
import dev.rulz.comfy.core.workflow.LayoutEngine
import dev.rulz.comfy.core.workflow.PromptBuilder
import dev.rulz.comfy.core.workflow.Workflow
import dev.rulz.comfy.core.workflow.WorkflowForm
import kotlinx.coroutines.flow.filterIsInstance
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assume.assumeTrue
import java.util.UUID
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Read-only checks against a real server. Skipped unless COMFY_URL is set, e.g.
 * `COMFY_URL=http://127.0.0.1:8188 ./gradlew :comfy-client:test`. Never queues anything.
 */
class LiveServerSmokeTest {
    private val url = System.getenv("COMFY_URL").orEmpty()

    private fun api(): ComfyApi {
        assumeTrue("COMFY_URL not set; skipping live test", url.isNotBlank())
        return ComfyApi(ServerAddress.parse(url).getOrThrow())
    }

    @Test fun systemStatsAndWorkflows() = runBlocking {
        val api = api()
        val stats = api.systemStats()
        println("ComfyUI ${stats.system.comfyuiVersion}, devices=${stats.devices.map { it.name }}")
        assertTrue(stats.system.comfyuiVersion!!.isNotBlank())

        val workflows = api.listWorkflows()
        println("workflows: ${workflows.size}, newest=${workflows.firstOrNull()?.path}")
        assertTrue(workflows.isNotEmpty())

        val first = api.workflowJson(workflows.first().path)
        assertTrue("nodes" in first, "workflow JSON should be graph format with nodes")

        val features = api.features()
        println("supports_preview_metadata=${features["supports_preview_metadata"]}")
    }

    /**
     * What the phone does when a workflow is opened, for every saved workflow: the file, its node
     * definitions one class at a time, the form, and the prompt. Prints any workflow that would be
     * refused, with the reasons. Queues nothing.
     */
    @Test fun everyWorkflowOpensAndConverts() = runBlocking {
        val api = api()
        val settings = api.settings()
        println("preview method setting: ${settings["Comfy.Execution.PreviewMethod"]}, control mode: ${settings["Comfy.WidgetControlMode"]}")
        val refused = ArrayList<String>()
        for (file in api.listWorkflows()) {
            val workflow = Workflow.parse(api.workflowText(file.path))
            val definitions = api.nodeDefinitions(workflow.nodeTypes())
            val form = WorkflowForm.build(workflow, definitions)
            val editable = form.fields.count { it.kind != FieldKind.READ_ONLY }
            val layout = LayoutEngine(workflow, form, definitions).build()
            val screen = "${layout.primaryCount} rows on the primary screen of ${layout.items.size}"
            when (val result = PromptBuilder(definitions).build(workflow)) {
                is ConversionResult.Success ->
                    println("OK  ${file.path}: ${result.prompt.size} nodes, $editable editable of ${form.fields.size} fields, $screen, ${result.warnings.size} warnings")
                is ConversionResult.Refused -> refused += "${file.path}: " + result.problems.joinToString("; ") { it.message }
            }
        }
        refused.forEach { println("REFUSED $it") }
        assertTrue(api.jobs(limit = 5).jobs.size <= 5)
    }

    /**
     * What the gallery does: pages of finished jobs, one job in full, and "reuse settings" for it
     * against the saved workflow it came from. Reads only.
     */
    @Test fun finishedJobsPageAndOneOpensWithItsWorkflow() = runBlocking {
        val api = api()
        val first = api.jobs(limit = 5, statuses = JobRow.FINISHED)
        val total = first.pagination?.total ?: 0
        println("finished jobs: $total, first page ${first.jobs.size}, has more: ${first.pagination?.hasMore}")
        assertTrue(first.jobs.size <= 5)
        if (first.jobs.isEmpty()) return@runBlocking
        if (total > 5) {
            val second = api.jobs(limit = 5, statuses = JobRow.FINISHED, offset = 5)
            assertTrue(second.jobs.isNotEmpty() && second.jobs.none { later -> first.jobs.any { it.id == later.id } }, "the second page continues after the first")
        }
        println("previews: " + first.jobs.joinToString { it.previewOutput?.kind?.name ?: if (it.previewOutput?.content != null) "text" else "none" })

        val row = first.jobs.first()
        val detail = api.jobDetail(row.id) ?: error("job ${row.id} vanished")
        println("job ${row.id.take(8)}: ${detail.row.status}, ${detail.results.size} results (${detail.results.joinToString { it::class.simpleName.orEmpty() }}), graph: ${detail.workflow != null}")
        assertEquals(row.id, detail.row.id)
        val sameWorkflow = api.jobs(limit = 3, statuses = JobRow.FINISHED, workflowId = row.workflowId ?: return@runBlocking)
        assertTrue(sameWorkflow.jobs.all { it.workflowId == row.workflowId })

        val graph = detail.workflow ?: return@runBlocking
        val path = api.listWorkflows().firstOrNull { file ->
            runCatching { (api.workflowJson(file.path)["id"] as? kotlinx.serialization.json.JsonPrimitive)?.content == row.workflowId }.getOrDefault(false)
        }
        if (path == null) {
            println("the job's workflow is not saved on the server; nothing to reuse settings in")
            return@runBlocking
        }
        val server = Workflow.parse(api.workflowText(path.path))
        val definitions = api.nodeDefinitions(server.nodeTypes())
        val reused = dev.rulz.comfy.core.workflow.PastRun.values(server, Workflow.parse(graph), definitions)
        println("reuse settings in ${path.path}: ${reused.values.size} values differ, ${reused.newNodes} new nodes, not settable: ${reused.notSettable}")
        val rebuilt = Workflow.parse(dev.rulz.comfy.core.workflow.WorkflowEditor.apply(server.source, reused.values))
        assertTrue(PromptBuilder(definitions).build(rebuilt) is ConversionResult.Success || PromptBuilder(definitions).build(server) is ConversionResult.Refused)
    }

    @Test fun socketOpensAndEchoesClientId() = runBlocking {
        val api = api()
        val clientId = UUID.randomUUID().toString().replace("-", "")
        val status = withTimeout(15_000) {
            ComfySocket(api.address, api.http).events(clientId)
                .filterIsInstance<SocketEvent.Message>()
                .first { it.type == "status" }
        }
        val sid = status.data["sid"]?.jsonPrimitive?.contentOrNull
        println("first status: ${status.data}")
        assertEquals(clientId, sid, "server should echo our clientId as sid")
    }
}
