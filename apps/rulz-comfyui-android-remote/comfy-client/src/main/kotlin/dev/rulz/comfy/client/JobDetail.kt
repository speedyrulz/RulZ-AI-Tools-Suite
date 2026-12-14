package dev.rulz.comfy.client

import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.decodeFromJsonElement

/**
 * One job from `GET /api/jobs/<id>`. A finished job carries its outputs and the workflow that ran;
 * a running or waiting one is only its [row].
 */
class JobDetail(
    val row: JobRow,
    val outputs: List<JobOutput>,
    val error: JobError?,
    /**
     * The graph-format workflow the job was queued from (`extra_data.extra_pnginfo.workflow`), with
     * the values it ran with. The desktop and this app both attach it; API scripts usually do not.
     */
    val workflow: JsonObject?,
) {
    val results: List<ResultItem> = ResultItem.from(outputs)

    companion object {
        fun parse(json: JsonObject): JobDetail {
            val row = ComfyJson.decodeFromJsonElement<JobRow>(json)
            val outputs = (json["outputs"] as? JsonObject).orEmpty().flatMap { (node, output) -> JobProgress.parseOutputs(node, output as? JsonObject) }
            val extra = (json["workflow"] as? JsonObject)?.get("extra_data") as? JsonObject
            val graph = ((extra?.get("extra_pnginfo") as? JsonObject)?.get("workflow") as? JsonObject)?.takeIf { "nodes" in it }
            return JobDetail(row, outputs, row.executionError?.let { JobError.from(it) }, graph)
        }
    }
}

/** One thing to show for a finished job. */
sealed interface ResultItem {
    data class Media(val output: JobOutput.File) : ResultItem

    data class Text(val nodeId: String, val text: String) : ResultItem

    /** A before/after pair from a comparer node (rgthree's Image Comparer: `a_images` and `b_images`). */
    data class Compare(val nodeId: String, val before: OutputFile, val after: OutputFile) : ResultItem

    companion object {
        private const val BEFORE = "a_images"
        private const val AFTER = "b_images"

        /**
         * Saved files first, then previews, then comparisons, then text, each in the order the nodes
         * produced them. A comparer's two lists become pairs; a list without its partner stays as
         * plain images.
         */
        fun from(outputs: List<JobOutput>): List<ResultItem> {
            val pairs = ArrayList<ResultItem>()
            val paired = HashSet<JobOutput.File>()
            val files = outputs.filterIsInstance<JobOutput.File>()
            for ((node, ofNode) in files.groupBy { it.nodeId }) {
                val before = ofNode.filter { it.slot == BEFORE }
                val after = ofNode.filter { it.slot == AFTER }
                for (i in 0 until minOf(before.size, after.size)) {
                    pairs += Compare(node, before[i].file, after[i].file)
                    paired += before[i]
                    paired += after[i]
                }
            }
            val rest = files.filter { it !in paired }.distinctBy { it.file }
            val media = rest.filter { it.file.type == "output" } + rest.filter { it.file.type != "output" }
            val texts = outputs.filterIsInstance<JobOutput.Text>().filter { it.text.isNotBlank() }.map { Text(it.nodeId, it.text) }
            return media.map { Media(it) } + pairs + texts
        }
    }
}
