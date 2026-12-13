package dev.rulz.comfy.client

import java.util.Base64
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** The shapes are the ones ComfyUI 0.45 `comfy_execution/jobs.py` produces. */
class JobDetailTest {
    @Test
    fun aJobListRowMayHaveATextPreviewWithoutAFile() {
        val list =
            ComfyJson.decodeFromString<JobList>(
                """{"jobs":[
                  {"id":"a","status":"completed","outputs_count":0,"preview_output":{"content":"hello","nodeId":"3","mediaType":"text"}},
                  {"id":"b","status":"completed","outputs_count":2,"preview_output":{"filename":"x.mp4","subfolder":"v","type":"output","nodeId":"9","mediaType":"gifs","format":"video/h264-mp4"}},
                  {"id":"c","status":"cancelled","outputs_count":0}
                ],"pagination":{"offset":60,"limit":3,"total":447,"has_more":true}}""",
            )
        assertEquals("hello", list.jobs[0].previewOutput?.content)
        assertNull(list.jobs[0].previewOutput?.file)
        assertEquals(OutputFile("x.mp4", "v", "output"), list.jobs[1].previewOutput?.file)
        assertEquals(JobOutput.File.Kind.VIDEO, list.jobs[1].previewOutput?.kind)
        assertNull(list.jobs[2].previewOutput)
        assertEquals(true, list.pagination?.hasMore)
        assertEquals(447, list.pagination?.total)
    }

    @Test
    fun aFinishedJobGivesItsResultsAndTheWorkflowItRan() {
        val detail =
            JobDetail.parse(
                jsonObjectOf(
                    """{"id":"j1","status":"completed","create_time":1000,"execution_start_time":2000,"execution_end_time":5000,
                    "outputs_count":5,"workflow_id":"wf-1",
                    "outputs":{
                      "86":{"text":["2048 x 2048"]},
                      "12":{"a_images":[{"filename":"a.png","subfolder":"","type":"temp"}],"b_images":[{"filename":"b.png","subfolder":"","type":"temp"}]},
                      "84":{"images":[{"filename":"prev.png","subfolder":"","type":"temp"}]},
                      "83":{"images":[{"filename":"out.png","subfolder":"","type":"output"}],"animated":[false]},
                      "90":{"gifs":[{"filename":"clip.mp4","subfolder":"","type":"output","format":"video/h264-mp4"}]}
                    },
                    "workflow":{"prompt":{"1":{"class_type":"X","inputs":{}}},
                      "extra_data":{"extra_pnginfo":{"workflow":{"id":"wf-1","nodes":[{"id":1,"type":"X"}],"links":[]}},"client_id":"c"}}}""",
                ),
            )
        assertEquals("wf-1", detail.row.workflowId)
        assertNull(detail.error)
        assertNotNull(detail.workflow)
        assertEquals(
            listOf("out.png", "clip.mp4", "prev.png", "a.png|b.png", "2048 x 2048"),
            detail.results.map {
                when (it) {
                    is ResultItem.Media -> it.output.file.filename
                    is ResultItem.Compare -> it.before.filename + "|" + it.after.filename
                    is ResultItem.Text -> it.text
                }
            },
            "saved files first, then previews, comparisons and text",
        )
        assertEquals(JobOutput.File.Kind.VIDEO, (detail.results[1] as ResultItem.Media).output.kind)
    }

    @Test
    fun aFailedJobGivesItsErrorAndAJobWithoutAGraphHasNoWorkflow() {
        val detail =
            JobDetail.parse(
                jsonObjectOf(
                    """{"id":"j2","status":"failed","outputs_count":0,
                    "execution_error":{"node_id":"7:2","node_type":"KSampler","exception_message":"out of memory\n","exception_type":"torch.OutOfMemoryError","traceback":["line 1\n","line 2\n"]},
                    "outputs":{},"workflow":{"prompt":{},"extra_data":{"client_id":"script"}}}""",
                ),
            )
        assertEquals("out of memory", detail.error?.message)
        assertEquals("7:2", detail.error?.nodeId)
        assertEquals(2, detail.error?.traceback?.size)
        assertNull(detail.workflow, "queued by a script that sent no graph")
        assertTrue(detail.results.isEmpty())
    }

    @Test
    fun aRunningJobIsOnlyItsRow() {
        val detail = JobDetail.parse(jsonObjectOf("""{"id":"j3","status":"in_progress","priority":12,"outputs_count":0,"workflow_id":"wf-1"}"""))
        assertTrue(detail.row.isActive)
        assertTrue(detail.outputs.isEmpty())
        assertNull(detail.workflow)
    }

    @Test
    fun aComparerWithOnlyOneSideStaysAPlainImage() {
        val outputs = JobProgress.parseOutputs("5", jsonObjectOf("""{"a_images":[{"filename":"a.png","subfolder":"","type":"temp"}]}"""))
        assertEquals(listOf<ResultItem>(ResultItem.Media(outputs.single() as JobOutput.File)), ResultItem.from(outputs))
    }

    @Test
    fun kjPreviewEventsAreReadByTheirType() {
        val clip = byteArrayOf(0, 0, 0, 24, 102, 116, 121, 112)
        val encoded = Base64.getEncoder().encodeToString(clip)
        val video = KjPreview.parse(jsonObjectOf("""{"node_id":"12:7","image":"$encoded","mime":"video/mp4","w":480,"h":832,"step":3,"total":8,"fps":16.0,"sigmas":null}"""))
        assertNotNull(video)
        assertTrue(video.isVideo)
        assertEquals("12:7", video.nodeId)
        assertTrue(clip.contentEquals(video.bytes))
        assertEquals(480, video.width)
        assertEquals(3, video.step)

        val webp = KjPreview.parse(jsonObjectOf("""{"node_id":"4","image":"$encoded","mime":"image/webp","fps":8}"""))
        assertTrue(webp!!.isAnimatedImage)
        val still = KjPreview.parse(jsonObjectOf("""{"node_id":4,"image":"$encoded","step":0,"total":8,"sigmas":[1.0,0.5,0.0]}"""))
        assertEquals("image/jpeg", still!!.mime, "the first message of a run names no type")
        assertEquals("4", still.nodeId)
        assertTrue(!still.isVideo && !still.isAnimatedImage)

        assertNull(KjPreview.parse(jsonObjectOf("""{"node_id":"4","step":0,"total":8,"sigmas":[1.0,0.0]}""")), "only the sigma schedule")
        assertNull(KjPreview.parse(jsonObjectOf("""{"node_id":"4","image":"not base64 !!","mime":"video/mp4"}""")))
    }
}
