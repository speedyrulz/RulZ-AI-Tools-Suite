package dev.rulz.comfy.core.workflow

import dev.rulz.comfy.core.workflow.ConversionIssue.Kind
import java.time.LocalDateTime
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlinx.serialization.json.JsonObject

/**
 * Rules that the golden fixtures cannot pin down: anything involving chance or the clock, the
 * refusals and warnings, and file shapes that only occur in copies embedded in images or in old
 * files. Everything the real frontend can demonstrate is in [GoldenPromptTest] instead.
 */
class PromptBuilderTest {
    private val definitions =
        definitions {
            node("Loader", required = listOf("ckpt" to combo("a.safetensors")), displayName = "Load Checkpoint")
            node("Encode", required = listOf("clip" to spec("CLIP"), "text" to spec("STRING", "dynamicPrompts" to true)))
            node(
                "Sampler",
                required =
                    listOf(
                        "model" to spec("MODEL"),
                        "seed" to spec("INT", "control_after_generate" to true),
                        "steps" to spec("INT", "default" to 20),
                        "positive" to spec("CONDITIONING"),
                    ),
            )
            node("Filter", required = listOf("image" to spec("IMAGE"), "strength" to spec("FLOAT", "default" to 0.5)))
            node("Join", required = listOf("a" to spec("STRING"), "b" to spec("STRING")))
            node("LoadImage", required = listOf("image" to listOf(listOf("a.png"), mapOf("image_upload" to true))))
            node("SaveImage", required = listOf("images" to spec("IMAGE"), "filename_prefix" to spec("STRING")))
            node("Text", required = listOf("value" to spec("STRING")))
            node(
                "Generate",
                required =
                    listOf(
                        "prompt" to spec("STRING"),
                        "mode" to
                            spec(
                                "COMFY_DYNAMICCOMBO_V3",
                                "options" to
                                    listOf(
                                        mapOf("key" to "on", "inputs" to mapOf("required" to mapOf("temperature" to spec("FLOAT"), "top_k" to spec("INT")))),
                                        mapOf("key" to "off", "inputs" to mapOf("required" to emptyMap<String, Any?>())),
                                    ),
                            ),
                        "images" to spec("COMFY_AUTOGROW_V3", "template" to emptyMap<String, Any?>()),
                    ),
            )
            node("WebcamCapture", required = listOf("image" to spec("WEBCAM")))
        }

    private val image = listOf(output("IMAGE", "IMAGE"))

    private fun convert(options: PromptOptions = PromptOptions(), build: GraphBuilder.() -> Unit): ConversionResult =
        PromptBuilder(definitions, options).build(workflow(build))

    /** Converts and requires a clean result: a prompt and no warnings. */
    private fun prompt(options: PromptOptions = PromptOptions(), build: GraphBuilder.() -> Unit): JsonObject {
        val result = convert(options, build)
        assertEquals(emptyList(), result.warnings)
        return result.promptOrFail()
    }

    /** Always picks the same option, so tests of random choices are repeatable. */
    private class Pick(private val index: Int) : Random() {
        override fun nextBits(bitCount: Int): Int = index

        override fun nextInt(until: Int): Int = index
    }

    @Test
    fun aWholeNodeEntryHasInputsClassAndMeta() {
        val prompt =
            prompt {
                node(1, "Loader", outputs = listOf(output("MODEL", "MODEL")), widgets = mapOf("ckpt" to "a.safetensors"))
                node(
                    2,
                    "Sampler",
                    inputs = listOf(socket("model", "MODEL", 1), socket("positive", "CONDITIONING"), widgetSocket("seed", "INT"), widgetSocket("steps", "INT")),
                    widgets = mapOf("seed" to 5, "control_after_generate" to "randomize", "steps" to 30),
                    title = "Main pass",
                    properties = mapOf("cnr_id" to "comfy-core", "ver" to "v0.45.0", "aux_id" to "not a repo"),
                )
                link(1, 1, 0, 2, 0, "MODEL")
            }
        assertEquals(
            json(
                mapOf(
                    "1" to mapOf("inputs" to mapOf("ckpt" to "a.safetensors"), "class_type" to "Loader", "_meta" to mapOf("title" to "Load Checkpoint")),
                    "2" to
                        mapOf(
                            "inputs" to mapOf("seed" to 5, "steps" to 30, "model" to listOf("1", 0)),
                            "class_type" to "Sampler",
                            "_meta" to mapOf("title" to "Main pass", "cnr_id" to "comfy-core", "ver" to "0.45.0"),
                        ),
                ),
            ),
            prompt,
        )
    }

    @Test
    fun dynamicComboChildrenAndGrowingInputsAreSent() {
        val prompt =
            prompt {
                node(1, "LoadImage", outputs = image, widgets = mapOf("image" to "a.png", "upload" to "image"))
                node(
                    2,
                    "Generate",
                    inputs = listOf(socket("images.image_1", "IMAGE", 1), widgetSocket("prompt", "STRING"), widgetSocket("mode", "COMFY_DYNAMICCOMBO_V3")),
                    widgets = mapOf("prompt" to "hi", "mode" to "on", "mode.temperature" to 0.7, "mode.top_k" to 40),
                )
                link(1, 1, 0, 2, 0, "IMAGE")
            }
        assertEquals(json(mapOf("image" to "a.png")), prompt.inputsOf("1"), "the upload button is not an input")
        assertEquals(
            json(mapOf("prompt" to "hi", "mode" to "on", "mode.temperature" to 0.7, "mode.top_k" to 40, "images.image_1" to listOf("1", 0))),
            prompt.inputsOf("2"),
        )
    }

    @Test
    fun aChoiceInAPromptIsPickedAtRandomOnlyWhereTheClassAllowsIt() {
        val prompt =
            prompt(PromptOptions(random = Pick(2))) {
                node(1, "Encode", widgets = mapOf("text" to "a {red|green|blue} ball"))
                node(2, "Text", widgets = mapOf("value" to "a {red|green|blue} ball"))
            }
        assertEquals(json("a blue ball"), prompt.inputsOf("1")["text"])
        assertEquals(json("a {red|green|blue} ball"), prompt.inputsOf("2")["value"])
    }

    @Test
    fun aDateInAFileNamePrefixUsesTheClock() {
        val prompt =
            prompt(PromptOptions(now = { LocalDateTime.of(2026, 11, 12, 9, 5, 7) })) {
                node(1, "SaveImage", widgets = mapOf("filename_prefix" to "%date:yyyy-MM-dd_hh-mm-ss%/shot"))
            }
        assertEquals(json("2026-11-12_09-05-07/shot"), prompt.inputsOf("1")["filename_prefix"])
    }

    @Test
    fun numbersKeepTheirExactDigits() {
        val workflow =
            Workflow.parse(
                """{"nodes":[{"id":1,"type":"Sampler","mode":0,"inputs":[],"outputs":[],"properties":{},
                   "widgets_values_named":{"seed":18446744073709551615,"steps":1e+21}}],"links":[],"version":0.4}""",
            )
        val text = JsonText.write(PromptBuilder(definitions).build(workflow).promptOrFail())
        assertTrue("\"seed\":18446744073709551615" in text, text)
        assertTrue("\"steps\":1e+21" in text, text)
    }

    @Test
    fun aListValueIsBoxedSoItIsNotTakenForALink() {
        val prompt = prompt { node(1, "Text", widgets = mapOf("value" to listOf("7", 0))) }
        assertEquals(json(mapOf("__value__" to listOf("7", 0))), prompt.inputsOf("1")["value"])
    }

    @Test
    fun nodesAreListedTheWayAJavaScriptObjectListsThem() {
        val prompt =
            prompt {
                subgraph("sg", outputs = listOf("out" to "STRING")) {
                    node(21, "Text", outputs = listOf(output("STRING", "STRING")), widgets = mapOf("value" to "x"))
                    link(101, 21, 0, -20, 0, "STRING")
                }
                node(7, "sg", outputs = listOf(output("out", "STRING")))
                node(10, "Text", widgets = mapOf("value" to "ten"))
                node(2, "Text", widgets = mapOf("value" to "two"))
            }
        assertEquals(listOf("2", "10", "7:21"), prompt.keys.toList())
    }

    // region Copies embedded in images and history, which leave out unconnected widget inputs

    @Test
    fun aValueTypedOnASubgraphInstanceIsFoundWithoutItsInputSlot() {
        val prompt =
            prompt {
                subgraph("sg", inputs = listOf("clip" to "CLIP", "text" to "STRING"), outputs = listOf("out" to "CONDITIONING")) {
                    node(
                        21,
                        "Encode",
                        inputs = listOf(socket("clip", "CLIP", 101), widgetSocket("text", "STRING", 102)),
                        outputs = listOf(output("CONDITIONING", "CONDITIONING")),
                        widgets = mapOf("text" to "inner"),
                    )
                    link(101, -10, 0, 21, 0, "CLIP")
                    link(102, -10, 1, 21, 1, "STRING")
                    link(103, 21, 0, -20, 0, "CONDITIONING")
                }
                node(1, "Loader", outputs = listOf(output("MODEL", "MODEL"), output("CLIP", "CLIP")), widgets = mapOf("ckpt" to "a.safetensors"))
                // The "text" slot is gone; only its value remains.
                node(7, "sg", inputs = listOf(socket("clip", "CLIP", 1)), outputs = listOf(output("out", "CONDITIONING")), widgets = mapOf("text" to "a castle"))
                link(1, 1, 1, 7, 0, "CLIP")
            }
        assertEquals(json(mapOf("text" to "a castle", "clip" to listOf("1", 1))), prompt.inputsOf("7:21"))
    }

    @Test
    fun aBypassedNodeIsJudgedByItsFullInputList() {
        val prompt =
            prompt {
                node(1, "Text", outputs = listOf(output("STRING", "STRING")), widgets = mapOf("value" to "source"))
                // Live, this node has inputs a and b. The copy lists only b, because a is unconnected.
                // The input opposite the output is still a, so nothing is passed on.
                node(
                    2,
                    "Join",
                    inputs = listOf(widgetSocket("b", "STRING", 1)),
                    outputs = listOf(output("STRING", "STRING")),
                    widgets = mapOf("a" to "", "b" to ""),
                    mode = NodeMode.BYPASS,
                )
                node(3, "Text", inputs = listOf(widgetSocket("value", "STRING", 2)), widgets = mapOf("value" to "own value"))
                link(1, 1, 0, 2, 0, "STRING")
                link(2, 2, 0, 3, 0, "STRING")
            }
        assertEquals(json("own value"), prompt.inputsOf("3")["value"])
    }

    // endregion
    // region Old files with widget values only as a list

    @Test
    fun positionalValuesAreMatchedToWidgets() {
        val prompt =
            prompt {
                node(1, "Sampler", positional = listOf(5, "randomize", 30))
                node(2, "LoadImage", positional = listOf("a.png"))
                node(3, "LoadImage", positional = listOf("b.png", "image"))
            }
        assertEquals(json(mapOf("seed" to 5, "steps" to 30)), prompt.inputsOf("1"))
        assertEquals(json(mapOf("image" to "a.png")), prompt.inputsOf("2"))
        assertEquals(json(mapOf("image" to "b.png")), prompt.inputsOf("3"))
    }

    @Test
    fun positionalValuesThatDoNotFitAreRefused() {
        val problems = convert { node(1, "Sampler", positional = listOf(5, 30)) }.problemsOrFail()
        assertEquals(listOf(Kind.AMBIGUOUS_WIDGET_VALUES), problems.map { it.kind })
        assertEquals("1", problems.single().nodeId)
    }

    // endregion
    // region Refusals

    @Test
    fun aNodeTheServerDoesNotHaveIsRefusedByName() {
        val problem = convert { node(3, "Fast Groups Bypasser (rgthree)") }.problemsOrFail().single()
        assertEquals(Kind.UNKNOWN_NODE_TYPE, problem.kind)
        assertEquals("3", problem.nodeId)
        assertTrue("Fast Groups Bypasser (rgthree)" in problem.message, problem.message)
    }

    @Test
    fun aMutedUnknownNodeDoesNotMatter() {
        val prompt =
            prompt {
                node(3, "Fast Groups Bypasser (rgthree)", mode = NodeMode.NEVER)
                node(4, "Text", widgets = mapOf("value" to "x"))
            }
        assertEquals(listOf("4"), prompt.keys.toList())
    }

    @Test
    fun aLinkThatIsNotInTheFileIsRefused() {
        val problem = convert { node(1, "Sampler", inputs = listOf(socket("model", "MODEL", 99)), widgets = mapOf("seed" to 1, "steps" to 1)) }.problemsOrFail().single()
        assertEquals(Kind.BROKEN_LINK, problem.kind)
        assertTrue("link 99" in problem.message, problem.message)
    }

    @Test
    fun aLoopOfBypassedNodesIsRefused() {
        val problems =
            convert {
                node(1, "Filter", inputs = listOf(socket("image", "IMAGE", 2)), outputs = image, mode = NodeMode.BYPASS)
                node(2, "Filter", inputs = listOf(socket("image", "IMAGE", 1)), outputs = image, mode = NodeMode.BYPASS)
                node(3, "SaveImage", inputs = listOf(socket("images", "IMAGE", 3)), widgets = mapOf("filename_prefix" to "x"))
                link(1, 1, 0, 2, 0, "IMAGE")
                link(2, 2, 0, 1, 0, "IMAGE")
                link(3, 1, 0, 3, 0, "IMAGE")
            }.problemsOrFail()
        assertEquals(listOf(Kind.CIRCULAR_REFERENCE), problems.map { it.kind })
    }

    @Test
    fun aSubgraphThatContainsItselfIsRefused() {
        val problems =
            convert {
                subgraph("sg") { node(21, "sg") }
                node(7, "sg")
            }.problemsOrFail()
        assertEquals(listOf(Kind.CIRCULAR_REFERENCE), problems.map { it.kind })
    }

    @Test
    fun aNodeThatCapturesFromTheDesktopIsRefused() {
        val problem = convert { node(1, "WebcamCapture") }.problemsOrFail().single()
        assertEquals(Kind.NEEDS_DESKTOP, problem.kind)
    }

    @Test
    fun widgetsExposedInTheOldProxyFormAreRefused() {
        val problems =
            convert {
                subgraph("sg") { node(21, "Text", widgets = mapOf("value" to "x")) }
                node(7, "sg", properties = mapOf("proxyWidgets" to listOf(listOf("21", "value"))))
            }.problemsOrFail()
        assertEquals(listOf(Kind.UNSUPPORTED), problems.map { it.kind })
    }

    // endregion
    // region Warnings

    @Test
    fun anExtensionWidgetTheServerDoesNotDeclareIsSentWithAWarning() {
        val result = convert { node(1, "Filter", widgets = mapOf("strength" to 1, "mystery" to "x")) }
        assertEquals(json(mapOf("strength" to 1, "mystery" to "x")), result.promptOrFail().inputsOf("1"))
        assertEquals(listOf(Kind.UNDECLARED_WIDGET), result.warnings.map { it.kind })
        assertFalse(result.warnings.single().kind.blocking)
    }

    @Test
    fun aWidgetAddedToTheClassAfterTheSaveGetsItsDefault() {
        val result =
            convert {
                node(1, "Filter", widgets = emptyMap())
                node(2, "Sampler", widgets = mapOf("seed" to 9, "control_after_generate" to "fixed"))
            }
        val prompt = result.promptOrFail()
        assertEquals(json(mapOf("strength" to 0.5)), prompt.inputsOf("1"))
        assertEquals(json(mapOf("seed" to 9, "steps" to 20)), prompt.inputsOf("2"))
        assertEquals(listOf(Kind.DEFAULT_USED, Kind.DEFAULT_USED), result.warnings.map { it.kind })
    }

    // endregion

    @Test
    fun theClassesAWorkflowNeedsAreListed() {
        val workflow =
            workflow {
                subgraph("sg") { node(21, "Encode") }
                node(7, "sg")
                node(1, "Loader")
                node(2, "Reroute")
            }
        assertEquals(setOf("Encode", "Loader", "Reroute"), workflow.nodeTypes())
    }

    @Test
    fun anApiFormatFileIsRejectedWithAClearMessage() {
        val error = runCatching { Workflow.parse("""{"1":{"class_type":"KSampler","inputs":{}}}""") }.exceptionOrNull()
        assertTrue(error is WorkflowFormatException, "$error")
        assertTrue("API format" in error.message.orEmpty(), error.message)
    }
}
