package dev.rulz.comfy.core.workflow

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

class PastRunTest {
    private val defs =
        definitions {
            node("CLIPTextEncode", required = listOf("clip" to spec("CLIP"), "text" to spec("STRING", "multiline" to true)), outputs = listOf("CONDITIONING"))
            node(
                "KSampler",
                required = listOf("positive" to spec("CONDITIONING"), "seed" to spec("INT", "min" to 0, "max" to 1000, "control_after_generate" to true), "steps" to spec("INT", "min" to 1, "max" to 100)),
                outputs = listOf("LATENT"),
            )
            node("LoraLoaderModelOnly", required = listOf("lora_name" to combo("one.safetensors", "two.safetensors"), "strength_model" to spec("FLOAT")), outputs = listOf("MODEL"))
            node("LoadImageBatchHEIC", required = listOf("image" to listOf(listOf("a.png", "b.png", "c.png"), mapOf("image_upload" to true))), outputs = listOf("IMAGE"))
            node("Dyn", required = listOf("mode" to spec("COMFY_DYNAMICCOMBO_V3")), outputs = listOf("INT"))
            node("Blur", required = listOf("radius" to spec("INT")), outputs = listOf("IMAGE"))
        }

    private fun graph(
        text: String = "a cat",
        seed: Any = 5,
        control: String = "randomize",
        steps: Int = 20,
        loraMode: Int = NodeMode.BYPASS,
        strength: Double = 0.8,
        image: String = "a.png",
        queue: List<String>? = null,
        dyn: String = "x",
        extra: GraphBuilder.() -> Unit = {},
    ) = workflow {
        node(1, "CLIPTextEncode", inputs = listOf(socket("clip", "CLIP")), outputs = listOf(output("CONDITIONING", "CONDITIONING")), widgets = mapOf("text" to text))
        node(2, "KSampler", inputs = listOf(socket("positive", "CONDITIONING", 1)), widgets = linkedMapOf("seed" to seed, "control_after_generate" to control, "steps" to steps))
        node(3, "LoraLoaderModelOnly", widgets = mapOf("lora_name" to "one.safetensors", "strength_model" to strength), mode = loraMode)
        node(4, "LoadImageBatchHEIC", widgets = mapOf("image" to image), properties = if (queue == null) emptyMap() else mapOf("rulz_queue" to queue, "rulz_spent" to false))
        node(5, "Dyn", widgets = mapOf("mode" to dyn))
        link(1, 1, 0, 2, 0, "CONDITIONING")
        extra()
    }

    private fun key(node: Int, name: String) = ValueKey(null, node.toString(), name)

    @Test
    fun onlyTheValuesThatDifferBecomePhoneValues() {
        val past = graph(text = "a dog", seed = 77, steps = 20)
        val result = PastRun.values(graph(), past, defs)
        assertEquals(mapOf(key(1, "text") to JsonPrimitive("a dog"), key(2, "seed") to JsonPrimitive(77)), result.values)
        assertEquals(0, result.newNodes)
        assertTrue(result.notSettable.isEmpty())
    }

    @Test
    fun aRunWithTheSameValuesNeedsNoPhoneValues() {
        assertTrue(PastRun.values(graph(seed = 7), graph(seed = 7.0), defs).values.isEmpty(), "7 and 7.0 are the same seed")
    }

    @Test
    fun aNodeThatWasOnIsSwitchedOnAndItsValuesFollow() {
        val past = graph(loraMode = NodeMode.ALWAYS, strength = 0.35, control = "fixed")
        val result = PastRun.values(graph(), past, defs)
        assertEquals(JsonPrimitive(NodeMode.ALWAYS), result.values[ValueKey.mode(null, "3")])
        assertEquals(JsonPrimitive(0.35), result.values[key(3, "strength_model")], "a bypassed node has no fields until it is on")
        assertEquals(JsonPrimitive("fixed"), result.values[key(2, "control_after_generate")])
    }

    @Test
    fun theReusedValuesGiveThePromptOfThePastRun() {
        val past = graph(text = "a dog", seed = 77, steps = 9, loraMode = NodeMode.ALWAYS, strength = 0.35)
        val server = graph()
        val values = PastRun.values(server, past, defs).values
        val rebuilt = Workflow.parse(WorkflowEditor.apply(server.source, values))
        assertEquals(PromptBuilder(defs).build(past).promptOrFail(), PromptBuilder(defs).build(rebuilt).promptOrFail())
    }

    @Test
    fun nodesTheDesktopAddedOrReplacedSinceKeepTheFilesValues() {
        // Today's file has a new node 9, and node 5 is now another class.
        val server =
            workflow {
                node(1, "CLIPTextEncode", inputs = listOf(socket("clip", "CLIP")), widgets = mapOf("text" to "a cat"))
                node(5, "Blur", widgets = mapOf("radius" to 3))
                node(9, "Blur", widgets = mapOf("radius" to 4))
            }
        val result = PastRun.values(server, graph(text = "a dog"), defs)
        assertEquals(mapOf(key(1, "text") to JsonPrimitive("a dog")), result.values)
        assertEquals(2, result.newNodes)
    }

    @Test
    fun theImageBatchListComesBackWithItsImage() {
        val past = graph(image = "b.png", queue = listOf("b.png", "c.png"))
        val result = PastRun.values(graph(image = "a.png", queue = listOf("a.png")), past, defs)
        assertEquals(JsonPrimitive("b.png"), result.values[key(4, "image")])
        assertEquals(JsonArray(listOf(JsonPrimitive("b.png"), JsonPrimitive("c.png"))), result.values[ImageBatch.queueKey(null, "4")])
        // Same image, another list: the image is stored too, so the three values stay one state.
        val sameImage = PastRun.values(graph(image = "a.png", queue = listOf("a.png")), graph(image = "a.png", queue = listOf("a.png", "b.png")), defs)
        assertEquals(setOf("image", "rulz_queue", "rulz_spent"), sameImage.values.keys.map { it.name }.toSet())
        assertTrue(PastRun.values(graph(queue = listOf("a.png")), graph(queue = listOf("a.png")), defs).values.isEmpty())
        // A past run without a list clears the one the file has now.
        val cleared = PastRun.values(graph(queue = listOf("a.png")), graph(), defs)
        assertEquals(JsonArray(emptyList()), cleared.values[ImageBatch.queueKey(null, "4")])
    }

    @Test
    fun aValueThePhoneCannotSetIsReportedNotCopied() {
        val result = PastRun.values(graph(), graph(dyn = "y"), defs)
        assertTrue(result.values.isEmpty())
        assertEquals(listOf("Dyn › mode"), result.notSettable)
    }

    @Test
    fun aComboWithoutChoicesIsStillCopied() {
        val empty = definitions { node("LoadImage", required = listOf("image" to listOf(emptyList<String>(), mapOf("image_upload" to true))), outputs = listOf("IMAGE")) }
        fun build(image: String) = workflow { node(1, "LoadImage", widgets = mapOf("image" to image)) }
        val result = PastRun.values(build("a.png"), build("b.png"), empty)
        assertEquals(mapOf(key(1, "image") to JsonPrimitive("b.png")), result.values)
        assertTrue(result.notSettable.isEmpty())
    }

    @Test
    fun aServerProblemIsPlacedOnTheFieldThatSetsThatInput() {
        val nested =
            workflow {
                subgraph("inner", inputs = listOf("steps" to "INT")) {
                    node(2, "KSampler", inputs = listOf(socket("positive", "CONDITIONING"), widgetSocket("steps", "INT", 1)), widgets = linkedMapOf("seed" to 1, "control_after_generate" to "fixed", "steps" to 20))
                    link(1, -10, 0, 2, 1, "INT")
                }
                subgraph("sg", inputs = listOf("steps" to "INT")) {
                    node(1, "CLIPTextEncode", inputs = listOf(socket("clip", "CLIP")), outputs = listOf(output("CONDITIONING", "CONDITIONING")), widgets = mapOf("text" to "a cat"))
                    node(2, "KSampler", inputs = listOf(socket("positive", "CONDITIONING", 2), widgetSocket("steps", "INT", 1)), widgets = linkedMapOf("seed" to 1, "control_after_generate" to "fixed", "steps" to 20))
                    node(3, "inner", inputs = listOf(widgetSocket("steps", "INT", 3)), widgets = mapOf("steps" to 20))
                    link(1, -10, 0, 2, 1, "INT")
                    link(2, 1, 0, 2, 0, "CONDITIONING")
                    link(3, -10, 0, 3, 0, "INT")
                }
                node(7, "sg", inputs = listOf(widgetSocket("steps", "INT")), widgets = mapOf("steps" to 12))
                node(8, "KSampler", inputs = listOf(socket("positive", "CONDITIONING")), widgets = linkedMapOf("seed" to 5, "control_after_generate" to "fixed", "steps" to 20))
                node(9, "sg", inputs = listOf(widgetSocket("steps", "INT")), widgets = mapOf("steps" to 30))
            }
        val form = WorkflowForm.build(nested, defs)
        assertEquals(ValueKey(null, "8", "seed"), form.fieldFor("8", "seed")?.key, "a top-level value")
        assertEquals(ValueKey("sg", "1", "text"), form.fieldFor("7:1", "text")?.key, "a value inside a subgraph")
        assertEquals(ValueKey("sg", "2", "seed"), form.fieldFor("7:2", "seed")?.key)
        assertEquals(ValueKey(null, "7", "steps"), form.fieldFor("7:2", "steps")?.key, "fed by the value typed on the instance")
        assertEquals(ValueKey(null, "7", "steps"), form.fieldFor("7:3:2", "steps")?.key, "the same value, through a nested instance")
        assertEquals(ValueKey(null, "9", "steps"), form.fieldFor("9:2", "steps")?.key, "a second instance of the same subgraph has its own value")
        assertEquals(ValueKey("sg", "1", "text"), form.fieldFor("9:1", "text")?.key, "inner values are stored once for all instances")
        assertEquals(null, form.fieldFor("7:2", "positive"), "fed by a link")
        assertEquals(null, form.fieldFor("8", null), "a problem with the node as a whole")
        assertEquals(null, form.fieldFor("99", "seed"))
        assertEquals(null, form.fieldFor("7", "steps"), "the instance itself is never a node of the prompt")
    }

    @Test
    fun valuesInsideASubgraphAndOnItsInstanceAreCopied() {
        fun build(inner: String, promoted: Int, instanceMode: Int = NodeMode.ALWAYS) =
            workflow {
                subgraph("sg", inputs = listOf("steps" to "INT")) {
                    node(1, "CLIPTextEncode", inputs = listOf(socket("clip", "CLIP")), outputs = listOf(output("CONDITIONING", "CONDITIONING")), widgets = mapOf("text" to inner))
                    node(2, "KSampler", inputs = listOf(socket("positive", "CONDITIONING", 2), widgetSocket("steps", "INT", 1)), widgets = linkedMapOf("seed" to 1, "control_after_generate" to "fixed", "steps" to 20))
                    link(1, -10, 0, 2, 1, "INT")
                    link(2, 1, 0, 2, 0, "CONDITIONING")
                }
                node(7, "sg", inputs = listOf(widgetSocket("steps", "INT")), widgets = mapOf("steps" to promoted), mode = instanceMode)
            }
        val result = PastRun.values(build("a cat", 20, NodeMode.BYPASS), build("a dog", 12), defs)
        assertEquals(JsonPrimitive(NodeMode.ALWAYS), result.values[ValueKey.mode(null, "7")])
        assertEquals(JsonPrimitive(12), result.values[ValueKey(null, "7", "steps")])
        assertEquals(JsonPrimitive("a dog"), result.values[ValueKey("sg", "1", "text")], "found once the instance is switched on")
        assertTrue((result.values.keys.none { it.nodeId == "2" && it.name == "steps" }), "fed by the instance, so not a value of its own")
        assertTrue(result.values.values.none { it is JsonObject })
    }
}
