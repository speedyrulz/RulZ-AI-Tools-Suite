package dev.rulz.comfy.core.workflow

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive

class LayoutEngineTest {
    private val defs =
        definitions {
            node("CheckpointLoaderSimple", required = listOf("ckpt_name" to combo("sd/a.safetensors", "xl/b.safetensors")), category = "loaders", outputs = listOf("MODEL", "CLIP", "VAE"))
            node("CLIPTextEncode", required = listOf("clip" to spec("CLIP"), "text" to spec("STRING", "multiline" to true, "dynamicPrompts" to true)), category = "conditioning", outputs = listOf("CONDITIONING"))
            node("EmptyLatentImage", required = listOf("width" to spec("INT", "min" to 16, "max" to 8192, "step" to 8), "height" to spec("INT", "min" to 16, "max" to 8192, "step" to 8), "batch_size" to spec("INT", "min" to 1, "max" to 64)), category = "latent", outputs = listOf("LATENT"))
            node(
                "KSampler",
                required =
                    listOf(
                        "model" to spec("MODEL"), "positive" to spec("CONDITIONING"), "negative" to spec("CONDITIONING"), "latent_image" to spec("LATENT"),
                        "seed" to spec("INT", "min" to 0, "max" to 1000, "control_after_generate" to true),
                        "steps" to spec("INT", "min" to 1, "max" to 10000), "cfg" to spec("FLOAT", "min" to 0.0, "max" to 100.0, "step" to 0.1),
                        "sampler_name" to combo("euler", "dpm"),
                    ),
                category = "sampling", outputs = listOf("LATENT"),
            )
            node("LoraLoaderModelOnly", required = listOf("model" to spec("MODEL"), "lora_name" to combo("l/one.safetensors", "l/two.safetensors"), "strength_model" to spec("FLOAT", "min" to -10.0, "max" to 10.0)), category = "loaders", outputs = listOf("MODEL"))
            node("LoadImage", required = listOf("image" to listOf(listOf("a.png", "b.png"), mapOf("image_upload" to true))), category = "image", outputs = listOf("IMAGE"))
            node("ImageBlur", required = listOf("image" to spec("IMAGE"), "radius" to spec("INT", "min" to 1, "max" to 31), "sigma" to spec("FLOAT", "advanced" to true)), category = "image", outputs = listOf("IMAGE"))
            node("LoadImageBatchHEIC", required = listOf("image" to listOf(listOf("a.png", "b.png"), mapOf("image_upload" to true))), category = "RulZnodes", outputs = listOf("IMAGE"))
        }

    /** Loader → LoRA → sampler with positive and negative prompts, an image filter and a bypassed blur. */
    private fun graph(loraMode: Int = NodeMode.ALWAYS) =
        workflow {
            node(1, "CheckpointLoaderSimple", outputs = listOf(output("MODEL", "MODEL"), output("CLIP", "CLIP"), output("VAE", "VAE")), widgets = mapOf("ckpt_name" to "sd/a.safetensors"), pos = listOf(0, 0))
            node(2, "LoraLoaderModelOnly", inputs = listOf(socket("model", "MODEL", 1)), outputs = listOf(output("MODEL", "MODEL")), widgets = mapOf("lora_name" to "l/one.safetensors", "strength_model" to 0.8), mode = loraMode, pos = listOf(300, 0))
            node(3, "CLIPTextEncode", inputs = listOf(socket("clip", "CLIP", 2)), outputs = listOf(output("CONDITIONING", "CONDITIONING")), widgets = mapOf("text" to "a cat"), pos = listOf(300, 200))
            node(4, "CLIPTextEncode", inputs = listOf(socket("clip", "CLIP", 3)), outputs = listOf(output("CONDITIONING", "CONDITIONING")), widgets = mapOf("text" to "blurry"), pos = listOf(300, 400))
            node(5, "EmptyLatentImage", outputs = listOf(output("LATENT", "LATENT")), widgets = mapOf("width" to 512, "height" to 768, "batch_size" to 1), pos = listOf(300, 600))
            node(
                6, "KSampler",
                inputs = listOf(socket("model", "MODEL", 4), socket("positive", "CONDITIONING", 5), socket("negative", "CONDITIONING", 6), socket("latent_image", "LATENT", 7)),
                outputs = listOf(output("LATENT", "LATENT")),
                widgets = linkedMapOf("seed" to 5, "control_after_generate" to "randomize", "steps" to 20, "cfg" to 7.0, "sampler_name" to "euler"),
                pos = listOf(700, 0),
            )
            node(7, "LoadImage", outputs = listOf(output("IMAGE", "IMAGE")), widgets = mapOf("image" to "a.png"), pos = listOf(0, 500))
            node(8, "ImageBlur", inputs = listOf(socket("image", "IMAGE", 8)), outputs = listOf(output("IMAGE", "IMAGE")), widgets = mapOf("radius" to 3, "sigma" to 1.0), pos = listOf(1000, 0))
            node(9, "ImageBlur", inputs = listOf(socket("image", "IMAGE", 9)), outputs = listOf(output("IMAGE", "IMAGE")), widgets = mapOf("radius" to 5, "sigma" to 1.0), mode = NodeMode.BYPASS, pos = listOf(1000, 300))
            link(1, 1, 0, 2, 0, "MODEL")
            link(2, 1, 1, 3, 0, "CLIP")
            link(3, 1, 1, 4, 0, "CLIP")
            link(4, 2, 0, 6, 0, "MODEL")
            link(5, 3, 0, 6, 1, "CONDITIONING")
            link(6, 4, 0, 6, 2, "CONDITIONING")
            link(7, 5, 0, 6, 3, "LATENT")
            link(8, 7, 0, 8, 0, "IMAGE")
            link(9, 8, 0, 9, 0, "IMAGE")
        }

    private fun layout(workflow: Workflow, prefs: LayoutPrefs = LayoutPrefs(), server: Workflow = workflow): RunLayout =
        LayoutEngine(workflow, WorkflowForm.build(workflow, defs), defs, server).build(prefs)

    private fun RunLayout.labels(kind: SectionKind) = section(kind)?.items.orEmpty().map { it.label }

    @Test
    fun valuesLandInTheSectionsTheRulesChoose() {
        val layout = layout(graph())
        assertEquals(listOf("Inputs", "Prompt", "Settings", "Switches", "Models", "Advanced"), layout.sections.map { it.kind.title })
        assertEquals(listOf("Image"), layout.labels(SectionKind.INPUTS))
        assertEquals(listOf("Positive prompt", "Negative prompt"), layout.labels(SectionKind.PROMPT), "traced to the sampler's inputs")
        assertEquals(listOf("Seed", "Size", "Steps", "CFG", "Sampler", "Batch size"), layout.labels(SectionKind.CORE))
        assertEquals(listOf("Checkpoint"), layout.labels(SectionKind.MODELS))
        // The blur's radius is an ordinary value; its sigma is marked advanced by the server.
        assertEquals(listOf("ImageBlur"), layout.section(SectionKind.ADVANCED)!!.groups.map { it.title })

        val controls = layout.items.filterIsInstance<FieldItem>().associate { it.label to it.control }
        assertEquals(Control.SEED, controls["Seed"])
        assertEquals(Control.MEDIA, controls["Image"])
        assertEquals(Control.MODEL, controls["Checkpoint"])
        assertEquals(Control.PROMPT, controls["Positive prompt"])
        assertTrue(layout.items.single { it.label == "Size" } is SizeItem)
    }

    @Test
    fun loraLoadersAndBypassedNodesBecomeSwitches() {
        val switches = layout(graph()).section(SectionKind.SWITCHES)!!.items
        val lora = switches.single { it.origin == "2" } as ToggleItem
        assertTrue(lora.enabled)
        assertEquals("one · strength 0.8", lora.summary)
        assertEquals(listOf("LoRA", "Strength"), lora.children.map { it.label }, "a simple loader keeps its values under its switch")
        val blur = switches.single { it.origin == "9" } as ToggleItem
        assertFalse(blur.enabled)
        assertEquals(NodeMode.BYPASS, blur.offMode)
    }

    @Test
    fun switchingANodeOnFromThePhoneAddsItsValuesAndSendsIt() {
        val server = graph(loraMode = NodeMode.BYPASS)
        assertTrue(layout(server).section(SectionKind.SWITCHES)!!.items.filterIsInstance<ToggleItem>().single { it.origin == "2" }.children.isEmpty())

        val phone = Workflow.parse(WorkflowEditor.apply(server.source, mapOf(ValueKey.mode(null, "2") to JsonPrimitive(NodeMode.ALWAYS))))
        val lora = layout(phone, server = server).section(SectionKind.SWITCHES)!!.items.filterIsInstance<ToggleItem>().single { it.origin == "2" }
        assertTrue(lora.enabled)
        assertEquals(2, lora.children.size)
        assertEquals(JsonPrimitive(NodeMode.BYPASS), WorkflowEditor.valueOf(server, ValueKey.mode(null, "2")))

        val prompt = PromptBuilder(defs).build(phone).promptOrFail()
        assertEquals(from("2", 0), prompt.inputsOf("6")["model"], "the sampler now takes the model through the LoRA")
    }

    @Test
    fun userPreferencesPinHideRenameAndMove() {
        val base = layout(graph())
        val steps = base.items.single { it.label == "Steps" }.id
        val cfg = base.items.single { it.label == "CFG" }.id
        val radius = base.items.single { it.label == "Radius" }.id
        val loraName = (base.items.single { it.origin == "2" } as ToggleItem).children.first().id

        val arranged = layout(graph(), LayoutPrefs(pinned = listOf(radius, loraName), hidden = setOf(cfg), renamed = mapOf(steps to "Quality"), moved = mapOf(steps to SectionKind.PROMPT)))
        assertEquals(listOf("Radius", "LoRA"), arranged.labels(SectionKind.PINNED), "pins keep their order, and a switch's value can be pinned on its own")
        assertEquals(listOf("CFG"), arranged.labels(SectionKind.HIDDEN))
        assertTrue("Quality" in arranged.labels(SectionKind.PROMPT))
        assertEquals("Steps", arranged.items.single { it.id == steps }.defaultLabel)
        assertEquals(listOf("Strength"), (arranged.items.single { it.origin == "2" } as ToggleItem).children.map { it.label })
        assertEquals(listOf("Sigma"), arranged.labels(SectionKind.ADVANCED), "the pinned radius left its group")
    }

    @Test
    fun appModePinsFromTheWorkflowComeFirst() {
        val source = graph().source
        val withPins = kotlinx.serialization.json.JsonObject(source + ("extra" to json(mapOf("linearData" to mapOf("inputs" to listOf(listOf("6", "steps")))))))
        val pinned = layout(Workflow.parse(withPins))
        assertEquals(listOf("Steps"), pinned.labels(SectionKind.PINNED))
        val id = pinned.items.single { it.label == "Steps" }.id
        assertTrue(layout(Workflow.parse(withPins), LayoutPrefs(unpinned = setOf(id))).section(SectionKind.PINNED) == null)
    }

    @Test
    fun twoSamplersSplitTheSettingsIntoStages() {
        val workflow =
            workflow {
                node(1, "EmptyLatentImage", outputs = listOf(output("LATENT", "LATENT")), widgets = mapOf("width" to 512, "height" to 512, "batch_size" to 1), pos = listOf(0, 0))
                node(2, "KSampler", inputs = listOf(socket("latent_image", "LATENT", 1)), outputs = listOf(output("LATENT", "LATENT")), widgets = linkedMapOf("seed" to 1, "control_after_generate" to "fixed", "steps" to 20, "cfg" to 7.0, "sampler_name" to "euler"), pos = listOf(300, 0))
                node(3, "KSampler", inputs = listOf(socket("latent_image", "LATENT", 2)), outputs = listOf(output("LATENT", "LATENT")), widgets = linkedMapOf("seed" to 2, "control_after_generate" to "fixed", "steps" to 8, "cfg" to 3.0, "sampler_name" to "dpm"), pos = listOf(700, 0))
                link(1, 1, 0, 2, 3, "LATENT")
                link(2, 2, 0, 3, 3, "LATENT")
            }
        val core = layout(workflow).section(SectionKind.CORE)!!
        assertEquals(listOf("Stage 1", "Stage 2"), core.groups.map { it.title })
        assertEquals(listOf("Seed", "Size", "Steps", "CFG", "Sampler", "Batch size"), core.groups[0].items.map { it.label })
        assertEquals(listOf("2.steps", "3.steps"), core.items.filter { it.label == "Steps" }.map { it.origin })
    }

    @Test
    fun anImageBatchAddsLikeTheDesktop() {
        val workflow =
            workflow {
                node(1, "LoadImageBatchHEIC", widgets = mapOf("image" to "a.png"), properties = mapOf("rulz_queue" to listOf("a.png")))
            }
        val form = WorkflowForm.build(workflow, defs)
        assertEquals(Control.IMAGE_BATCH, (LayoutEngine(workflow, form, defs).build().items.single() as FieldItem).control)

        val added = ImageBatch.add(workflow, null, "1", listOf("b.png", "c.png"))
        assertEquals(JsonArray(listOf("a.png", "b.png", "c.png").map(::JsonPrimitive)), added[ImageBatch.queueKey(null, "1")])
        assertEquals(JsonPrimitive("a.png"), added[ValueKey(null, "1", "image")], "the head of the list stays selected")

        // Once the last image has run, new images replace the list.
        val spent = Workflow.parse(WorkflowEditor.apply(workflow.source, AfterQueue.changes(workflow, form)))
        assertTrue(ImageBatch.isSpent(spent, null, "1"))
        val replaced = ImageBatch.add(spent, null, "1", listOf("z.png"))
        assertEquals(JsonArray(listOf(JsonPrimitive("z.png"))), replaced[ImageBatch.queueKey(null, "1")])
        assertEquals(JsonPrimitive("z.png"), replaced[ValueKey(null, "1", "image")])
    }

    @Test
    fun aModeIsWrittenAndReadBack() {
        val source = graph().source
        val key = ValueKey.mode(null, "9")
        val patched = Workflow.parse(WorkflowEditor.apply(source, mapOf(key to JsonPrimitive(NodeMode.ALWAYS))))
        assertEquals(NodeMode.ALWAYS, patched.root.node("9")!!.mode)
        assertNotNull(WorkflowForm.build(patched, defs).sections.firstOrNull { "9" in it.nodeIds }, "the switched-on node's values are offered")
    }

    @Test
    fun namesAreMadeReadable() {
        assertEquals("Strength model", LayoutEngine.pretty("strength_model"))
        assertEquals("Max shift", LayoutEngine.pretty("maxShift"))
        assertTrue(LayoutEngine.isModelList(listOf(JsonPrimitive("None"), JsonPrimitive("a/b.safetensors"))))
        assertFalse(LayoutEngine.isModelList(listOf(JsonPrimitive("euler"), JsonPrimitive("dpm"))))
        assertEquals("flux", LayoutEngine.folderOf("flux/x.gguf"))
    }
}
