package dev.rulz.comfy.core.workflow

import java.io.File
import java.time.LocalDateTime
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.test.fail
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import org.junit.Assume.assumeTrue

class WorkflowFormTest {
    private val sampler =
        definitions {
            node(
                "Sampler",
                required =
                    listOf(
                        "model" to spec("MODEL"),
                        "seed" to spec("INT", "min" to 0, "max" to 100, "control_after_generate" to true),
                        "cfg" to spec("FLOAT", "min" to 0.0, "max" to 10.0, "step" to 0.5),
                        "sampler" to combo("euler", "dpm", "ddim"),
                        "text" to spec("STRING", "multiline" to true),
                        "denoise" to spec("BOOLEAN"),
                    ),
            )
            node("Loader", required = listOf("name" to combo("a.safetensors", "b.safetensors")))
        }

    private fun samplerWidgets(seed: Any = 5, control: String = "increment") =
        linkedMapOf<String, Any?>("seed" to seed, "control_after_generate" to control, "cfg" to 7.0, "sampler" to "euler", "text" to "hi", "denoise" to true)

    @Test
    fun everyUnlinkedWidgetOfAnActiveNodeIsAField() {
        val workflow =
            workflow {
                node(1, "Loader", outputs = listOf(output("MODEL", "MODEL")), widgets = mapOf("name" to "a.safetensors"))
                node(2, "Sampler", inputs = listOf(socket("model", "MODEL", 1), widgetSocket("cfg", "FLOAT", 3)), widgets = samplerWidgets(), title = "My sampler")
                node(3, "Loader", widgets = mapOf("name" to "b.safetensors"), mode = NodeMode.BYPASS)
                node(4, "Loader", widgets = mapOf("name" to "b.safetensors"), mode = NodeMode.NEVER)
                link(1, 1, 0, 2, 0, "MODEL")
                link(3, 9, 0, 2, 1, "FLOAT")
            }
        val form = WorkflowForm.build(workflow, sampler)
        assertEquals(listOf("Loader", "My sampler"), form.sections.map { it.title })
        val fields = form.sections[1].fields
        assertEquals(listOf("seed", "sampler", "text", "denoise"), fields.map { it.name }, "cfg is fed by a link; the control widget is not a field of its own")
        assertEquals(
            listOf(FieldKind.INT, FieldKind.COMBO, FieldKind.MULTILINE_TEXT, FieldKind.BOOLEAN),
            fields.map { it.kind },
        )
        assertEquals(ValueKey(null, "2", "control_after_generate"), fields[0].control)
        assertNull(fields[1].control)
    }

    @Test
    fun valuesTypedOnASubgraphInstanceAreFieldsWithTheInnerDefinition() {
        val workflow =
            workflow {
                subgraph("inner", inputs = listOf("noise" to "INT")) {
                    node(10, "Sampler", inputs = listOf(widgetSocket("seed", "INT", 50)), widgets = samplerWidgets(control = "randomize"))
                    link(50, -10, 0, 10, 0, "INT")
                }
                node(7, "inner", inputs = listOf(mapOf("name" to "noise", "type" to "INT", "widget" to mapOf("name" to "noise"), "link" to null)), widgets = mapOf("noise" to 42))
            }
        val form = WorkflowForm.build(workflow, sampler)
        assertEquals(listOf("inner", "inner › Sampler"), form.sections.map { it.title })
        val promoted = form.sections[0].fields.single()
        assertEquals(ValueKey(null, "7", "noise"), promoted.key)
        assertEquals(FieldKind.INT, promoted.kind)
        assertEquals(ValueKey("inner", "10", "control_after_generate"), promoted.control, "the control mode lives on the inner widget")
        assertEquals(listOf("7:10"), form.sections[1].nodeIds)
        assertTrue(promoted.promoted)
        assertTrue("seed" !in form.sections[1].fields.map { it.name }, "the inner seed is fed from the instance")
    }

    @Test
    fun aValueOnAnInstanceThatIsOnlyInTheOldListFormIsShownReadOnly() {
        val workflow =
            workflow {
                subgraph("inner", inputs = listOf("noise" to "INT")) {
                    node(10, "Sampler", inputs = listOf(widgetSocket("seed", "INT", 50)), widgets = samplerWidgets(control = "randomize"))
                    link(50, -10, 0, 10, 0, "INT")
                }
                node(7, "inner", inputs = listOf(mapOf("name" to "noise", "type" to "INT", "widget" to mapOf("name" to "noise"), "link" to null)), positional = listOf(42))
            }
        val promoted = WorkflowForm.build(workflow, sampler).sections[0].fields.single()
        assertEquals(JsonPrimitive(42), promoted.savedValue)
        assertEquals(FieldKind.READ_ONLY, promoted.kind, "it cannot be written back by name, so it must not look editable")
        assertNull(promoted.spec)
        assertNull(promoted.control, "and its seed must not be moved on after a run either")
        // What made it unsafe to offer: writing it changes nothing in the file.
        assertEquals(workflow.source, WorkflowEditor.apply(workflow.source, mapOf(promoted.key to JsonPrimitive(7))))
    }

    @Test
    fun aMinimumAboveTheMaximumEndsAtTheMaximumAsOnTheDesktop() {
        // No declared maximum means 2048, which is below this minimum.
        val odd = InputSpec("n", InputSpec.INT, JsonObject(mapOf("min" to JsonPrimitive(5000))), false, null)
        for (mode in listOf("increment", "decrement", "randomize")) {
            assertEquals(JsonPrimitive(2048), ValueControl.next(odd, JsonPrimitive(6000), mode, Random(1)), mode)
        }
    }

    @Test
    fun editsGoIntoBothValueListsAndIntoThePrompt() {
        val workflow =
            workflow {
                node(2, "Sampler", widgets = samplerWidgets())
            }
        val edited = WorkflowEditor.apply(workflow.source, mapOf(ValueKey(null, "2", "sampler") to JsonPrimitive("dpm")))
        val node = (edited["nodes"] as JsonArray)[0] as JsonObject
        assertEquals(JsonPrimitive("dpm"), (node["widgets_values_named"] as JsonObject)["sampler"])
        assertEquals(JsonPrimitive("dpm"), (node["widgets_values"] as JsonArray)[3])
        val prompt = PromptBuilder(sampler).build(Workflow.parse(edited)).promptOrFail()
        assertEquals(JsonPrimitive("dpm"), prompt.inputsOf("2")["sampler"])
        assertEquals(workflow.source, WorkflowEditor.apply(workflow.source, emptyMap()))
    }

    @Test
    fun seedsMoveOnAfterEachRunTheWayTheDesktopMovesThem() {
        fun after(seed: Any, mode: String): JsonElement? {
            val workflow = workflow { node(2, "Sampler", widgets = samplerWidgets(seed, mode)) }
            return AfterQueue.changes(workflow, WorkflowForm.build(workflow, sampler), Random(1))[ValueKey(null, "2", "seed")]
        }
        assertEquals(JsonPrimitive(6), after(5, "increment"))
        assertEquals(JsonPrimitive(4), after(5, "decrement"))
        assertEquals(JsonPrimitive(100), after(100, "increment"), "kept inside the widget's limits")
        assertEquals(JsonPrimitive(0), after(0, "decrement"))
        assertNull(after(5, "fixed"))
        val random = after(5, "randomize")!!.jsonPrimitive.long
        assertTrue(random in 0..99)
    }

    @Test
    fun hugeSeedsAreKeptInsideTheFrontendsSafeRange() {
        val big = definitions { node("Seed", required = listOf("seed" to spec("INT", "min" to 0, "max" to "18446744073709551615".toBigInteger()))) }
        val workflow = Workflow.parse("""{"nodes":[{"id":1,"type":"Seed","mode":0,"inputs":[],"outputs":[],"widgets_values":[18446744073709551615,"increment"],"widgets_values_named":{"seed":18446744073709551615,"control_after_generate":"increment"}}],"links":[]}""")
        val next = AfterQueue.changes(workflow, WorkflowForm.build(workflow, big))[ValueKey(null, "1", "seed")]
        assertEquals(JsonPrimitive(1125899906842624L), next)
    }

    @Test
    fun combosStepThroughTheirChoices() {
        val choices = InputSpec("c", InputSpec.COMBO, JsonObject(emptyMap()), false, listOf("a", "b", "c").map(::JsonPrimitive))
        val r = Random(0)
        assertEquals(JsonPrimitive("b"), ValueControl.next(choices, JsonPrimitive("a"), "increment", r))
        assertEquals(JsonPrimitive("c"), ValueControl.next(choices, JsonPrimitive("c"), "increment", r))
        assertEquals(JsonPrimitive("a"), ValueControl.next(choices, JsonPrimitive("c"), "increment-wrap", r))
        assertEquals(JsonPrimitive("a"), ValueControl.next(choices, JsonPrimitive("zzz"), "increment", r), "an unknown value starts from the top")
        assertEquals(JsonPrimitive("c"), ValueControl.next(choices, JsonPrimitive("a"), "increment", r, filter = "/^c/"))
    }

    @Test
    fun theImageBatchNodeMovesToItsNextImage() {
        val defs = definitions { node("LoadImageBatchHEIC", required = listOf("image" to combo("one.png", "two.png", "three.png"))) }
        fun batch(queue: List<String>) =
            workflow {
                node(1, "LoadImageBatchHEIC", widgets = mapOf("image" to queue.firstOrNull()), properties = mapOf("rulz_queue" to queue))
            }

        val three = batch(listOf("one.png", "two.png", "three.png"))
        val changes = AfterQueue.changes(three, WorkflowForm.build(three, defs))
        assertEquals(json(listOf("two.png", "three.png")), changes[ValueKey(null, "1", "rulz_queue", ValueKey.Kind.PROPERTY)])
        assertEquals(JsonPrimitive("two.png"), changes[ValueKey(null, "1", "image")])

        val edited = Workflow.parse(WorkflowEditor.apply(three.source, changes))
        assertEquals(JsonPrimitive("two.png"), WorkflowEditor.valueOf(edited, ValueKey(null, "1", "image")))

        val last = batch(listOf("three.png"))
        assertEquals(
            mapOf(ValueKey(null, "1", "rulz_spent", ValueKey.Kind.PROPERTY) to JsonPrimitive(true)),
            AfterQueue.changes(last, WorkflowForm.build(last, defs)),
        )
    }

    // region Every field of every recorded workflow reaches the prompt

    private val json = Json { isLenient = true }
    private val fixtures = File(System.getProperty("comfy.fixtures") ?: "../fixtures")
    private val fixed = PromptOptions(random = Random(0), now = { LocalDateTime.of(2026, 1, 2, 3, 4, 5) })

    /** A primitive that feeds the seed of node 2, as "convert widget to input" on the desktop makes it. */
    private fun primitiveSeed(control: String, targetMode: Int = NodeMode.ALWAYS) =
        workflow {
            node(1, "PrimitiveNode", outputs = listOf(output("INT", "INT")), widgets = linkedMapOf("value" to 42, "control_after_generate" to control))
            node(2, "Sampler", inputs = listOf(socket("model", "MODEL"), widgetSocket("seed", "INT", 1)), widgets = samplerWidgets(), mode = targetMode)
            link(1, 1, 0, 2, 1, "INT")
        }

    @Test
    fun aSeedFromAPrimitiveNodeIsAFieldAndMovesOnAfterEachRun() {
        val workflow = primitiveSeed("increment")
        val form = WorkflowForm.build(workflow, sampler)
        val seed = form.fields.first()
        assertEquals("seed", seed.name)
        assertEquals(ValueKey(null, "1", "value"), seed.key)
        assertEquals(ValueKey(null, "1", "control_after_generate"), seed.control)
        assertEquals(1, form.fields.count { it.name == "seed" }, "the sampler's own seed is fed by the link")
        assertEquals("seed", form.fieldFor("2", "seed")?.name, "a problem the server has with the sampler's seed goes on the primitive's value")
        assertNull(form.fieldFor("3", "seed"))

        val next = AfterQueue.changes(workflow, form)
        assertEquals(mapOf(seed.key to JsonPrimitive(43)), next)
        val second = Workflow.parse(WorkflowEditor.apply(workflow.source, next))
        assertEquals(JsonPrimitive(43), PromptBuilder(sampler).build(second).promptOrFail().inputsOf("2")["seed"])
    }

    @Test
    fun aPrimitiveInsideASubgraphFindsItsTargetInEveryInstance() {
        val workflow =
            workflow {
                node(7, "sub")
                node(8, "sub")
                subgraph("sub") {
                    node(1, "PrimitiveNode", outputs = listOf(output("INT", "INT")), widgets = linkedMapOf("value" to 42, "control_after_generate" to "fixed"))
                    node(2, "Sampler", inputs = listOf(widgetSocket("seed", "INT", 1)), widgets = samplerWidgets())
                    link(1, 1, 0, 2, 0, "INT")
                }
            }
        val form = WorkflowForm.build(workflow, sampler)
        assertEquals(ValueKey("sub", "1", "value"), form.fieldFor("7:2", "seed")?.key)
        assertEquals(ValueKey("sub", "1", "value"), form.fieldFor("8:2", "seed")?.key)
        assertNull(form.fieldFor("2", "seed"))
    }

    @Test
    fun aPrimitiveThatFeedsNothingThatRunsIsNotShown() {
        assertTrue(WorkflowForm.build(primitiveSeed("randomize", targetMode = NodeMode.NEVER), sampler).fields.isEmpty())
    }

    @Test
    fun aValueEditedWhileTheRunWasBeingSentIsKept() {
        val sent = workflow { node(1, "Sampler", widgets = samplerWidgets(5)) }
        val form = WorkflowForm.build(sent, sampler)
        val seed = ValueKey(null, "1", "seed")
        assertEquals(mapOf(seed to JsonPrimitive(6)), AfterQueue.changes(workflow { node(1, "Sampler", widgets = samplerWidgets(5)) }, form, sent = sent))
        assertTrue(AfterQueue.changes(workflow { node(1, "Sampler", widgets = samplerWidgets(77)) }, form, sent = sent).isEmpty())
        assertTrue(AfterQueue.changes(workflow { node(1, "Sampler", widgets = samplerWidgets(5, "fixed")) }, form, sent = sent).isEmpty(), "the mode counts as it is now, as on the desktop")
    }

    @Test
    fun imagesAddedWhileTheRunWasBeingSentStayInTheList() {
        val classes = definitions { node("LoadImageBatchHEIC", required = listOf("image" to combo("a.png", "b.png", "c.png"))) }
        fun batch(queue: List<String>, spent: Boolean = false) =
            workflow {
                node(1, "LoadImageBatchHEIC", widgets = mapOf("image" to (queue.firstOrNull() ?: "a.png")), properties = mapOf("rulz_queue" to queue, "rulz_spent" to spent))
            }
        val queue = ValueKey(null, "1", "rulz_queue", ValueKey.Kind.PROPERTY)
        fun after(sent: Workflow, now: Workflow) = AfterQueue.changes(now, WorkflowForm.build(now, classes), sent = sent)
        assertEquals(json(listOf("b.png", "c.png")), after(batch(listOf("a.png", "b.png")), batch(listOf("a.png", "b.png", "c.png")))[queue])
        assertEquals(json(listOf("b.png")), after(batch(listOf("a.png")), batch(listOf("a.png", "b.png")))[queue], "not marked as spent: there is one more")
        assertTrue(after(batch(listOf("a.png", "b.png")), batch(listOf("c.png", "a.png"))).isEmpty(), "another list was picked")
        assertTrue(after(batch(listOf("a.png"), spent = true), batch(listOf("a.png", "b.png"))).isEmpty(), "images picked after the list was spent are a new list")
    }

    @Test
    fun syntheticFormsReachThePrompt() {
        assertTrue(checkForms(File(fixtures, "synthetic")) > 0)
    }

    @Test
    fun savedFormsReachThePrompt() {
        val root = File(fixtures, "local")
        assumeTrue("No local fixtures; run tools/fixtures/generate.mjs", File(root, "workflows").isDirectory)
        assertTrue(checkForms(root) > 0)
    }

    /**
     * For each editable field, writes a different value and converts again. The prompt must change,
     * and for a plain node only in that node's own entries under that input name. A field that
     * changes nothing would be a control that silently does nothing on the phone.
     */
    private fun checkForms(root: File): Int {
        val definitions = NodeDefinitions.parse(File(root, "object_info.json").readText())
        val failures = ArrayList<String>()
        var checked = 0
        for (file in File(root, "workflows").listFiles().orEmpty().filter { it.extension == "json" }.sortedBy { it.name }) {
            val workflow = Workflow.parse(json.parseToJsonElement(file.readText()) as JsonObject)
            val baseline = PromptBuilder(definitions, fixed).build(workflow).promptOrFail()
            val form = WorkflowForm.build(workflow, definitions)
            assertEquals(baseline, PromptBuilder(definitions, fixed).build(Workflow.parse(WorkflowEditor.apply(workflow.source, emptyMap()))).promptOrFail())
            for (section in form.sections) {
                for (field in section.fields) {
                    val other = differentValue(field) ?: continue
                    val edited = Workflow.parse(WorkflowEditor.apply(workflow.source, mapOf(field.key to other)))
                    val prompt = PromptBuilder(definitions, fixed).build(edited).promptOrFail()
                    val changed = changedInputs(baseline, prompt)
                    checked++
                    val where = "${file.name}: ${section.title} / ${field.name}"
                    if (changed.isEmpty()) {
                        failures += "$where changes nothing in the prompt"
                        continue
                    }
                    // A value typed on an instance may feed several inner nodes, under their own input names.
                    // A save node's file name can quote other widgets (`%KSampler.seed%`), so it may change too.
                    // A primitive node is not in the prompt itself; its value goes to exactly the inputs it is wired to.
                    val stray =
                        if (field.wiredTo.isNotEmpty()) changed.filter { (node, input) -> form.fieldFor(node, input) !== field }
                        else if (field.promoted) changed.filter { (node, input) -> input != "filename_prefix" && section.nodeIds.none { node.startsWith("$it:") } }
                        else changed.filter { (node, input) -> input != "filename_prefix" && (node !in section.nodeIds || input != field.name) }
                    if (stray.isNotEmpty()) failures += "$where also changes $stray"
                }
            }
        }
        if (failures.isNotEmpty()) fail("${failures.size} fields do not behave:\n" + failures.joinToString("\n"))
        return checked
    }


    private fun changedInputs(a: JsonObject, b: JsonObject): List<Pair<String, String>> {
        val result = ArrayList<Pair<String, String>>()
        for (id in a.keys + b.keys) {
            val inA = (a[id] as? JsonObject)?.get("inputs") as? JsonObject ?: JsonObject(emptyMap())
            val inB = (b[id] as? JsonObject)?.get("inputs") as? JsonObject ?: JsonObject(emptyMap())
            for (name in inA.keys + inB.keys) if (inA[name] != inB[name]) result += id to name
        }
        return result.distinct()
    }

    private fun differentValue(field: FormField): JsonElement? {
        val value = field.savedValue as? JsonPrimitive ?: return null
        val spec = field.spec
        return when (field.kind) {
            FieldKind.INT, FieldKind.FLOAT -> {
                val current = value.content.toBigDecimalOrNull() ?: return null
                val max = (spec?.options?.get("max") as? JsonPrimitive)?.content?.toBigDecimalOrNull()
                val step = if (field.kind == FieldKind.INT) 1.toBigDecimal() else "0.25".toBigDecimal()
                val next = if (max != null && current + step > max) current - step else current + step
                JsonPrimitive(next)
            }
            FieldKind.BOOLEAN -> JsonPrimitive(value.content != "true")
            FieldKind.TEXT, FieldKind.MULTILINE_TEXT -> JsonPrimitive(value.content + " changed")
            FieldKind.COMBO -> field.choices.firstOrNull { it != value }
            FieldKind.READ_ONLY -> null
        }
    }

    // endregion
}
