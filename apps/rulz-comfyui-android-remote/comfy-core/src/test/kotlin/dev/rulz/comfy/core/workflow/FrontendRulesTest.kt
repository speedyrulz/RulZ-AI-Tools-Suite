package dev.rulz.comfy.core.workflow

import java.time.LocalDateTime
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

class FrontendRulesTest {
    private class Pick(private val index: Int) : Random() {
        override fun nextBits(bitCount: Int): Int = index

        override fun nextInt(until: Int): Int = index.coerceAtMost(until - 1)
    }

    private fun dynamic(text: String, pick: Int = 0) = FrontendText.dynamicPrompt(text, Pick(pick))

    @Test
    fun dynamicPromptsPickOneOption() {
        assertEquals("a red ball", dynamic("a {red|green} ball", 0))
        assertEquals("a green ball", dynamic("a {red|green} ball", 1))
        assertEquals("plain text", dynamic("plain text"))
        assertEquals("a  b", dynamic("a {} b"), "an empty block has one empty option")
    }

    @Test
    fun dynamicPromptOptionsMayNest() {
        assertEquals("big red", dynamic("{big {red|blue}|small}", 0))
        assertEquals("small", dynamic("{big {red|blue}|small}", 1))
    }

    @Test
    fun dynamicPromptEscapesGiveLiteralCharacters() {
        assertEquals("{not a choice}", dynamic("""\{not a choice\}"""))
        assertEquals("a|b", dynamic("""{a\|b}"""))
        // What JavaScript does with a backslash at the very end of the text.
        assertEquals("""end\undefined""", dynamic("""end\"""))
    }

    @Test
    fun dynamicPromptsLoseTheirComments() {
        assertEquals("keep  this", dynamic("keep /* drop */ this"))
        assertEquals("first\nsecond", dynamic("first// note\nsecond"))
        // The same rule eats the rest of a URL. The desktop does this too.
        assertEquals("see http:", dynamic("see http://example.com/page"))
    }

    private val moment = LocalDateTime.of(2026, 3, 4, 5, 6, 7)

    @Test
    fun datesAreFormattedLikeTheFrontend() {
        assertEquals("2026-03-04 05:06:07", FrontendText.formatDate("yyyy-MM-dd hh:mm:ss", moment))
        assertEquals("26/3/4", FrontendText.formatDate("yy/M/d", moment))
        assertEquals("yyy", FrontendText.formatDate("yyy", moment), "three letters are not a year")
    }

    @Test
    fun placeholdersAreFilledFromWidgetsAndTheClock() {
        val values = mapOf(("Sampler" to "seed") to "42", ("Positive" to "text") to "a/b:c")
        val fill = { text: String -> FrontendText.replacePlaceholders(text, moment) { node, widget -> values[node to widget] } }
        assertEquals("42_a_b_c", fill("%Sampler.seed%_%Positive.text%"))
        assertEquals("2026-03", fill("%date:yyyy-MM%"))
        assertEquals("%width%x%height%", fill("%width%x%height%"), "the server's own placeholders are left alone")
        assertEquals("%Nobody.value%", fill("%Nobody.value%"))
        // The frontend splits on dots before it looks for "date:", which gives these two results.
        assertEquals("%date:yyyy.MM%", fill("%date:yyyy.MM%"))
        assertEquals("2026", fill("%date:yyyy.MM.dd%"))
    }

    @Test
    fun slotTypesMatchLikeLitegraph() {
        assertTrue(SlotTypes.isValidConnection("IMAGE", "IMAGE"))
        assertTrue(SlotTypes.isValidConnection("IMAGE", "image"))
        assertTrue(SlotTypes.isValidConnection("*", "LATENT"))
        assertTrue(SlotTypes.isValidConnection("LATENT", ""))
        assertTrue(SlotTypes.isValidConnection("IMAGE,MASK", "MASK"))
        assertFalse(SlotTypes.isValidConnection("IMAGE,MASK", "LATENT"))
        assertFalse(SlotTypes.isValidConnection("IMAGE", "LATENT"))
    }

    @Test
    fun packDetailsThatFailTheFrontendChecksAreLeftOut() {
        assertEquals("comfy-core", PackMetadata.cnrId("comfy-core"))
        assertNull(PackMetadata.cnrId("has spaces"))
        assertNull(PackMetadata.cnrId("-leading-dash"))
        assertEquals("kijai/ComfyUI-KJNodes", PackMetadata.auxId("kijai/ComfyUI-KJNodes"))
        assertNull(PackMetadata.auxId("just-a-name"))
        assertNull(PackMetadata.auxId("a/b/c"))
        assertEquals("1.2.3", PackMetadata.version("v1.2.3"))
        assertEquals("1.0.2610300006", PackMetadata.version("1.0.2610300006"))
        assertEquals("79a024a816d65c38bc73295fec47df9bcdf1fca5", PackMetadata.version("79a024a816d65c38bc73295fec47df9bcdf1fca5"))
        assertEquals("unknown", PackMetadata.version("unknown"))
        assertNull(PackMetadata.version("nightly"))
    }

    @Test
    fun jsonTextCopiesNumbersAndEscapesStrings() {
        val parsed = Workflow.parse("""{"nodes":[],"n":[18446744073709551615,1e+21,0.30000000000000004,-0,true,null],"s":"a\"b\\c\nd\u0001é"}""").source
        assertEquals("""{"nodes":[],"n":[18446744073709551615,1e+21,0.30000000000000004,-0,true,null],"s":"a\"b\\c\nd\u0001é"}""", JsonText.write(parsed))
    }

    private val generate =
        definitions {
            node(
                "Generate",
                required =
                    listOf(
                        "steps" to spec("INT"),
                        "mode" to
                            spec(
                                "COMFY_DYNAMICCOMBO_V3",
                                "options" to
                                    listOf(
                                        mapOf("key" to "on", "inputs" to mapOf("required" to mapOf("temperature" to spec("FLOAT", "default" to 0.7)))),
                                        mapOf("key" to "off", "inputs" to mapOf("required" to emptyMap<String, Any?>())),
                                    ),
                            ),
                        "name" to spec("STRING", "default" to "x", "forceInput" to true),
                        "sampler" to combo("euler", "dpm"),
                        "flag" to spec("BOOLEAN"),
                    ),
                optional = listOf("image" to spec("IMAGE")),
                displayName = null,
            )
        }["Generate"]!!

    @Test
    fun definitionsKeepTheOrderAndKindOfEachInput() {
        assertEquals(listOf("steps", "mode", "name", "sampler", "flag", "image"), generate.inputs.map { it.name })
        assertEquals("Generate", generate.defaultTitle, "a missing display name falls back to the class name")
        assertEquals("COMBO", generate.input("sampler")?.type)
        assertTrue(generate.input("steps")!!.isCoreWidget)
        assertFalse(generate.input("name")!!.isCoreWidget, "forceInput makes a socket of it")
        assertFalse(generate.input("image")!!.isCoreWidget)
        assertTrue(generate.input("image")!!.isOptional)
    }

    @Test
    fun widgetDefaultsAreTheOnesTheDesktopUses() {
        assertEquals(JsonPrimitive(0), generate.input("steps")?.widgetDefault())
        assertEquals(JsonPrimitive("euler"), generate.input("sampler")?.widgetDefault())
        assertEquals(JsonPrimitive(false), generate.input("flag")?.widgetDefault())
        assertNull(generate.input("image")?.widgetDefault())
    }

    @Test
    fun dynamicComboChildrenBelongToTheSelectedOption() {
        val on = JsonObject(mapOf("mode" to JsonPrimitive("on")))
        val off = JsonObject(mapOf("mode" to JsonPrimitive("off")))
        assertEquals("FLOAT", generate.widget("mode.temperature") { on[it] }?.type)
        assertNull(generate.widget("mode.temperature") { off[it] }, "\"off\" has no temperature")
        assertNull(generate.widget("steps.child") { on[it] }, "steps is not a dynamic combo")
        assertNull(generate.widget("nothing") { on[it] })
    }
}
