package dev.rulz.comfyremote

import dev.rulz.comfy.core.workflow.LayoutPrefs
import dev.rulz.comfy.core.workflow.SectionKind
import dev.rulz.comfy.core.workflow.ValueKey
import dev.rulz.comfy.core.workflow.Workflow
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonPrimitive

class OverrideStoreTest {
    private val store = OverrideStore(Files.createTempDirectory("overrides").toFile())

    private fun file(seed: String, cfg: String = "7", queue: String = "[\"a.png\",\"b.png\"]", image: String = "a.png") =
        Workflow.parse(
            """{"nodes":[
                {"id":1,"type":"KSampler","mode":0,"inputs":[],"outputs":[],"widgets_values":[$seed,"increment",$cfg],"widgets_values_named":{"seed":$seed,"control_after_generate":"increment","cfg":$cfg}},
                {"id":2,"type":"LoadImageBatchHEIC","mode":0,"inputs":[],"outputs":[],"properties":{"rulz_queue":$queue},"widgets_values":["$image"],"widgets_values_named":{"image":"$image"}}
            ],"links":[]}""",
        )

    private val seed = ValueKey(null, "1", "seed")
    private val queue = ValueKey(null, "2", "rulz_queue", ValueKey.Kind.PROPERTY)
    private val spent = ValueKey(null, "2", "rulz_spent", ValueKey.Kind.PROPERTY)
    private val image = ValueKey(null, "2", "image")

    private fun value(key: ValueKey, value: Any, base: Any?) =
        StoredValue(key.graph, key.nodeId, key.name, key.kind == ValueKey.Kind.PROPERTY, json(value), json(base))

    private fun json(v: Any?) = when (v) {
        null -> JsonNull
        is String -> JsonPrimitive(v)
        is Number -> JsonPrimitive(v)
        is Boolean -> JsonPrimitive(v)
        is List<*> -> JsonArray(v.map { JsonPrimitive(it as String) })
        else -> error("unsupported")
    }

    @Test
    fun phoneValuesSurviveUntilTheDesktopChangesTheSameValue() {
        store.save("s", "w.json", listOf(value(seed, 43, 42)))
        assertEquals(setOf(seed), store.load("s", "w.json", file("42", cfg = "8")).keys, "an unrelated desktop change keeps the phone's seed")
        assertEquals(setOf(seed), store.load("s", "w.json", file("42.0")).keys, "numbers compare by value")
        assertEquals(emptySet(), store.load("s", "w.json", file("99")).keys, "the desktop's newer seed wins")
        assertEquals(emptySet(), store.load("s", "other.json", file("42")).keys, "values belong to one workflow")
    }

    @Test
    fun theImageBatchStateIsKeptOrDroppedAsAWhole() {
        val phone = listOf(value(queue, listOf("b.png"), listOf("a.png", "b.png")), value(image, "b.png", "a.png"), value(spent, true, null))
        store.save("s", "w.json", phone)
        assertEquals(setOf(queue, image, spent), store.load("s", "w.json", file("1")).keys)
        // The desktop added an image to its list: the phone's list, image and flag are all stale.
        assertEquals(emptySet(), store.load("s", "w.json", file("1", queue = "[\"a.png\",\"b.png\",\"c.png\"]")).keys)
    }

    @Test
    fun aNodeSwitchedOnFromThePhoneStaysOnUntilTheDesktopChangesIt() {
        val mode = ValueKey.mode(null, "2")
        store.save("s", "w.json", listOf(StoredValue.of(mode, JsonPrimitive(0), JsonPrimitive(0))))
        assertEquals(setOf(mode), store.load("s", "w.json", file("1")).keys, "the file's node 2 has mode 0, as when it was stored")
        assertEquals(ValueKey.Kind.MODE, store.load("s", "w.json", file("1")).getValue(mode).key.kind)
    }

    @Test
    fun layoutPreferencesRoundTrip() {
        val layouts = LayoutStore(Files.createTempDirectory("layouts").toFile())
        val prefs = LayoutPrefs(pinned = listOf("a", "b"), unpinned = setOf("c"), hidden = setOf("d"), renamed = mapOf("a" to "Seed"), moved = mapOf("b" to SectionKind.PROMPT))
        layouts.save("s", "w.json", prefs)
        assertEquals(prefs, layouts.load("s", "w.json"))
        assertEquals(LayoutPrefs(), layouts.load("s", "other.json"))
        layouts.save("s", "w.json", LayoutPrefs())
        assertEquals(LayoutPrefs(), layouts.load("s", "w.json"))
    }

    @Test
    fun uploadsAreSortedLikeTheDesktop() {
        assertEquals(listOf("img2.png", "img10.png", "IMG11.png", "photo.jpg"), listOf("img10.png", "photo.jpg", "IMG11.png", "img2.png").sortedWith(NaturalOrder))
    }

    @Test
    fun savingNothingRemovesTheFile() {
        store.save("s", "w.json", listOf(value(seed, 43, 42)))
        store.save("s", "w.json", emptyList())
        assertEquals(emptyMap(), store.load("s", "w.json", file("42")))
    }
}
