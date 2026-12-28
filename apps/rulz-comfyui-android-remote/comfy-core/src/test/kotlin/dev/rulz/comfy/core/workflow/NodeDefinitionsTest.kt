package dev.rulz.comfy.core.workflow

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotEquals

class NodeDefinitionsTest {
    private fun loader(models: String, more: String = "") =
        NodeDefinitions.parse("""{"Loader":{"input":{"required":{"name":[[$models]],"strength":["FLOAT",{"default":1.0,"max":2.0$more}]}},"output":["MODEL"],"display_name":"Load"}}""")

    /** The run screen is only built again when the server's second answer differs from the first. */
    @Test
    fun theSameAnswerTwiceIsEqualAndAChangedOneIsNot() {
        val before = loader(""""a.safetensors","b.safetensors"""")
        assertEquals(before, loader(""""a.safetensors","b.safetensors""""))
        assertNotEquals(before, loader(""""a.safetensors","b.safetensors","new.safetensors""""), "a model was added")
        assertNotEquals(before, loader(""""a.safetensors","b.safetensors"""", more = ""","step":0.1"""), "an option was added")
        assertNotEquals(before, NodeDefinitions.parse("{}"), "the class is gone")
    }
}
