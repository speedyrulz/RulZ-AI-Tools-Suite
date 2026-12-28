package dev.rulz.comfyremote.ui

import dev.rulz.comfy.core.workflow.FieldKind
import dev.rulz.comfy.core.workflow.FormField
import dev.rulz.comfy.core.workflow.InputSpec
import dev.rulz.comfy.core.workflow.ValueKey
import java.math.BigDecimal
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/**
 * A number field keeps the text being typed when the stored value is the same number written
 * another way: a decimal value typed as "5" is stored as 5.0 and comes back as "5.0".
 */
class NumberTextTest {
    @Test
    fun theSameNumberWrittenDifferentlyIsNotAChange() {
        assertTrue(sameNumber("5", "5.0"))
        assertTrue(sameNumber("0", "0.0"))
        assertTrue(sameNumber("7.", "7.0"))
        assertTrue(sameNumber(" 0.50 ", "0.5"))
        assertTrue(sameNumber("18446744073709551615", "18446744073709551615"), "64-bit seeds are not rounded on the way")
        assertTrue(sameNumber("1e3", "1000.0"))
    }

    @Test
    fun anotherNumberOrSomethingThatIsNotANumberIsAChange() {
        assertFalse(sameNumber("5", "5.5"))
        assertFalse(sameNumber("18446744073709551615", "18446744073709551614"))
        assertFalse(sameNumber("", "0"))
        assertFalse(sameNumber("0..5", "0.5"))
        assertFalse(sameNumber("1,000", "1.0"), "a comma is not read as anything; the field marks such text invalid")
        assertFalse(sameNumber("abc", "abd"))
        assertTrue(sameNumber("abc", "abc"))
    }

    /** 1 to 128 in steps of 4 has a step at 125 and one at 129, which is nearer to the end but not allowed. */
    @Test
    fun aSliderNeverGivesMoreThanTheMaximum() {
        val spec = InputSpec("n", InputSpec.INT, JsonObject(mapOf("step" to JsonPrimitive(4))), false, null)
        val field = FormField(ValueKey(null, "1", "n"), "n", FieldKind.INT, spec, JsonPrimitive(1), null)
        fun snapped(raw: Int) = snap(field, BigDecimal(raw), BigDecimal.ONE, BigDecimal(128)).toInt()
        assertEquals(128, snapped(128))
        assertEquals(125, snapped(126))
        assertEquals(5, snapped(6))
    }
}
