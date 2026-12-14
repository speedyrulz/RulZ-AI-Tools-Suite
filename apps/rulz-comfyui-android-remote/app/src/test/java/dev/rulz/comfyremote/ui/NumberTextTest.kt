package dev.rulz.comfyremote.ui

import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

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
}
