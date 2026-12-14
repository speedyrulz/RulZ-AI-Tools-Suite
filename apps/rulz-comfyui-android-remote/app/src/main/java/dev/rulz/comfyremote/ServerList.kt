package dev.rulz.comfyremote

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive

/**
 * The server addresses the user has connected to, most recently used first, as they typed them.
 * Stored as one JSON array of strings in the app's preferences.
 */
object ServerList {
    const val MAX = 12

    fun parse(text: String?): List<String> {
        if (text.isNullOrBlank()) return emptyList()
        val array = runCatching { Json.parseToJsonElement(text) as? JsonArray }.getOrNull() ?: return emptyList()
        return array.mapNotNull { (it as? JsonPrimitive)?.takeIf { p -> p.isString }?.content?.trim()?.takeIf { a -> a.isNotEmpty() } }.distinctBy(::key)
    }

    fun format(list: List<String>): String = JsonArray(list.map(::JsonPrimitive)).toString()

    /** [address] moved or added to the front. */
    fun with(list: List<String>, address: String): List<String> {
        val clean = address.trim()
        if (clean.isEmpty()) return list
        return (listOf(clean) + without(list, clean)).take(MAX)
    }

    fun without(list: List<String>, address: String): List<String> = list.filter { key(it) != key(address) }

    /** Host names are not case sensitive, and a trailing slash changes nothing. */
    private fun key(address: String) = address.trim().trimEnd('/').lowercase()
}
