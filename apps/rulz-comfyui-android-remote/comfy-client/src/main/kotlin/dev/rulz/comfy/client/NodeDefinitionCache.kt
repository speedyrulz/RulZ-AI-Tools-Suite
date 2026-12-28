package dev.rulz.comfy.client

import dev.rulz.comfy.core.workflow.NodeDefinition
import dev.rulz.comfy.core.workflow.NodeDefinitions
import java.util.concurrent.ConcurrentHashMap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * The node definitions one server has sent so far, by class, so opening a workflow only waits for
 * the classes no workflow opened before it uses.
 *
 * Two kinds of things change in a definition. The lists of models and input files change at any
 * time, so whoever shows [kept] definitions asks for them again with [fetch] afterwards. What a
 * node takes changes only when the server is restarted. That ends the socket, and [clear] is then
 * called: a run built from the old inputs could go wrong without anyone noticing.
 */
class NodeDefinitionCache(private val api: ComfyApi) {
    @Volatile private var byClass = ConcurrentHashMap<String, NodeDefinition>()

    /** What is known about [classes] without asking the server. A class it has not sent yet is missing. */
    fun kept(classes: Collection<String>): NodeDefinitions {
        val known = byClass
        return NodeDefinitions(classes.mapNotNull { name -> known[name]?.let { name to it } }.toMap())
    }

    /** The definitions of [classes] as the server has them now. They replace the kept ones. */
    suspend fun fetch(classes: Collection<String>): NodeDefinitions {
        if (classes.isEmpty()) return NodeDefinitions(emptyMap())
        // Taken before the request: an answer that was on its way during a clear() is not kept.
        val into = byClass
        return withContext(Dispatchers.Default) {
            val answer = api.nodeDefinitions(classes)
            for (name in classes) {
                val definition = answer[name]
                if (definition == null) into.remove(name) else into[name] = definition
            }
            answer
        }
    }

    fun clear() {
        byClass = ConcurrentHashMap()
    }
}
