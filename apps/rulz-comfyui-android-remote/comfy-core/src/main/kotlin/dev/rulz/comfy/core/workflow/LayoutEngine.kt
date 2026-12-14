package dev.rulz.comfy.core.workflow

import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonPrimitive

/** The control the run screen draws for an item. */
enum class Control {
    TEXT,

    /** A multiline prompt: a tall box with a full-screen editor. */
    PROMPT,
    NUMBER,

    /** A number that changes after each run (`control_after_generate`): dice, lock, last used. */
    SEED,
    BOOLEAN,
    COMBO,

    /** A combo of model files, picked by folder. */
    MODEL,

    /** An input file (image, video, audio): pick from the server's inputs or upload from the phone. */
    MEDIA,

    /** The RulZ "Load Image Batch (HEIC)" list of images. */
    IMAGE_BATCH,
    READ_ONLY,
}

/** Sections of the run screen, in screen order. The first five make up the short primary screen. */
enum class SectionKind(val title: String) {
    PINNED("Pinned"),
    INPUTS("Inputs"),
    PROMPT("Prompt"),
    CORE("Settings"),
    SWITCHES("Switches"),
    MODELS("Models"),
    ADVANCED("Advanced"),
    HIDDEN("Hidden");

    val isPrimary: Boolean get() = ordinal <= SWITCHES.ordinal

    companion object {
        /** Sections an item can be moved to by hand. */
        val MOVABLE = listOf(INPUTS, PROMPT, CORE, SWITCHES, MODELS, ADVANCED)
    }
}

sealed class LayoutItem {
    /** Stable across sessions and desktop edits that keep the node: the key layout preferences use. */
    abstract val id: String
    abstract val label: String

    /** The label the rules gave, before any rename. */
    abstract val defaultLabel: String

    /** The section the rules chose, before the user moved, pinned or hid it. */
    abstract val home: SectionKind

    /** The node's id on the server and the name of the value, for "where is this" hints. */
    abstract val origin: String
}

class FieldItem(
    val field: FormField,
    val control: Control,
    override val label: String,
    override val defaultLabel: String,
    override val home: SectionKind,
) : LayoutItem() {
    override val id: String get() = this.field.key.toString()
    override val origin: String get() = this.field.let { f -> "${f.node?.serverId ?: f.key.nodeId}.${f.key.name}" }
}

/** `width` and `height` of one node, drawn as one size control. */
class SizeItem(
    val width: FormField,
    val height: FormField,
    override val label: String,
    override val defaultLabel: String,
    override val home: SectionKind,
) : LayoutItem() {
    override val id: String get() = width.key.toString()
    override val origin: String get() = "${width.node?.serverId ?: width.key.nodeId}.width+height"
}

/** Switches a node on, or off (bypassed, or muted if it was muted on the desktop). */
class ToggleItem(
    val node: FormNode,
    val enabled: Boolean,
    /** The mode that "off" writes. */
    val offMode: Int,
    /** A short description, such as the LoRA file a loader uses. */
    val summary: String?,
    /** The node's own values, shown under the switch while it is on (simple LoRA loaders). */
    val children: List<FieldItem>,
    override val label: String,
    override val defaultLabel: String,
    override val home: SectionKind,
) : LayoutItem() {
    override val id: String get() = node.key.toString()
    override val origin: String get() = node.serverId
}

class LayoutGroup(val title: String?, val items: List<LayoutItem>)

class LayoutSection(val kind: SectionKind, val groups: List<LayoutGroup>) {
    val items: List<LayoutItem> get() = groups.flatMap { it.items }
}

class RunLayout(val sections: List<LayoutSection>) {
    fun section(kind: SectionKind): LayoutSection? = sections.firstOrNull { it.kind == kind }

    val items: List<LayoutItem> get() = sections.flatMap { it.items }

    /** Rows on the primary screen: pinned, inputs, prompts, settings and switches (a size counts once). */
    val primaryCount: Int get() = sections.filter { it.kind.isPrimary }.sumOf { it.items.size }

    /** A text form for snapshot tests and for reviewing what the rules did. Values are left out. */
    fun dump(): String = buildString {
        for (section in sections) {
            appendLine("## ${section.kind.title}")
            for (group in section.groups) {
                group.title?.let { appendLine("  -- $it") }
                for (item in group.items) {
                    appendLine("  " + line(item))
                    if (item is ToggleItem) for (child in item.children) appendLine("      " + line(child))
                }
            }
        }
    }

    private fun line(item: LayoutItem): String {
        val kind =
            when (item) {
                is FieldItem -> item.control.name
                is SizeItem -> "SIZE"
                is ToggleItem -> if (item.enabled) "ON" else "OFF"
            }
        val moved = if (item.label != item.defaultLabel) " (was ${item.defaultLabel})" else ""
        return "${kind.padEnd(11)} ${item.label}$moved  [${item.origin}]" + ((item as? ToggleItem)?.summary?.let { "  $it" } ?: "")
    }
}

/** What the user changed about a workflow's layout on the phone. Keys are [LayoutItem.id]s. */
data class LayoutPrefs(
    val pinned: List<String> = emptyList(),
    /** App Mode pins from the workflow that the user removed. */
    val unpinned: Set<String> = emptySet(),
    val hidden: Set<String> = emptySet(),
    val renamed: Map<String, String> = emptyMap(),
    val moved: Map<String, SectionKind> = emptyMap(),
) {
    val isEmpty: Boolean get() = pinned.isEmpty() && unpinned.isEmpty() && hidden.isEmpty() && renamed.isEmpty() && moved.isEmpty()
}

/**
 * Turns a workflow's form into a run screen by rules (PLAN.md section 7.2), so a workflow opens with
 * a short screen and needs no setup: inputs, prompts, the sampler settings, switches; then models
 * and everything else folded away.
 *
 * [workflow] is the file with the phone's values applied (node modes included) and [form] was built
 * from it. [server] is the file as saved, which tells which nodes the desktop had switched off.
 */
class LayoutEngine(
    private val workflow: Workflow,
    private val form: WorkflowForm,
    private val definitions: NodeDefinitions,
    private val server: Workflow = workflow,
) {
    fun build(prefs: LayoutPrefs = LayoutPrefs()): RunLayout {
        val placed = ArrayList<Placed>()
        val toggles = toggles()
        val toggled = toggles.flatMap { t -> (t.item as ToggleItem).children.map { it.field.key } }.toSet()
        val fieldOrder = form.fields.withIndex().associate { (i, f) -> f.key to i }

        // Width and height of the same node become one size control.
        val sizes = HashMap<ValueKey, SizeItem>()
        val inSize = HashSet<ValueKey>()
        for (node in form.fields.groupBy { it.key.copy(name = "") }.values) {
            val width = node.firstOrNull { it.name == "width" && it.kind == FieldKind.INT && !it.promoted } ?: continue
            val height = node.firstOrNull { it.name == "height" && it.kind == FieldKind.INT && !it.promoted } ?: continue
            if (width.key in toggled) continue
            val home = if (isSizeNode(width) || isLatentNode(width)) SectionKind.CORE else SectionKind.ADVANCED
            sizes[width.key] = SizeItem(width, height, "Size", "Size", home)
            inSize += width.key
            inSize += height.key
        }

        for (field in form.fields) {
            if (field.key in toggled) continue
            if (field.key in inSize) {
                sizes[field.key]?.let { placed += Placed(it, groupFor(it.home, field), sortKey(field), fieldOrder.getValue(field.key)) }
                continue
            }
            val control = controlOf(field)
            val home = homeOf(field, control)
            val label = if (control == Control.PROMPT) promptLabel(field) else labelOf(field)
            placed += Placed(FieldItem(field, control, label, label, home), groupFor(home, field), sortKey(field), fieldOrder.getValue(field.key))
        }
        placed += toggles
        return arrange(dedupePromptLabels(placed), prefs)
    }

    // region Rules

    private fun controlOf(field: FormField): Control =
        when (field.kind) {
            // No input files on the server yet: picking is empty, but uploading still works.
            FieldKind.READ_ONLY -> if (field.spec?.type == InputSpec.COMBO && isMedia(field.spec)) Control.MEDIA else Control.READ_ONLY
            FieldKind.BOOLEAN -> Control.BOOLEAN
            FieldKind.INT -> if (field.control != null) Control.SEED else Control.NUMBER
            FieldKind.FLOAT -> if (field.control != null) Control.SEED else Control.NUMBER
            FieldKind.MULTILINE_TEXT -> if (isPrompt(field)) Control.PROMPT else Control.TEXT
            FieldKind.TEXT -> Control.TEXT
            FieldKind.COMBO ->
                when {
                    field.targetType == ImageBatch.NODE_TYPE && field.name == "image" && !field.promoted -> Control.IMAGE_BATCH
                    isMedia(field.spec) -> Control.MEDIA
                    isModelList(field.choices) -> Control.MODEL
                    else -> Control.COMBO
                }
        }

    private fun homeOf(field: FormField, control: Control): SectionKind {
        val type = field.targetType.orEmpty()
        return when {
            control == Control.MEDIA || control == Control.IMAGE_BATCH -> SectionKind.INPUTS
            control == Control.PROMPT -> SectionKind.PROMPT
            isLora(type) -> SectionKind.ADVANCED
            control == Control.MODEL || isLoader(type) -> SectionKind.MODELS
            field.isAdvanced -> SectionKind.ADVANCED
            isCore(field) -> SectionKind.CORE
            field.kind == FieldKind.BOOLEAN && isSwitchNode(type) -> SectionKind.SWITCHES
            // A value the author put on a subgraph instance is a deliberate knob.
            field.promoted && !field.isInterior -> SectionKind.CORE
            else -> SectionKind.ADVANCED
        }
    }

    private fun isCore(field: FormField): Boolean {
        if (isSizeNode(field) && field.kind != FieldKind.READ_ONLY) return true
        val name = field.name.lowercase()
        if (name !in CORE_NAMES) return false
        val type = field.targetType.orEmpty()
        if (name == "seed" || name == "noise_seed") {
            // A seed on an image filter (grain, dither) is not the sampler's seed.
            val seedNode = isSampler(type) || type.contains("Noise", ignoreCase = true) || type.contains("Seed", ignoreCase = true) || type.startsWith("Primitive")
            if (!seedNode && !field.promoted) return false
        }
        return isSampler(type) || isLatentNode(field) || stageOf(field) != null
    }

    private fun isPrompt(field: FormField): Boolean {
        if (field.kind != FieldKind.MULTILINE_TEXT || field.isAdvanced) return false
        val name = field.name.lowercase()
        if (name in NOT_PROMPTS) return false
        return field.promoted || field.spec?.flag("dynamicPrompts") == true ||
            field.targetType.orEmpty().startsWith("Primitive") || "prompt" in name || name in PROMPT_NAMES
    }

    private fun isMedia(spec: InputSpec?): Boolean = spec?.options?.keys?.any { it.endsWith("_upload") && InputSpec.isTruthy(spec.options[it]) } == true

    private fun definition(type: String?): NodeDefinition? = type?.let { definitions[it] }

    private fun isLoader(type: String): Boolean {
        val def = definition(type) ?: return false
        return def.category.split('/').any { it == "loaders" } || type.endsWith("Loader") || type.endsWith("LoaderSimple")
    }

    private fun isLora(type: String): Boolean = type.contains("lora", ignoreCase = true)

    private fun isSwitchNode(type: String): Boolean =
        type.contains("Switch", ignoreCase = true) || definition(type)?.category?.contains("logic", ignoreCase = true) == true

    private fun isSampler(type: String?, node: GraphNode? = null): Boolean {
        type ?: return false
        if (type in SAMPLERS) return true
        if (!type.contains("Sampler", ignoreCase = true)) return false
        val outputs = definition(type)?.outputTypes.orEmpty() + node?.outputs?.map { it.type }.orEmpty()
        return "LATENT" in outputs
    }

    /** Empty latent nodes and the like, whose size and batch are part of the core settings. */
    private fun isLatentNode(field: FormField): Boolean {
        if (definition(field.targetType)?.outputTypes?.contains("LATENT") == true) return true
        // Definitions without an output list (old servers, trimmed fixtures): the saved sockets tell.
        val node = field.node?.takeIf { !field.promoted } ?: return false
        return WorkflowEditor.node(workflow, node.key)?.outputs?.any { it.type == "LATENT" } == true
    }

    private fun isSizeNode(field: FormField): Boolean {
        val type = field.targetType.orEmpty()
        return type.contains("Resolution", ignoreCase = true) || type.contains("AspectRatio", ignoreCase = true) ||
            definition(type)?.category?.contains("resolution", ignoreCase = true) == true
    }

    private fun labelOf(field: FormField): String {
        val name = field.name
        // A promoted input the author named keeps its name; a raw widget name is made readable.
        if (field.promoted && !IDENTIFIER.matches(name)) return name
        val nice = NICE_NAMES[name.lowercase()] ?: pretty(name)
        if (field.kind == FieldKind.BOOLEAN && name.lowercase() in GENERIC_SWITCHES) {
            val node = field.node ?: return nice
            return (canvasGroup(field)?.let { "$it › " } ?: "") + node.title
        }
        return nice
    }

    // endregion
    // region Switches

    private fun toggles(): List<Placed> {
        val result = ArrayList<Placed>()
        val fieldsByNode = form.fields.filter { !it.promoted }.groupBy { it.key.copy(name = "mode", kind = ValueKey.Kind.MODE) }
        for (node in form.nodes) {
            val serverMode = WorkflowEditor.node(server, node.key)?.mode ?: node.mode
            val serverOff = serverMode == NodeMode.BYPASS || serverMode == NodeMode.NEVER
            val lora = !node.isSubgraph && isLora(node.type)
            val changedOnPhone = serverMode != node.mode
            if (node.isActive && !serverOff && !lora && !changedOnPhone) continue
            val own = fieldsByNode[node.key].orEmpty()
            val simple = lora && own.size <= 4
            val children =
                if (simple && node.isActive) own.map { f -> controlOf(f).let { c -> FieldItem(f, c, labelOf(f), labelOf(f), SectionKind.SWITCHES) } }
                else emptyList()
            val top = node.chain.first()
            val group = WorkflowEditor.node(workflow, top)?.pos?.let { pos ->
                workflow.root.groups.filter { it.contains(pos) && it.title.isNotBlank() && it.title != "Group" }.minByOrNull { it.width * it.height }?.title
            }
            val label = (group?.let { "$it › " } ?: "") + node.titlePath.joinToString(" › ")
            val item =
                ToggleItem(
                    node = node,
                    enabled = node.isActive,
                    offMode = if (serverMode == NodeMode.NEVER) NodeMode.NEVER else NodeMode.BYPASS,
                    summary = if (lora) loraSummary(node) else null,
                    children = children,
                    label = label,
                    defaultLabel = label,
                    home = SectionKind.SWITCHES,
                )
            result += Placed(item, null, sortKey(node.chain), 0)
        }
        return result
    }

    private fun loraSummary(node: FormNode): String? {
        val values = WorkflowEditor.node(workflow, node.key)?.namedWidgetValues ?: return null
        val file = values.entries.firstOrNull { (k, v) -> k.startsWith("lora_name") && v is JsonPrimitive && v.content != "None" }?.value
        val strength = values["strength_model"] ?: values["strength"]
        return listOfNotNull(
            (file as? JsonPrimitive)?.content?.substringAfterLast('/')?.substringBeforeLast('.'),
            (strength as? JsonPrimitive)?.takeUnless { it.isString }?.content?.let { "strength $it" },
        ).joinToString(" · ").ifEmpty { null }
    }

    // endregion
    // region Prompts

    /** "Positive prompt", "Negative prompt", "System prompt", or the title the author gave the node. */
    private fun promptLabel(field: FormField): String {
        val node = field.node
        val graphNode = node?.let { WorkflowEditor.node(workflow, it.key) }
        if (field.promoted) return labelOf(field)
        graphNode?.title?.let { return it }
        val name = field.name.lowercase()
        if ("negative" in name) return "Negative prompt"
        if ("system" in name) return "System prompt"
        if ("positive" in name) return "Positive prompt"
        val graph = graphOf(field.key.graph) ?: return "Prompt"
        return roleOf(graph, field.key.nodeId) ?: "Prompt"
    }

    /** Follows the text through encoders and string nodes to the input it finally feeds. */
    private fun roleOf(graph: Graph, start: String): String? {
        val seen = HashSet<String>()
        var frontier = listOf(start)
        val roles = HashSet<String>()
        var fallback: String? = null
        repeat(8) {
            val next = ArrayList<String>()
            for (id in frontier) {
                if (!seen.add(id)) continue
                for (link in graph.linksFrom(id)) {
                    val target = graph.node(link.targetId) ?: continue
                    // Zeroed conditioning is how "no negative prompt" is wired; it says nothing about the text.
                    if (target.type.contains("ZeroOut", ignoreCase = true)) continue
                    val input = (target.inputs.firstOrNull { it.linkId == link.id } ?: target.inputs.getOrNull(link.targetSlot))?.name?.lowercase() ?: continue
                    // What the text is wired into directly says the most: a system prompt stays one.
                    if (seen.size == 1 && "system" in input) return "System prompt"
                    when {
                        input.startsWith("positive") -> roles += "Positive prompt"
                        input.startsWith("negative") -> roles += "Negative prompt"
                        "system" in input -> roles += "System prompt"
                    }
                    if (fallback == null && "prompt" in input) fallback = pretty(input)
                    if (target.outputs.any { it.type == "CONDITIONING" || it.type == "STRING" }) next += target.id
                }
            }
            frontier = next
        }
        for (role in listOf("Positive prompt", "Negative prompt", "System prompt")) if (role in roles) return role
        return fallback?.let { if (it.endsWith("prompt", ignoreCase = true)) it else "$it prompt" }
    }

    /** Two prompts with the same label get the stage or a number to tell them apart. */
    private fun dedupePromptLabels(placed: List<Placed>): List<Placed> {
        val prompts = placed.filter { (it.item as? FieldItem)?.control == Control.PROMPT }
        val clashes = prompts.groupBy { it.item.label }.filterValues { it.size > 1 }
        if (clashes.isEmpty()) return placed
        val renamed = HashMap<Placed, Placed>()
        for ((label, group) in clashes) {
            for ((index, p) in group.sortedWith(compareBy<Placed, List<Int>>(LIST_ORDER) { it.sortKey }).withIndex()) {
                val item = p.item as FieldItem
                val stage = stageOf(item.field)
                val suffix = if (stage != null && stageCount > 1 && group.map { stageOf((it.item as FieldItem).field) }.toSet().size == group.size) "stage ${stage + 1}" else "${index + 1}"
                val newLabel = "$label · $suffix"
                renamed[p] = p.copy(item = FieldItem(item.field, item.control, newLabel, newLabel, item.home))
            }
        }
        return placed.map { renamed[it] ?: it }
    }

    // endregion
    // region Stages and order

    private fun graphOf(id: String?): Graph? = if (id == null) workflow.root else workflow.subgraphs[id]?.graph

    /** Top-level samplers in canvas order. A subgraph instance that contains one counts as one. */
    private val samplers: List<String> by lazy {
        workflow.root.nodes.filter { it.mode != NodeMode.NEVER && it.mode != NodeMode.BYPASS && containsSampler(it, 0) }
            .sortedWith(compareBy<GraphNode, List<Int>>(LIST_ORDER) { sortKey(listOf(ValueKey.mode(null, it.id))) })
            .map { it.id }
    }

    private val stageCount: Int get() = samplers.size

    private fun containsSampler(node: GraphNode, depth: Int): Boolean {
        if (isSampler(node.type, node)) return true
        val sub = workflow.subgraphs[node.type] ?: return false
        return depth < 8 && sub.graph.nodes.any { containsSampler(it, depth + 1) }
    }

    private val stageCache = HashMap<String, Int?>()

    /** Which sampler (0, 1, ...) the top-level node the field belongs to feeds first, if any. */
    private fun stageOf(field: FormField): Int? {
        val top = field.node?.chain?.firstOrNull()?.nodeId ?: field.key.nodeId.takeIf { field.key.graph == null } ?: return null
        return stageOfNode(top)
    }

    private fun stageOfNode(top: String): Int? {
        // Not getOrPut: it takes a stored null for "not there" and would walk the graph again for
        // every value of a node that feeds no sampler, which is most nodes.
        if (stageCache.containsKey(top)) return stageCache[top]
        return findStage(top).also { stageCache[top] = it }
    }

    private fun findStage(top: String): Int? {
        if (top in samplers) return samplers.indexOf(top)
        val seen = HashSet<String>()
        var frontier = listOf(top)
        repeat(8) {
            val next = ArrayList<String>()
            for (id in frontier) {
                if (!seen.add(id)) continue
                for (link in workflow.root.linksFrom(id)) {
                    if (link.targetId in samplers) return samplers.indexOf(link.targetId)
                    next += link.targetId
                }
            }
            frontier = next
        }
        return null
    }

    /** Canvas reading order per graph: columns left to right, top to bottom inside a column. */
    private val ranks: Map<String?, Map<String, Int>> by lazy {
        val all = HashMap<String?, Map<String, Int>>()
        all[null] = rank(workflow.root)
        for ((id, sub) in workflow.subgraphs) all[id] = rank(sub.graph)
        all
    }

    private fun rank(graph: Graph): Map<String, Int> {
        val placed = graph.nodes.filter { it.pos != null }.sortedBy { it.pos!!.x }
        val columns = ArrayList<MutableList<GraphNode>>()
        var start = Double.NEGATIVE_INFINITY
        for (node in placed) {
            if (node.pos!!.x - start > COLUMN_WIDTH) {
                columns += ArrayList<GraphNode>()
                start = node.pos.x
            }
            columns.last() += node
        }
        val order = columns.flatMap { column -> column.sortedBy { it.pos!!.y } } + graph.nodes.filter { it.pos == null }
        return order.withIndex().associate { (i, n) -> n.id to i }
    }

    private fun sortKey(chain: List<ValueKey>): List<Int> = chain.map { ranks[it.graph]?.get(it.nodeId) ?: Int.MAX_VALUE }

    private fun sortKey(field: FormField): List<Int> = sortKey(field.node?.chain ?: listOf(field.key))

    /** The canvas group a top-level node sits in, when it has a real name. */
    private fun canvasGroup(field: FormField): String? {
        val top = field.node?.chain?.firstOrNull() ?: return null
        val pos = WorkflowEditor.node(workflow, top)?.pos ?: return null
        return workflow.root.groups.filter { it.contains(pos) && it.title.isNotBlank() && it.title != "Group" }
            .minByOrNull { it.width * it.height }?.title
    }

    private fun groupFor(home: SectionKind, field: FormField): String? =
        when (home) {
            SectionKind.CORE -> {
                val stage = stageOf(field)
                when {
                    stage != null && stageCount > 1 -> "Stage ${stage + 1}"
                    stage == null && field.promoted && !isCore(field) -> field.node?.title
                    else -> null
                }
            }
            SectionKind.MODELS -> stageOf(field)?.takeIf { stageCount > 1 }?.let { "Stage ${it + 1}" }
            SectionKind.ADVANCED -> {
                val path = field.node?.titlePath?.joinToString(" › ") ?: field.key.nodeId
                // The node id rides along so that two nodes with the same title stay apart.
                (canvasGroup(field)?.let { "$it › $path" } ?: path) + NODE_MARK + (field.node?.serverId ?: field.key.nodeId)
            }
            else -> null
        }

    // endregion
    // region Arranging with the user's preferences

    private data class Placed(val item: LayoutItem, val group: String?, val sortKey: List<Int>, val order: Int)

    private fun arrange(placed: List<Placed>, prefs: LayoutPrefs): RunLayout {
        // Children of a switch can be pinned, hidden or moved like any item; they then leave the switch.
        val loose = HashSet<String>().apply { addAll(prefs.pinned); addAll(prefs.hidden); addAll(prefs.moved.keys) }
        val all = ArrayList<Placed>()
        for (p in placed) {
            val item = p.item
            if (item is ToggleItem && item.children.any { it.id in loose }) {
                val (out, keep) = item.children.partition { it.id in loose }
                all += p.copy(item = ToggleItem(item.node, item.enabled, item.offMode, item.summary, keep, item.label, item.defaultLabel, item.home))
                out.forEach { child -> all += Placed(child, null, p.sortKey, 0) }
            } else {
                all += p
            }
        }
        val byId = all.associateBy { it.item.id }
        val appPins =
            workflow.appModePins.mapNotNull { (serverId, widget) ->
                all.firstOrNull { p ->
                    val f = (p.item as? FieldItem)?.field ?: (p.item as? SizeItem)?.width
                    f != null && f.node?.serverId == serverId && (f.key.name == widget || f.name == widget)
                }?.item?.id
            }
        val pinOrder = (appPins.filterNot { it in prefs.unpinned } + prefs.pinned).distinct().filter { it in byId }

        val sections = LinkedHashMap<SectionKind, MutableList<Placed>>()
        for (p in all) {
            val id = p.item.id
            val renamed = prefs.renamed[id]?.let { withLabel(p.item, it) } ?: p.item
            val (kind, entry) =
                when {
                    id in prefs.hidden -> SectionKind.HIDDEN to p.copy(item = renamed, group = null)
                    id in pinOrder -> SectionKind.PINNED to p.copy(item = renamed, group = null)
                    prefs.moved[id] != null -> prefs.moved.getValue(id) to p.copy(item = renamed, group = if (prefs.moved[id] == SectionKind.ADVANCED) p.group else null)
                    else -> p.item.home to p.copy(item = renamed)
                }
            sections.getOrPut(kind) { ArrayList() } += entry
        }
        val result =
            SectionKind.entries.mapNotNull { kind ->
                val entries = sections[kind] ?: return@mapNotNull null
                LayoutSection(kind, groups(kind, entries, pinOrder))
            }
        return RunLayout(result)
    }

    private fun groups(kind: SectionKind, entries: List<Placed>, pinOrder: List<String>): List<LayoutGroup> {
        val byPosition = compareBy<Placed, List<Int>>(LIST_ORDER) { it.sortKey }.thenBy { it.order }
        return when (kind) {
            SectionKind.PINNED -> listOf(LayoutGroup(null, entries.sortedBy { pinOrder.indexOf(it.item.id) }.map { it.item }))
            SectionKind.PROMPT ->
                listOf(LayoutGroup(null, entries.sortedWith(compareBy<Placed> { promptRank(it.item.label) }.then(byPosition)).map { it.item }))
            SectionKind.CORE -> {
                val ordered = entries.sortedWith(compareBy<Placed> { corePriority(it.item) }.then(byPosition))
                val grouped = ordered.groupBy { it.group }
                // Ungrouped first, then stages in order, then subgraph knobs.
                grouped.keys.sortedWith(compareBy<String?> { if (it == null) 0 else if (it.startsWith("Stage ")) 1 else 2 }.thenBy { it?.removePrefix("Stage ")?.toIntOrNull() ?: 0 })
                    .map { LayoutGroup(it, grouped.getValue(it).map { p -> p.item }) }
            }
            SectionKind.ADVANCED -> {
                val grouped = entries.sortedWith(byPosition).groupBy { it.group }
                val titles = grouped.keys.groupingBy { it?.substringBefore(NODE_MARK) }.eachCount()
                grouped.map { (key, items) ->
                    val title = key?.substringBefore(NODE_MARK)
                    val clash = title != null && titles.getValue(title) > 1
                    LayoutGroup(if (clash) "$title · node ${key!!.substringAfter(NODE_MARK)}" else title, items.map { it.item })
                }
            }
            SectionKind.MODELS -> {
                val grouped = entries.sortedWith(byPosition).groupBy { it.group }
                grouped.keys.sortedBy { it?.removePrefix("Stage ")?.toIntOrNull() ?: 0 }.map { LayoutGroup(it, grouped.getValue(it).map { p -> p.item }) }
            }
            else -> listOf(LayoutGroup(null, entries.sortedWith(byPosition).map { it.item }))
        }
    }

    private fun promptRank(label: String): Int =
        when {
            label.contains("system", ignoreCase = true) -> 2
            label.contains("negative", ignoreCase = true) -> 1
            else -> 0
        }

    private fun corePriority(item: LayoutItem): Int =
        when (item) {
            is SizeItem -> 1
            is FieldItem -> CORE_ORDER[item.field.name.lowercase()] ?: if (item.control == Control.SEED) 0 else 9
            is ToggleItem -> 10
        }

    private fun withLabel(item: LayoutItem, label: String): LayoutItem =
        when (item) {
            is FieldItem -> FieldItem(item.field, item.control, label, item.defaultLabel, item.home)
            is SizeItem -> SizeItem(item.width, item.height, label, item.defaultLabel, item.home)
            is ToggleItem -> ToggleItem(item.node, item.enabled, item.offMode, item.summary, item.children, label, item.defaultLabel, item.home)
        }

    // endregion

    companion object {
        private const val COLUMN_WIDTH = 200.0
        private const val NODE_MARK = "\u0001"

        private val SAMPLERS = setOf("KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced")

        private val CORE_ORDER =
            mapOf(
                "seed" to 0, "noise_seed" to 0, "aspect_ratio" to 1, "megapixels" to 1, "width" to 1, "height" to 1,
                "steps" to 2, "cfg" to 3, "guidance" to 3, "denoise" to 4, "sampler_name" to 5, "scheduler" to 6,
                "batch_size" to 7, "length" to 7,
            )

        private val CORE_NAMES = CORE_ORDER.keys

        private val NICE_NAMES =
            mapOf(
                "seed" to "Seed", "noise_seed" to "Seed", "steps" to "Steps", "cfg" to "CFG", "denoise" to "Denoise",
                "sampler_name" to "Sampler", "scheduler" to "Scheduler", "batch_size" to "Batch size",
                "unet_name" to "Diffusion model", "ckpt_name" to "Checkpoint", "clip_name" to "Text encoder",
                "clip_name1" to "Text encoder 1", "clip_name2" to "Text encoder 2", "vae_name" to "VAE",
                "lora_name" to "LoRA", "weight_dtype" to "Weight type", "strength_model" to "Strength",
                "strength_clip" to "CLIP strength", "megapixels" to "Megapixels", "aspect_ratio" to "Aspect ratio",
            )

        /** A raw widget name such as `unet_name`, as opposed to a label the author typed. */
        private val IDENTIFIER = Regex("[a-z0-9_.]+")

        /** Boolean names that say nothing without the node's title. */
        private val GENERIC_SWITCHES = setOf("switch", "enabled", "enable", "value", "boolean", "on")

        private val PROMPT_NAMES = setOf("text", "value", "string", "positive", "negative", "caption")

        /** Multiline strings that are settings, not prompts. */
        private val NOT_PROMPTS = setOf("delimiter", "separator", "find", "replace", "key", "pattern", "regex", "dense_blocks")

        private val MODEL_EXTENSIONS = listOf(".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin", ".sft", ".onnx", ".pt2")

        private val LIST_ORDER: Comparator<List<Int>> =
            Comparator { a, b ->
                for (i in 0 until minOf(a.size, b.size)) {
                    val c = a[i].compareTo(b[i])
                    if (c != 0) return@Comparator c
                }
                a.size.compareTo(b.size)
            }

        /** True when most choices are model files. */
        fun isModelList(choices: List<JsonElement>): Boolean {
            val names = choices.mapNotNull { (it as? JsonPrimitive)?.takeIf { p -> p.isString }?.content }.filter { it != "None" }
            if (names.isEmpty()) return false
            return names.count { n -> MODEL_EXTENSIONS.any { n.endsWith(it, ignoreCase = true) } } * 2 >= names.size
        }

        /** `snake_case` and `camelCase` names as words: `strength_model` → `Strength model`. */
        fun pretty(name: String): String {
            val words = name.replace(Regex("([a-z])([A-Z])"), "$1 $2").replace('_', ' ').replace('.', ' ').trim()
            // Acronyms such as VAE or CPU stay as they are; other words are lower case after the first.
            return words.split(' ').filter { it.isNotEmpty() }
                .joinToString(" ") { w -> if (w.length > 1 && w.all { it.isUpperCase() || it.isDigit() }) w else w.lowercase() }
                .replaceFirstChar { it.uppercase() }
        }

        /** Folder part of a model path (`flux2klein/x.safetensors` → `flux2klein`), or "" at the top. */
        fun folderOf(path: String): String = path.replace('\\', '/').substringBeforeLast('/', "")
    }
}
