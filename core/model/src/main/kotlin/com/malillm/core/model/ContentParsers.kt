package com.malillm.core.model

import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

data class SplitThought(
    val thinking: String,
    val answer: String,
    val isThinkingOpen: Boolean
)

/**
 * Splits model output into optional diagnostic reasoning (<think>...</think>) and user-facing prose.
 * Supports both:
 *  - Explicit `<think>...</think>` emitted in output (e.g. Qwen3)
 *  - Implicit open `<think>` appended by chat template before token 0 (e.g. MiniCPM5-2B)
 */
object ThinkingSplitter {
    private const val OPEN_TAG = "<think>"
    private const val CLOSE_TAG = "</think>"

    fun split(raw: String, implicitOpen: Boolean, enableThinking: Boolean): SplitThought {
        if (raw.isEmpty()) return SplitThought("", "", false)

        val closeIdx = raw.indexOf(CLOSE_TAG)
        val openIdx = raw.indexOf(OPEN_TAG)

        // Case 1: Explicit <think> ... </think>
        if (openIdx >= 0) {
            return if (closeIdx > openIdx) {
                val thought = raw.substring(openIdx + OPEN_TAG.length, closeIdx).trim()
                val before = raw.substring(0, openIdx)
                val after = raw.substring(closeIdx + CLOSE_TAG.length).trimStart('\n', '\r')
                SplitThought(thought, (before + after).trim(), false)
            } else {
                val thought = raw.substring(openIdx + OPEN_TAG.length).trimStart('\n', '\r')
                val before = raw.substring(0, openIdx).trim()
                SplitThought(thought, before, true)
            }
        }

        // Case 2: Implicit open <think> from template (MiniCPM5-2B)
        if (implicitOpen && enableThinking) {
            return if (closeIdx >= 0) {
                val thought = raw.substring(0, closeIdx).trim()
                val answer = raw.substring(closeIdx + CLOSE_TAG.length).trimStart('\n', '\r')
                SplitThought(thought, answer, false)
            } else {
                SplitThought(raw.trimStart('\n', '\r'), "", true)
            }
        }

        // Case 3: Orphan closing tag (safety guard)
        if (closeIdx >= 0) {
            val thought = raw.substring(0, closeIdx).trim()
            val answer = raw.substring(closeIdx + CLOSE_TAG.length).trimStart('\n', '\r')
            return SplitThought(thought, answer, false)
        }

        return SplitThought("", raw, false)
    }
}

@Serializable
data class ExtractedCodeBlock(
    val id: String,
    val conversationId: String,
    val conversationTitle: String,
    val language: String,
    val code: String,
    val lineCount: Int,
    val isDiff: Boolean,
    val timestampMs: Long
)

@Serializable
enum class ArtifactKind(val label: String) {
    CODE("Code"),
    TABLE("Tableau"),
    DOCUMENT("Document"),
    JSON("JSON")
}

@Serializable
data class ExtractedArtifact(
    val id: String,
    val conversationId: String,
    val conversationTitle: String,
    val title: String,
    val kind: ArtifactKind,
    val language: String,
    val content: String,
    val timestampMs: Long
)

object CodeAndArtifactExtractor {
    private val FENCE_REGEX = Regex("```([a-zA-Z0-9_+.#-]*)\\r?\\n([\\s\\S]*?)```")
    private val TABLE_REGEX = Regex("(?m)^\\|.+\\|\\r?\\n\\|[\\s:|-]+\\|(?:\\r?\\n\\|.+\\|)+")

    fun extractCodeBlocks(
        conversationId: String,
        conversationTitle: String,
        messageId: String,
        content: String,
        timestampMs: Long
    ): List<ExtractedCodeBlock> {
        return FENCE_REGEX.findAll(content).mapIndexed { idx, match ->
            val langRaw = match.groupValues[1].trim().lowercase()
            val lang = langRaw.ifEmpty { "text" }
            val code = match.groupValues[2].trimEnd()
            val lines = if (code.isEmpty()) 0 else code.count { it == '\n' } + 1
            val isDiff = lang == "diff" || lang == "patch" ||
                (code.contains("\n+++ ") && code.contains("\n--- "))
            ExtractedCodeBlock(
                id = "${messageId}_code_$idx",
                conversationId = conversationId,
                conversationTitle = conversationTitle,
                language = lang,
                code = code,
                lineCount = lines,
                isDiff = isDiff,
                timestampMs = timestampMs
            )
        }.filter { it.code.isNotBlank() }.toList()
    }

    fun extractArtifacts(
        conversationId: String,
        conversationTitle: String,
        messageId: String,
        content: String,
        timestampMs: Long
    ): List<ExtractedArtifact> {
        val items = mutableListOf<ExtractedArtifact>()

        FENCE_REGEX.findAll(content).forEachIndexed { idx, match ->
            val lang = match.groupValues[1].trim().lowercase().ifEmpty { "text" }
            val body = match.groupValues[2].trimEnd()
            val lines = body.count { it == '\n' } + 1
            if (lines >= 5 || body.length >= 160) {
                val kind = when (lang) {
                    "json" -> ArtifactKind.JSON
                    "md", "markdown", "txt" -> ArtifactKind.DOCUMENT
                    else -> ArtifactKind.CODE
                }
                items += ExtractedArtifact(
                    id = "${messageId}_art_code_$idx",
                    conversationId = conversationId,
                    conversationTitle = conversationTitle,
                    title = "${lang.uppercase()} · $lines lignes",
                    kind = kind,
                    language = lang,
                    content = body,
                    timestampMs = timestampMs
                )
            }
        }

        TABLE_REGEX.findAll(content).forEachIndexed { idx, match ->
            val table = match.value.trim()
            val rows = table.lines().size - 2
            if (rows >= 1) {
                items += ExtractedArtifact(
                    id = "${messageId}_art_tbl_$idx",
                    conversationId = conversationId,
                    conversationTitle = conversationTitle,
                    title = "Tableau ($rows lignes)",
                    kind = ArtifactKind.TABLE,
                    language = "markdown",
                    content = table,
                    timestampMs = timestampMs
                )
            }
        }

        return items
    }
}

@Serializable
data class ExportedMessage(
    val role: String,
    val content: String,
    val thinking: String = "",
    val timestampMs: Long = 0L
)

@Serializable
data class ExportedConversation(
    val id: String,
    val title: String,
    val modelId: String,
    val systemPrompt: String = "",
    val createdAtMs: Long,
    val updatedAtMs: Long,
    val messages: List<ExportedMessage>
)

object ConversationFormatter {
    private val prettyJson = Json { prettyPrint = true; encodeDefaults = true }

    fun autoTitleFromPrompt(prompt: String, maxLen: Int = 46): String {
        val cleaned = prompt
            .replace(Regex("```[\\s\\S]*?```"), " ")
            .replace(Regex("[\\r\\n\\t]+"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
        if (cleaned.isEmpty()) return "Nouvelle conversation"
        return if (cleaned.length <= maxLen) cleaned else cleaned.take(maxLen - 1).trimEnd() + "…"
    }

    fun toMarkdown(conv: ExportedConversation): String = buildString {
        appendLine("# ${conv.title}")
        appendLine()
        appendLine("- **Modèle** : ${conv.modelId.ifBlank { "auto" }}")
        if (conv.systemPrompt.isNotBlank()) {
            appendLine("- **Prompt système** : ${conv.systemPrompt}")
        }
        appendLine()
        appendLine("---")
        appendLine()
        for (m in conv.messages) {
            val heading = when (m.role) {
                "user" -> "## Utilisateur"
                "assistant" -> "## Assistant"
                else -> "## Système"
            }
            appendLine(heading)
            appendLine()
            if (m.thinking.isNotBlank()) {
                appendLine("<details><summary>Réflexion</summary>")
                appendLine()
                appendLine(m.thinking)
                appendLine()
                appendLine("</details>")
                appendLine()
            }
            appendLine(m.content)
            appendLine()
        }
    }

    fun toJson(conv: ExportedConversation): String = prettyJson.encodeToString(conv)
}
