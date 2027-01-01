package com.malillm.core.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ContentParsersTest {

    @Test
    fun splitsExplicitThinkBlock() {
        val raw = "<think>Analyse étape par étape</think>\nVoici la réponse finale."
        val res = ThinkingSplitter.split(raw, implicitOpen = false, enableThinking = true)
        assertEquals("Analyse étape par étape", res.thinking)
        assertEquals("Voici la réponse finale.", res.answer)
        assertFalse(res.isThinkingOpen)
    }

    @Test
    fun splitsImplicitMiniCpm5ThinkBlock() {
        val streaming = "Calcul mental en cours..."
        val s1 = ThinkingSplitter.split(streaming, implicitOpen = true, enableThinking = true)
        assertEquals("Calcul mental en cours...", s1.thinking)
        assertEquals("", s1.answer)
        assertTrue(s1.isThinkingOpen)

        val done = "Calcul mental en cours...</think>\n42."
        val s2 = ThinkingSplitter.split(done, implicitOpen = true, enableThinking = true)
        assertEquals("Calcul mental en cours...", s2.thinking)
        assertEquals("42.", s2.answer)
        assertFalse(s2.isThinkingOpen)
    }

    @Test
    fun extractsCodeBlocksAndTablesAsArtifacts() {
        val md = """
            Voici un shader Vulkan :
            ```glsl
            #version 450
            layout(local_size_x = 16) in;
            void main() {
                uint idx = gl_GlobalInvocationID.x;
                // SDOT compute kernel
            }
            ```
            | Modèle | Decode |
            | --- | --- |
            | MiniCPM5 Q4_0 | 24.0 tok/s |
            | MiniCPM5 Q8_0 | 16.2 tok/s |
        """.trimIndent()

        val codes = CodeAndArtifactExtractor.extractCodeBlocks("c1", "Vulkan", "m1", md, 100L)
        assertEquals(1, codes.size)
        assertEquals("glsl", codes[0].language)
        assertEquals(6, codes[0].lineCount)
        assertFalse(codes[0].isDiff)

        val arts = CodeAndArtifactExtractor.extractArtifacts("c1", "Vulkan", "m1", md, 100L)
        assertEquals(2, arts.size)
        assertEquals(ArtifactKind.CODE, arts[0].kind)
        assertEquals(ArtifactKind.TABLE, arts[1].kind)
    }

    @Test
    fun generatesCleanAutoTitleAndExportsMarkdown() {
        assertEquals("Explique Vulkan 1.3", ConversationFormatter.autoTitleFromPrompt("  Explique\nVulkan   1.3 "))
        val conv = ExportedConversation(
            id = "1",
            title = "Test Vulkan",
            modelId = "minicpm5-2b-q4-0",
            createdAtMs = 1L,
            updatedAtMs = 2L,
            messages = listOf(
                ExportedMessage("user", "Bonjour"),
                ExportedMessage("assistant", "Salut !", thinking = "Raisonnement")
            )
        )
        val md = ConversationFormatter.toMarkdown(conv)
        assertTrue(md.contains("# Test Vulkan"))
        assertTrue(md.contains("<details><summary>Réflexion</summary>"))
        assertTrue(ConversationFormatter.toJson(conv).contains("\"modelId\": \"minicpm5-2b-q4-0\""))
    }
}
