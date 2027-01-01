package com.malillm.core.database

import com.malillm.core.model.BenchmarkResult
import com.malillm.core.model.CodeAndArtifactExtractor
import com.malillm.core.model.ExportedConversation
import com.malillm.core.model.ExportedMessage
import com.malillm.core.model.ExtractedArtifact
import com.malillm.core.model.ExtractedCodeBlock
import com.malillm.core.model.GenerationConfig
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.combine
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.util.UUID

class ChatRepository(private val dao: ConversationDao) {
    fun observeActiveConversations(): Flow<List<ConversationEntity>> = dao.observeActive()
    fun observeArchivedConversations(): Flow<List<ConversationEntity>> = dao.observeArchived()
    fun searchConversations(query: String): Flow<List<ConversationEntity>> =
        if (query.isBlank()) dao.observeActive() else dao.search(query.trim())

    fun observeMessages(conversationId: String): Flow<List<MessageEntity>> = dao.observeMessages(conversationId)

    fun observeAllCodeBlocks(): Flow<List<ExtractedCodeBlock>> =
        combine(dao.observeActive(), dao.observeAllAssistantMessages()) { convs, msgs ->
            val titleMap = convs.associate { it.id to it.title }
            msgs.flatMap { m ->
                CodeAndArtifactExtractor.extractCodeBlocks(
                    conversationId = m.conversationId,
                    conversationTitle = titleMap[m.conversationId] ?: "Conversation",
                    messageId = m.id,
                    content = m.content,
                    timestampMs = m.createdAtMs
                )
            }
        }

    fun observeAllArtifacts(): Flow<List<ExtractedArtifact>> =
        combine(dao.observeActive(), dao.observeAllAssistantMessages()) { convs, msgs ->
            val titleMap = convs.associate { it.id to it.title }
            msgs.flatMap { m ->
                CodeAndArtifactExtractor.extractArtifacts(
                    conversationId = m.conversationId,
                    conversationTitle = titleMap[m.conversationId] ?: "Conversation",
                    messageId = m.id,
                    content = m.content,
                    timestampMs = m.createdAtMs
                )
            }
        }

    suspend fun createConversation(
        title: String = "Nouvelle conversation",
        modelId: String = "",
        projectId: String? = null,
        systemPrompt: String = ""
    ): ConversationEntity {
        val now = System.currentTimeMillis()
        val conv = ConversationEntity(
            id = UUID.randomUUID().toString(),
            title = title,
            modelId = modelId,
            projectId = projectId,
            systemPrompt = systemPrompt,
            createdAtMs = now,
            updatedAtMs = now
        )
        dao.upsert(conv)
        return conv
    }

    suspend fun getConversation(id: String): ConversationEntity? = dao.getById(id)
    suspend fun getMessages(conversationId: String): List<MessageEntity> = dao.getMessages(conversationId)
    suspend fun upsertConversation(conv: ConversationEntity) = dao.upsert(conv)
    suspend fun deleteConversation(id: String) = dao.deleteById(id)
    suspend fun upsertMessage(msg: MessageEntity) = dao.upsertMessage(msg)
    suspend fun deleteMessagesFrom(conversationId: String, fromIndex: Int) =
        dao.deleteMessagesFrom(conversationId, fromIndex)
    suspend fun setFeedback(messageId: String, feedback: Int) = dao.updateFeedback(messageId, feedback)

    suspend fun exportConversation(conversationId: String): ExportedConversation? {
        val c = dao.getById(conversationId) ?: return null
        val msgs = dao.getMessages(conversationId)
        return ExportedConversation(
            id = c.id,
            title = c.title,
            modelId = c.modelId,
            systemPrompt = c.systemPrompt,
            createdAtMs = c.createdAtMs,
            updatedAtMs = c.updatedAtMs,
            messages = msgs.map { ExportedMessage(it.role, it.content, it.thinking, it.createdAtMs) }
        )
    }

    suspend fun exportAllConversations(): List<ExportedConversation> =
        dao.getAll().mapNotNull { exportConversation(it.id) }

    suspend fun importConversations(list: List<ExportedConversation>) {
        for (c in list) {
            dao.upsert(
                ConversationEntity(
                    id = c.id,
                    title = c.title,
                    modelId = c.modelId,
                    systemPrompt = c.systemPrompt,
                    createdAtMs = c.createdAtMs,
                    updatedAtMs = c.updatedAtMs
                )
            )
            c.messages.forEachIndexed { idx, m ->
                dao.upsertMessage(
                    MessageEntity(
                        id = "${c.id}_m_$idx",
                        conversationId = c.id,
                        role = m.role,
                        content = m.content,
                        thinking = m.thinking,
                        createdAtMs = m.timestampMs,
                        orderIndex = idx
                    )
                )
            }
        }
    }
}

class ProjectRepository(private val dao: ProjectDao) {
    fun observeProjects(): Flow<List<ProjectEntity>> = dao.observeAll()
    suspend fun getAll(): List<ProjectEntity> = dao.getAll()
    suspend fun upsert(project: ProjectEntity) = dao.upsert(project)
    suspend fun delete(id: String) = dao.deleteById(id)
}

class BenchmarkRepository(private val dao: BenchmarkDao) {
    fun observeHistory(): Flow<List<BenchmarkRunEntity>> = dao.observeHistory()

    suspend fun record(res: BenchmarkResult) {
        if (!res.ok) return
        dao.insert(
            BenchmarkRunEntity(
                modelId = res.modelId,
                modelName = res.modelName,
                quant = res.quant,
                backend = res.backend,
                deviceName = res.deviceName,
                promptTokens = res.promptTokens,
                genTokens = res.genTokens,
                prefillMs = res.prefillMs,
                decodeMs = res.decodeMs,
                prefillTokS = res.prefillTokS,
                decodeTokS = res.decodeTokS,
                gpuMb = res.gpuMb,
                kvCacheMb = res.kvCacheMb,
                createdAtMs = res.timestampMs
            )
        )
    }

    suspend fun delete(id: Long) = dao.deleteById(id)
    suspend fun clear() = dao.clearAll()
}

class ModelProfileRepository(private val dao: ModelProfileDao) {
    private val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }

    fun observeAll(): Flow<List<ModelProfileEntity>> = dao.observeAll()

    suspend fun getForModel(modelId: String): GenerationConfig? {
        val raw = dao.get(modelId)?.configJson ?: return null
        return runCatching { json.decodeFromString<GenerationConfig>(raw) }.getOrNull()
    }

    suspend fun saveForModel(modelId: String, config: GenerationConfig) {
        dao.upsert(
            ModelProfileEntity(
                modelId = modelId,
                configJson = json.encodeToString(config),
                updatedAtMs = System.currentTimeMillis()
            )
        )
    }

    suspend fun clearForModel(modelId: String) = dao.delete(modelId)
}
