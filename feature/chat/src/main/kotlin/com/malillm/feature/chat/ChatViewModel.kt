package com.malillm.feature.chat

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.malillm.core.database.ChatRepository
import com.malillm.core.database.ConversationEntity
import com.malillm.core.database.MessageEntity
import com.malillm.core.database.ModelProfileRepository
import com.malillm.core.inference.InferenceEngine
import com.malillm.core.inference.InferenceEvent
import com.malillm.core.model.ChatTurn
import com.malillm.core.model.ConversationFormatter
import com.malillm.core.model.EngineHealth
import com.malillm.core.model.GenerationConfig
import com.malillm.core.model.LocalModel
import com.malillm.core.model.MessageStats
import com.malillm.core.model.ThinkingSplitter
import com.malillm.core.ui.PreferencesRepository
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.util.UUID

data class PendingAttachment(
    val name: String,
    val content: String
)

data class StreamingMessageState(
    val messageId: String,
    val rawText: String = "",
    val thinking: String = "",
    val answer: String = "",
    val isThinkingOpen: Boolean = false,
    val promptTokens: Int = 0,
    val prefillTokS: Double = 0.0,
    val decodeTokS: Double = 0.0,
    val generatedTokens: Int = 0
)

@OptIn(ExperimentalCoroutinesApi::class)
class ChatViewModel(
    private val engine: InferenceEngine,
    private val chatRepo: ChatRepository,
    private val prefsRepo: PreferencesRepository,
    private val modelProfileRepo: ModelProfileRepository
) : ViewModel() {

    private val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }

    private val _searchQuery = MutableStateFlow("")
    val searchQuery: StateFlow<String> = _searchQuery.asStateFlow()

    val conversations: StateFlow<List<ConversationEntity>> = _searchQuery
        .flatMapLatest { q -> chatRepo.searchConversations(q) }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val archivedConversations: StateFlow<List<ConversationEntity>> = chatRepo
        .observeArchivedConversations()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    private val _activeConversationId = MutableStateFlow<String?>(null)
    val activeConversationId: StateFlow<String?> = _activeConversationId.asStateFlow()

    val messages: StateFlow<List<MessageEntity>> = _activeConversationId
        .flatMapLatest { id -> if (id == null) flowOf(emptyList()) else chatRepo.observeMessages(id) }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val models: StateFlow<List<LocalModel>> = engine.models
    val health: StateFlow<EngineHealth> = engine.health
    val isGenerating: StateFlow<Boolean> = engine.isGenerating
    val isSwitchingModel: StateFlow<Boolean> = engine.isSwitchingModel

    private val _streaming = MutableStateFlow<StreamingMessageState?>(null)
    val streaming: StateFlow<StreamingMessageState?> = _streaming.asStateFlow()

    private val _attachments = MutableStateFlow<List<PendingAttachment>>(emptyList())
    val attachments: StateFlow<List<PendingAttachment>> = _attachments.asStateFlow()

    private val _bannerMessage = MutableStateFlow<String?>(null)
    val bannerMessage: StateFlow<String?> = _bannerMessage.asStateFlow()

    private var streamJob: Job? = null

    fun setSearchQuery(q: String) {
        _searchQuery.value = q
    }

    fun clearBanner() {
        _bannerMessage.value = null
    }

    fun addAttachment(name: String, content: String) {
        _attachments.value = _attachments.value + PendingAttachment(name, content)
    }

    fun removeAttachment(index: Int) {
        _attachments.value = _attachments.value.filterIndexed { i, _ -> i != index }
    }

    private fun cancelStreaming() {
        engine.abortGeneration()
        streamJob?.cancel()
        _streaming.value = null
    }

    fun openConversation(id: String) {
        cancelStreaming()
        viewModelScope.launch {
            _activeConversationId.value = id
            val conv = chatRepo.getConversation(id)
            if (conv != null && conv.modelId.isNotBlank() && conv.modelId != engine.health.value.activeModelId) {
                val exists = engine.models.value.any { it.id == conv.modelId && it.isAvailable }
                if (exists) {
                    val prefs = prefsRepo.current()
                    val cfg = modelProfileRepo.getForModel(conv.modelId) ?: prefs.generation
                    engine.selectModel(conv.modelId, null, cfg.contextLength, cfg.useCpuBackend)
                }
            }
        }
    }

    fun startNewConversation(projectId: String? = null, systemPrompt: String = "", preferredModelId: String = "") {
        cancelStreaming()
        viewModelScope.launch {
            engine.resetCache()
            val modelId = preferredModelId.ifBlank { engine.health.value.activeModelId }
            val conv = chatRepo.createConversation(
                title = "Nouvelle conversation",
                modelId = modelId,
                projectId = projectId,
                systemPrompt = systemPrompt
            )
            _activeConversationId.value = conv.id
            if (preferredModelId.isNotBlank() && preferredModelId != engine.health.value.activeModelId) {
                val cfg = modelProfileRepo.getForModel(preferredModelId) ?: prefsRepo.current().generation
                engine.selectModel(preferredModelId, null, cfg.contextLength, cfg.useCpuBackend)
            }
        }
    }

    fun selectModel(model: LocalModel) {
        viewModelScope.launch {
            val prefs = prefsRepo.current()
            val cfg = modelProfileRepo.getForModel(model.id) ?: prefs.generation
            val res = engine.selectModel(model.id, model.tokenizerPath.ifBlank { null }, cfg.contextLength, cfg.useCpuBackend)
            if (!res.ok) {
                _bannerMessage.value = res.error ?: "Impossible de charger ${model.name}"
                return@launch
            }
            val convId = _activeConversationId.value
            if (convId != null) {
                val conv = chatRepo.getConversation(convId)
                if (conv != null) {
                    chatRepo.upsertConversation(conv.copy(modelId = model.id, updatedAtMs = System.currentTimeMillis()))
                }
            }
        }
    }

    fun renameConversation(id: String, newTitle: String) {
        viewModelScope.launch {
            val conv = chatRepo.getConversation(id) ?: return@launch
            if (newTitle.isNotBlank()) {
                chatRepo.upsertConversation(conv.copy(title = newTitle.trim(), updatedAtMs = System.currentTimeMillis()))
            }
        }
    }

    fun updateConversationSystemPrompt(id: String, prompt: String) {
        viewModelScope.launch {
            val conv = chatRepo.getConversation(id) ?: return@launch
            chatRepo.upsertConversation(conv.copy(systemPrompt = prompt.trim(), updatedAtMs = System.currentTimeMillis()))
            engine.resetCache()
        }
    }

    fun togglePin(id: String) {
        viewModelScope.launch {
            val conv = chatRepo.getConversation(id) ?: return@launch
            chatRepo.upsertConversation(conv.copy(isPinned = !conv.isPinned))
        }
    }

    fun toggleArchive(id: String) {
        viewModelScope.launch {
            val conv = chatRepo.getConversation(id) ?: return@launch
            chatRepo.upsertConversation(conv.copy(isArchived = !conv.isArchived))
            if (_activeConversationId.value == id && !conv.isArchived) {
                _activeConversationId.value = null
            }
        }
    }

    fun deleteConversation(id: String) {
        viewModelScope.launch {
            chatRepo.deleteConversation(id)
            if (_activeConversationId.value == id) {
                _activeConversationId.value = null
                engine.resetCache()
            }
        }
    }

    fun setFeedback(messageId: String, value: Int) {
        viewModelScope.launch { chatRepo.setFeedback(messageId, value) }
    }

    fun stopGeneration() {
        engine.abortGeneration()
    }

    fun sendMessage(rawPrompt: String, enableThinkingOverride: Boolean? = null) {
        val text = rawPrompt.trim()
        val pending = _attachments.value
        if (text.isEmpty() && pending.isEmpty()) return
        if (engine.isGenerating.value) return

        val composed = buildString {
            pending.forEach { att ->
                appendLine("[Pièce jointe : ${att.name}]")
                appendLine("```")
                appendLine(att.content.take(12_000))
                appendLine("```")
                appendLine()
            }
            append(text)
        }.trim()
        _attachments.value = emptyList()

        viewModelScope.launch {
            val conv = ensureActiveConversation(text.ifBlank { pending.first().name })
            val existing = chatRepo.getMessages(conv.id)
            val userMsg = MessageEntity(
                id = UUID.randomUUID().toString(),
                conversationId = conv.id,
                role = "user",
                content = composed,
                orderIndex = existing.size
            )
            chatRepo.upsertMessage(userMsg)
            if (existing.isEmpty() || conv.title == "Nouvelle conversation") {
                chatRepo.upsertConversation(
                    conv.copy(
                        title = ConversationFormatter.autoTitleFromPrompt(text.ifBlank { pending.first().name }),
                        updatedAtMs = System.currentTimeMillis()
                    )
                )
            }
            launchGeneration(conv, existing + userMsg, enableThinkingOverride)
        }
    }

    fun editUserMessageAndResend(message: MessageEntity, newContent: String) {
        val trimmed = newContent.trim()
        if (trimmed.isEmpty()) return
        viewModelScope.launch {
            val conv = chatRepo.getConversation(message.conversationId) ?: return@launch
            engine.abortGeneration()
            engine.resetCache()
            chatRepo.deleteMessagesFrom(conv.id, message.orderIndex)
            val updated = message.copy(content = trimmed, createdAtMs = System.currentTimeMillis())
            chatRepo.upsertMessage(updated)
            val history = chatRepo.getMessages(conv.id)
            launchGeneration(conv, history, null)
        }
    }

    fun regenerateFrom(assistantMessage: MessageEntity) {
        viewModelScope.launch {
            val conv = chatRepo.getConversation(assistantMessage.conversationId) ?: return@launch
            engine.abortGeneration()
            engine.resetCache()
            chatRepo.deleteMessagesFrom(conv.id, assistantMessage.orderIndex)
            val history = chatRepo.getMessages(conv.id)
            if (history.isNotEmpty()) {
                launchGeneration(conv, history, null)
            }
        }
    }

    suspend fun exportActiveMarkdown(): String? {
        val id = _activeConversationId.value ?: return null
        val exp = chatRepo.exportConversation(id) ?: return null
        return ConversationFormatter.toMarkdown(exp)
    }

    suspend fun exportActiveJson(): String? {
        val id = _activeConversationId.value ?: return null
        val exp = chatRepo.exportConversation(id) ?: return null
        return ConversationFormatter.toJson(exp)
    }

    private suspend fun ensureActiveConversation(firstPrompt: String): ConversationEntity {
        val currentId = _activeConversationId.value
        if (currentId != null) {
            chatRepo.getConversation(currentId)?.let { return it }
        }
        val conv = chatRepo.createConversation(
            title = ConversationFormatter.autoTitleFromPrompt(firstPrompt),
            modelId = engine.health.value.activeModelId
        )
        _activeConversationId.value = conv.id
        return conv
    }

    private suspend fun ensureModelReady(preferredId: String): Boolean {
        if (engine.health.value.activeModelId.isNotBlank()) return true
        val target = engine.models.value.firstOrNull { it.id == preferredId && it.isAvailable }
            ?: engine.models.value.firstOrNull { it.isAvailable }
        if (target == null) {
            _bannerMessage.value = "Aucun modèle local disponible. Importez un fichier MALI .bin dans Modèles."
            return false
        }
        val prefs = prefsRepo.current()
        val cfg = modelProfileRepo.getForModel(target.id) ?: prefs.generation
        val res = engine.selectModel(target.id, target.tokenizerPath.ifBlank { null }, cfg.contextLength, cfg.useCpuBackend)
        if (!res.ok) {
            _bannerMessage.value = res.error ?: "Erreur de chargement du modèle"
            return false
        }
        return true
    }

    private fun launchGeneration(
        conv: ConversationEntity,
        history: List<MessageEntity>,
        thinkingOverride: Boolean?
    ) {
        streamJob?.cancel()
        streamJob = viewModelScope.launch {
          try {
            if (!ensureModelReady(conv.modelId)) return@launch

            val prefs = prefsRepo.current()
            val activeId = engine.health.value.activeModelId
            val baseCfg: GenerationConfig = modelProfileRepo.getForModel(activeId) ?: prefs.generation
            val effectiveCfg = baseCfg.copy(
                enableThinking = thinkingOverride ?: baseCfg.enableThinking
            )

            val sysPrompt = conv.systemPrompt.ifBlank { effectiveCfg.systemPrompt }
            val turns = buildList {
                if (sysPrompt.isNotBlank()) add(ChatTurn("system", sysPrompt))
                history.forEach { add(ChatTurn(it.role, it.content)) }
            }

            val assistantId = UUID.randomUUID().toString()
            val implicitThink = engine.health.value.implicitThink
            val rawBuilder = StringBuilder()
            _streaming.value = StreamingMessageState(messageId = assistantId)

            var finalStats = MessageStats()
            var errorMsg: String? = null

            engine.generateChat(turns, effectiveCfg).collect { ev ->
                when (ev) {
                    is InferenceEvent.Prefill -> {
                        _streaming.value = _streaming.value?.copy(
                            promptTokens = ev.promptTokens,
                            prefillTokS = ev.prefillTokS
                        )
                    }
                    is InferenceEvent.Token -> {
                        rawBuilder.append(ev.text)
                        val raw = rawBuilder.toString()
                        val split = ThinkingSplitter.split(raw, implicitThink, effectiveCfg.enableThinking)
                        _streaming.value = _streaming.value?.copy(
                            rawText = raw,
                            thinking = split.thinking,
                            answer = split.answer,
                            isThinkingOpen = split.isThinkingOpen,
                            decodeTokS = ev.decodeTokS,
                            generatedTokens = ev.generatedTokens
                        )
                    }
                    is InferenceEvent.Completed -> {
                        finalStats = ev.stats
                    }
                    is InferenceEvent.Error -> {
                        errorMsg = ev.message
                    }
                }
            }

            val finalRaw = rawBuilder.toString()
            val finalSplit = ThinkingSplitter.split(finalRaw, implicitThink, effectiveCfg.enableThinking)
            val answerText = finalSplit.answer.ifBlank {
                if (errorMsg != null) "Erreur : $errorMsg" else finalRaw
            }

            if (answerText.isNotBlank() || finalSplit.thinking.isNotBlank()) {
                chatRepo.upsertMessage(
                    MessageEntity(
                        id = assistantId,
                        conversationId = conv.id,
                        role = "assistant",
                        content = answerText,
                        thinking = finalSplit.thinking,
                        statsJson = json.encodeToString(finalStats),
                        orderIndex = history.size
                    )
                )
                chatRepo.upsertConversation(
                    conv.copy(
                        modelId = activeId.ifBlank { conv.modelId },
                        updatedAtMs = System.currentTimeMillis()
                    )
                )
            } else if (errorMsg != null) {
                _bannerMessage.value = errorMsg
            }
          } finally {
            _streaming.value = null
          }
        }
    }
}
