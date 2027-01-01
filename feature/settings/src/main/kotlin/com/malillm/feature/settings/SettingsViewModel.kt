package com.malillm.feature.settings

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.malillm.core.database.ChatRepository
import com.malillm.core.database.ModelProfileRepository
import com.malillm.core.database.ProjectEntity
import com.malillm.core.database.ProjectRepository
import com.malillm.core.inference.InferenceEngine
import com.malillm.core.model.EngineHealth
import com.malillm.core.model.GenerationConfig
import com.malillm.core.model.InferenceProfile
import com.malillm.core.model.ModelCapabilities
import com.malillm.core.storage.BackupProject
import com.malillm.core.storage.BackupSerializer
import com.malillm.core.storage.MaliBackupBundle
import com.malillm.core.ui.AppPreferences
import com.malillm.core.ui.AppThemeMode
import com.malillm.core.ui.PreferencesRepository
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class SettingsViewModel(
    private val prefsRepo: PreferencesRepository,
    private val engine: InferenceEngine,
    private val chatRepo: ChatRepository,
    private val projectRepo: ProjectRepository,
    private val modelProfileRepo: ModelProfileRepository
) : ViewModel() {

    val preferences: StateFlow<AppPreferences> = prefsRepo.preferences
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), AppPreferences())

    val health: StateFlow<EngineHealth> = engine.health

    private val _status = MutableStateFlow<String?>(null)
    val status: StateFlow<String?> = _status.asStateFlow()

    fun capabilities(): ModelCapabilities = engine.activeCapabilities()

    fun clearStatus() { _status.value = null }

    fun setTheme(mode: AppThemeMode) {
        viewModelScope.launch { prefsRepo.setTheme(mode) }
    }

    fun setOfflineOnly(offline: Boolean) {
        viewModelScope.launch { prefsRepo.setOfflineOnly(offline) }
    }

    fun applyProfile(profile: InferenceProfile) {
        viewModelScope.launch {
            val cur = prefsRepo.current().generation
            prefsRepo.updateGeneration(cur.applyProfile(profile))
        }
    }

    fun updateGeneration(transform: (GenerationConfig) -> GenerationConfig) {
        viewModelScope.launch {
            val cur = prefsRepo.current().generation
            prefsRepo.updateGeneration(transform(cur).copy(profile = InferenceProfile.CUSTOM))
        }
    }

    fun saveProfileForActiveModel() {
        viewModelScope.launch {
            val activeId = engine.health.value.activeModelId
            if (activeId.isBlank()) {
                _status.value = "Chargez un modèle pour enregistrer son profil dédié"
                return@launch
            }
            val cfg = prefsRepo.current().generation
            modelProfileRepo.saveForModel(activeId, cfg)
            _status.value = "Profil sauvegardé pour ${engine.health.value.activeModelName}"
        }
    }

    suspend fun exportBackupJson(): String {
        val prefs = prefsRepo.current()
        val convs = chatRepo.exportAllConversations()
        val projects = projectRepo.getAll().map {
            BackupProject(it.id, it.name, it.description, it.systemPrompt, it.preferredModelId, it.updatedAtMs)
        }
        return BackupSerializer.encode(
            MaliBackupBundle(
                generationConfig = prefs.generation,
                conversations = convs,
                projects = projects
            )
        )
    }

    fun restoreFromBackupJson(rawJson: String) {
        viewModelScope.launch {
            runCatching {
                val bundle = BackupSerializer.decode(rawJson)
                prefsRepo.updateGeneration(bundle.generationConfig)
                chatRepo.importConversations(bundle.conversations)
                bundle.projects.forEach { p ->
                    projectRepo.upsert(
                        ProjectEntity(
                            id = p.id,
                            name = p.name,
                            description = p.description,
                            systemPrompt = p.systemPrompt,
                            preferredModelId = p.preferredModelId,
                            updatedAtMs = p.updatedAtMs
                        )
                    )
                }
                _status.value = "Restauré : ${bundle.conversations.size} conversation(s), ${bundle.projects.size} projet(s)"
            }.onFailure { err ->
                _status.value = "Échec restauration : ${err.message ?: "JSON invalide"}"
            }
        }
    }
}
