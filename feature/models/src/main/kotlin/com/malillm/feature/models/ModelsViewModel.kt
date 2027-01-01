package com.malillm.feature.models

import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.malillm.core.inference.InferenceEngine
import com.malillm.core.model.LocalModel
import com.malillm.core.storage.ImportProgress
import com.malillm.core.storage.ModelStorageManager
import com.malillm.core.storage.SafModelImporter
import com.malillm.core.ui.PreferencesRepository
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

class ModelsViewModel(
    private val engine: InferenceEngine,
    private val storage: ModelStorageManager,
    private val importer: SafModelImporter,
    private val prefsRepo: PreferencesRepository
) : ViewModel() {

    val models: StateFlow<List<LocalModel>> = engine.models
    val isSwitching: StateFlow<Boolean> = engine.isSwitchingModel

    private val _status = MutableStateFlow<String?>(null)
    val status: StateFlow<String?> = _status.asStateFlow()

    private val _importProgress = MutableStateFlow<ImportProgress.Copying?>(null)
    val importProgress: StateFlow<ImportProgress.Copying?> = _importProgress.asStateFlow()

    fun clearStatus() { _status.value = null }

    fun rescan() {
        viewModelScope.launch { engine.rescanModels(storage.modelsDir.absolutePath) }
    }

    fun load(model: LocalModel) {
        viewModelScope.launch {
            val res = engine.selectModel(model.id, model.tokenizerPath.ifBlank { null }, 4096, false)
            _status.value = if (res.ok) "${model.name} chargé" else (res.error ?: "Échec du chargement")
        }
    }

    fun unload() {
        viewModelScope.launch { engine.unloadModel() }
    }

    fun setDefault(model: LocalModel) {
        viewModelScope.launch {
            prefsRepo.setDefaultModel(model.id)
            _status.value = "${model.name} défini par défaut"
        }
    }

    fun delete(model: LocalModel) {
        viewModelScope.launch {
            if (model.isActive) engine.unloadModel()
            val ok = storage.deleteModelFile(model.path)
            engine.rescanModels(storage.modelsDir.absolutePath)
            _status.value = if (ok) "${model.name} supprimé" else "Suppression impossible"
        }
    }

    fun importFromUris(uris: List<Uri>) {
        viewModelScope.launch {
            importer.importUris(uris).collect { p ->
                when (p) {
                    is ImportProgress.Copying -> _importProgress.value = p
                    is ImportProgress.ImportedFile -> p.warning?.let { _status.value = it }
                    is ImportProgress.Completed -> {
                        _importProgress.value = null
                        engine.rescanModels(storage.modelsDir.absolutePath)
                        _status.value = "${p.imported.size} fichier(s) importé(s)" +
                            if (p.skippedDuplicates.isNotEmpty()) ", ${p.skippedDuplicates.size} doublon(s) ignoré(s)" else ""
                    }
                    is ImportProgress.Failed -> {
                        _importProgress.value = null
                        _status.value = p.message
                    }
                }
            }
        }
    }
}
