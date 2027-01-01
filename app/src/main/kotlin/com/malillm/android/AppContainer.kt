package com.malillm.android

import android.content.Context
import com.malillm.core.database.BenchmarkRepository
import com.malillm.core.database.ChatRepository
import com.malillm.core.database.MaliDatabase
import com.malillm.core.database.ModelProfileRepository
import com.malillm.core.database.ProjectRepository
import com.malillm.core.inference.InferenceEngine
import com.malillm.core.inference.JniInferenceEngine
import com.malillm.core.network.ModelDownloader
import com.malillm.core.storage.ModelStorageManager
import com.malillm.core.storage.SafModelImporter
import com.malillm.core.storage.ShaderAssetExtractor
import com.malillm.core.ui.PreferencesRepository
import com.malillm.feature.artifacts.ArtifactsViewModel
import com.malillm.feature.benchmarks.BenchmarksViewModel
import com.malillm.feature.chat.ChatViewModel
import com.malillm.feature.code.CodeWorkspaceViewModel
import com.malillm.feature.downloads.DownloadsViewModel
import com.malillm.feature.models.ModelsViewModel
import com.malillm.feature.projects.ProjectsViewModel
import com.malillm.feature.settings.SettingsViewModel
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch

/**
 * Central manual dependency container keeping module boundaries explicit and test-friendly.
 */
class AppContainer(private val appContext: Context) {
    private val appExceptionHandler = kotlinx.coroutines.CoroutineExceptionHandler { _, throwable ->
        android.util.Log.e("mali-llm", "Uncaught background error", throwable)
    }
    private val appScope = CoroutineScope(SupervisorJob() + Dispatchers.IO + appExceptionHandler)

    val database: MaliDatabase = MaliDatabase.create(appContext)
    val chatRepository = ChatRepository(database.conversationDao())
    val projectRepository = ProjectRepository(database.projectDao())
    val benchmarkRepository = BenchmarkRepository(database.benchmarkDao())
    val modelProfileRepository = ModelProfileRepository(database.modelProfileDao())

    val preferencesRepository = PreferencesRepository(appContext)
    val shaderExtractor = ShaderAssetExtractor(appContext)
    val storageManager = ModelStorageManager(appContext)
    val safImporter = SafModelImporter(appContext, storageManager)

    val engine: InferenceEngine = JniInferenceEngine()

    private val offlineFlag = MutableStateFlow(true)

    val modelDownloader = ModelDownloader(
        modelsDir = storageManager.modelsDir,
        isOfflineMode = { offlineFlag.value },
        onDownloadCompleted = {
            appScope.launch {
                engine.rescanModels(storageManager.modelsDir.absolutePath)
            }
        }
    )

    val chatViewModel by lazy {
        ChatViewModel(engine, chatRepository, preferencesRepository, modelProfileRepository)
    }
    val modelsViewModel by lazy {
        ModelsViewModel(engine, storageManager, safImporter, preferencesRepository)
    }
    val downloadsViewModel by lazy {
        DownloadsViewModel(modelDownloader, preferencesRepository)
    }
    val benchmarksViewModel by lazy {
        BenchmarksViewModel(appContext, engine, benchmarkRepository)
    }
    val settingsViewModel by lazy {
        SettingsViewModel(
            preferencesRepository,
            engine,
            chatRepository,
            projectRepository,
            modelProfileRepository
        )
    }
    val projectsViewModel by lazy { ProjectsViewModel(projectRepository) }
    val codeViewModel by lazy { CodeWorkspaceViewModel(chatRepository) }
    val artifactsViewModel by lazy { ArtifactsViewModel(chatRepository) }

    init {
        appScope.launch {
            preferencesRepository.preferences.collect { prefs ->
                offlineFlag.value = prefs.offlineOnly
            }
        }
        bootstrapNativeEngine()
    }

    private fun bootstrapNativeEngine() {
        appScope.launch {
            try {
                val shaderDir = shaderExtractor.ensureExtracted()
                engine.initialize(shaderDir.absolutePath, storageManager.modelsDir.absolutePath)

                // Auto-select user's default model (or first ready model) without ever downloading anything
                val prefs = preferencesRepository.current()
                val models = engine.models.value
                val target = models.firstOrNull { it.id == prefs.defaultModelId && it.isAvailable }
                    ?: models.firstOrNull { it.isAvailable }
                if (target != null) {
                    val cfg = modelProfileRepository.getForModel(target.id) ?: prefs.generation
                    engine.selectModel(
                        target.id,
                        target.tokenizerPath.ifBlank { null },
                        cfg.contextLength,
                        cfg.useCpuBackend
                    )
                }
            } catch (t: Throwable) {
                android.util.Log.e("mali-llm", "Native engine bootstrap failed", t)
            }
        }
    }

    fun onTrimMemoryCritical() {
        appScope.launch {
            if (!engine.isGenerating.value) {
                engine.unloadModel()
            }
        }
    }

    fun shutdown() {
        engine.close()
    }
}
