package com.malillm.feature.downloads

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.malillm.core.model.DownloadableModel
import com.malillm.core.model.ModelSource
import com.malillm.core.model.OfficialArchitectureSource
import com.malillm.core.network.DownloadTaskState
import com.malillm.core.network.ModelDownloader
import com.malillm.core.ui.PreferencesRepository
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import java.util.UUID

class DownloadsViewModel(
    private val downloader: ModelDownloader,
    private val prefsRepo: PreferencesRepository,
    val sources: List<ModelSource> = listOf(OfficialArchitectureSource)
) : ViewModel() {

    val tasks: StateFlow<List<DownloadTaskState>> = downloader.tasks
        .map { it.values.toList() }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val offlineOnly: StateFlow<Boolean> = prefsRepo.preferences
        .map { it.offlineOnly }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), true)

    val catalog: List<DownloadableModel> = sources.flatMap { it.catalog() }

    fun setOfflineOnly(offline: Boolean) {
        viewModelScope.launch { prefsRepo.setOfflineOnly(offline) }
    }

    fun startCustomDownload(title: String, url: String, fileName: String, sha256: String) {
        val cleanName = fileName.trim().ifBlank {
            url.substringAfterLast('/').substringBefore('?').ifBlank { "model_${System.currentTimeMillis()}.bin" }
        }
        val cleanTitle = title.trim().ifBlank { cleanName }
        downloader.startOrResume(
            id = "dl_${UUID.randomUUID().toString().take(8)}",
            title = cleanTitle,
            url = url.trim(),
            fileName = cleanName,
            expectedSha256 = sha256.trim().ifBlank { null }
        )
    }

    fun resumeTask(task: DownloadTaskState) {
        downloader.startOrResume(
            id = task.id,
            title = task.title,
            url = task.url,
            fileName = task.fileName,
            expectedSha256 = task.expectedSha256
        )
    }

    fun pauseTask(id: String) = downloader.pause(id)
    fun cancelTask(id: String) = downloader.cancel(id)
}
