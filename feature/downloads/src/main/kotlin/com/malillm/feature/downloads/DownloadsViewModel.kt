package com.malillm.feature.downloads

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.malillm.core.model.DownloadableModel
import com.malillm.core.model.ModelSource
import com.malillm.core.model.OfficialArchitectureSource
import com.malillm.core.network.DownloadTaskState
import com.malillm.core.network.ModelDownloader
import com.malillm.core.ui.PreferencesRepository
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import java.net.URLEncoder
import java.util.UUID
import java.util.concurrent.TimeUnit

data class RemoteRepoFile(
    val repoId: String,
    val path: String,
    val fileName: String,
    val sizeBytes: Long,
    val downloadUrl: String
)

class DownloadsViewModel(
    private val downloader: ModelDownloader,
    private val prefsRepo: PreferencesRepository,
    val sources: List<ModelSource> = listOf(OfficialArchitectureSource)
) : ViewModel() {

    private val httpClient = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(20, TimeUnit.SECONDS)
        .followRedirects(true)
        .build()

    val tasks: StateFlow<List<DownloadTaskState>> = downloader.tasks
        .map { it.values.toList() }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val offlineOnly: StateFlow<Boolean> = prefsRepo.preferences
        .map { it.offlineOnly }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), true)

    val catalog: List<DownloadableModel> = sources.flatMap { it.catalog() }

    private val _repoQuery = MutableStateFlow("")
    val repoQuery: StateFlow<String> = _repoQuery.asStateFlow()

    private val _remoteFiles = MutableStateFlow<List<RemoteRepoFile>>(emptyList())
    val remoteFiles: StateFlow<List<RemoteRepoFile>> = _remoteFiles.asStateFlow()

    private val _isSearching = MutableStateFlow(false)
    val isSearching: StateFlow<Boolean> = _isSearching.asStateFlow()

    private val _searchMessage = MutableStateFlow<String?>(null)
    val searchMessage: StateFlow<String?> = _searchMessage.asStateFlow()

    fun setOfflineOnly(offline: Boolean) {
        viewModelScope.launch { prefsRepo.setOfflineOnly(offline) }
    }

    fun setRepoQuery(value: String) {
        _repoQuery.value = value
    }

    fun normalizeDownloadUrl(raw: String): String {
        val trimmed = raw.trim()
        if (trimmed.contains("huggingface.co/") && trimmed.contains("/blob/")) {
            return trimmed.replace("/blob/", "/resolve/")
        }
        return trimmed
    }

    fun inferFileName(url: String): String {
        val clean = normalizeDownloadUrl(url)
        return clean.substringAfterLast('/').substringBefore('?').substringBefore('#')
            .ifBlank { "model_${System.currentTimeMillis()}.bin" }
    }

    fun startCustomDownload(title: String, url: String, fileName: String, sha256: String) {
        val cleanUrl = normalizeDownloadUrl(url)
        val cleanName = fileName.trim().ifBlank { inferFileName(cleanUrl) }
        val cleanTitle = title.trim().ifBlank { cleanName }
        viewModelScope.launch {
            if (offlineOnly.value) {
                prefsRepo.setOfflineOnly(false)
            }
            downloader.startOrResume(
                id = "dl_${UUID.randomUUID().toString().take(8)}",
                title = cleanTitle,
                url = cleanUrl,
                fileName = cleanName,
                expectedSha256 = sha256.trim().ifBlank { null }
            )
        }
    }

    fun downloadRemoteFile(file: RemoteRepoFile) {
        startCustomDownload(
            title = file.fileName,
            url = file.downloadUrl,
            fileName = file.fileName,
            sha256 = ""
        )
    }

    fun browseHuggingFaceRepo(rawInput: String) {
        val cleaned = rawInput.trim()
            .removePrefix("https://huggingface.co/")
            .removePrefix("http://huggingface.co/")
            .trim('/')
            .substringBefore("/tree/")
            .substringBefore("/blob/")
            .substringBefore("/resolve/")
        if (cleaned.isBlank()) return
        _repoQuery.value = cleaned

        viewModelScope.launch {
            if (offlineOnly.value) {
                prefsRepo.setOfflineOnly(false)
            }
            _isSearching.value = true
            _searchMessage.value = null
            _remoteFiles.value = emptyList()
            try {
                if (cleaned.contains('/')) {
                    val files = fetchRepoFiles(cleaned)
                    _remoteFiles.value = files
                    if (files.isEmpty()) {
                        _searchMessage.value = "Aucun fichier .bin / .gguf trouvé dans $cleaned"
                    }
                } else {
                    val topRepos = searchRepos(cleaned)
                    if (topRepos.isEmpty()) {
                        _searchMessage.value = "Aucun dépôt trouvé pour « $cleaned »"
                    } else {
                        val collected = mutableListOf<RemoteRepoFile>()
                        for (repo in topRepos.take(4)) {
                            collected += fetchRepoFiles(repo).take(3)
                        }
                        _remoteFiles.value = collected
                        if (collected.isEmpty()) {
                            _searchMessage.value = "Dépôts trouvés : ${topRepos.take(3).joinToString(", ")} (aucun .bin/.gguf)"
                        }
                    }
                }
            } catch (t: Throwable) {
                _searchMessage.value = "Erreur Hugging Face : ${t.message ?: "réseau indisponible"}"
            } finally {
                _isSearching.value = false
            }
        }
    }

    private suspend fun searchRepos(query: String): List<String> = withContext(Dispatchers.IO) {
        val enc = URLEncoder.encode(query, "UTF-8")
        val req = Request.Builder()
            .url("https://huggingface.co/api/models?search=$enc&limit=6&sort=downloads&direction=-1")
            .header("User-Agent", "mali-llm-android/1.0")
            .build()
        httpClient.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) throw IllegalStateException("HTTP ${resp.code}")
            val body = resp.body?.string() ?: return@withContext emptyList()
            val arr = JSONArray(body)
            buildList {
                for (i in 0 until arr.length()) {
                    val id = arr.optJSONObject(i)?.optString("id").orEmpty()
                    if (id.isNotBlank()) add(id)
                }
            }
        }
    }

    private suspend fun fetchRepoFiles(repoId: String): List<RemoteRepoFile> = withContext(Dispatchers.IO) {
        val req = Request.Builder()
            .url("https://huggingface.co/api/models/$repoId/tree/main")
            .header("User-Agent", "mali-llm-android/1.0")
            .build()
        httpClient.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) throw IllegalStateException("HTTP ${resp.code} sur $repoId")
            val body = resp.body?.string() ?: return@withContext emptyList()
            val arr = JSONArray(body)
            buildList {
                for (i in 0 until arr.length()) {
                    val obj = arr.optJSONObject(i) ?: continue
                    if (obj.optString("type") != "file") continue
                    val path = obj.optString("path")
                    if (path.isBlank()) continue
                    val lower = path.lowercase()
                    if (!lower.endsWith(".bin") && !lower.endsWith(".gguf")) continue
                    val size = obj.optLong("size", -1L)
                    val fileName = path.substringAfterLast('/')
                    add(
                        RemoteRepoFile(
                            repoId = repoId,
                            path = path,
                            fileName = fileName,
                            sizeBytes = size,
                            downloadUrl = "https://huggingface.co/$repoId/resolve/main/$path"
                        )
                    )
                }
            }
        }
    }

    fun resumeTask(task: DownloadTaskState) {
        downloader.startOrResume(
            id = task.id,
            title = task.title,
            url = normalizeDownloadUrl(task.url),
            fileName = task.fileName,
            expectedSha256 = task.expectedSha256
        )
    }

    fun pauseTask(id: String) = downloader.pause(id)
    fun cancelTask(id: String) = downloader.cancel(id)
}
