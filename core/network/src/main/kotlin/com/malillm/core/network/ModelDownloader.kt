package com.malillm.core.network

import com.malillm.core.model.MaliHeaderParser
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit

enum class DownloadStatus(val label: String) {
    QUEUED("En attente"),
    DOWNLOADING("Téléchargement"),
    PAUSED("En pause"),
    VERIFYING("Vérification SHA-256"),
    COMPLETED("Terminé"),
    FAILED("Erreur"),
    CANCELLED("Annulé")
}

data class DownloadTaskState(
    val id: String,
    val title: String,
    val url: String,
    val fileName: String,
    val destinationPath: String,
    val expectedSha256: String? = null,
    val bytesDownloaded: Long = 0L,
    val totalBytes: Long = -1L,
    val bytesPerSec: Long = 0L,
    val etaSeconds: Long = -1L,
    val status: DownloadStatus = DownloadStatus.QUEUED,
    val computedSha256: String? = null,
    val error: String? = null
) {
    val progress: Float
        get() = if (totalBytes > 0L) (bytesDownloaded.toDouble() / totalBytes).toFloat().coerceIn(0f, 1f) else 0f
}

object DownloadMetrics {
    fun computeEtaSeconds(downloaded: Long, total: Long, bytesPerSec: Long): Long {
        if (total <= 0L || bytesPerSec <= 0L || downloaded >= total) return -1L
        return (total - downloaded) / bytesPerSec
    }

    fun formatSpeed(bytesPerSec: Long): String {
        if (bytesPerSec <= 0L) return "0 Ko/s"
        val mb = bytesPerSec / (1024.0 * 1024.0)
        return if (mb >= 1.0) String.format("%.1f Mo/s", mb)
        else String.format("%.0f Ko/s", bytesPerSec / 1024.0)
    }

    fun formatEta(etaSeconds: Long): String {
        if (etaSeconds < 0L) return "—"
        val h = etaSeconds / 3600
        val m = (etaSeconds % 3600) / 60
        val s = etaSeconds % 60
        return when {
            h > 0 -> "${h}h ${m}m"
            m > 0 -> "${m}m ${s}s"
            else -> "${s}s"
        }
    }
}

/**
 * Resumable HTTP Range downloader for user-initiated model downloads.
 *  - Never triggers automatically without an explicit user action.
 *  - Supports Pause / Resume via `Range: bytes=<offset>-` and `.part` files.
 *  - Verifies SHA-256 checksum & MALI/MTOK binary header before atomic rename.
 */
class ModelDownloader(
    private val modelsDir: File,
    private val isOfflineMode: () -> Boolean,
    private val onDownloadCompleted: (File) -> Unit = {}
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val client = OkHttpClient.Builder()
        .connectTimeout(20, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .followRedirects(true)
        .build()

    private val jobs = ConcurrentHashMap<String, Job>()
    private val _tasks = MutableStateFlow<Map<String, DownloadTaskState>>(emptyMap())
    val tasks: StateFlow<Map<String, DownloadTaskState>> = _tasks.asStateFlow()

    fun startOrResume(
        id: String,
        title: String,
        url: String,
        fileName: String,
        expectedSha256: String? = null
    ) {
        if (isOfflineMode()) {
            updateTask(
                DownloadTaskState(
                    id = id,
                    title = title,
                    url = url,
                    fileName = fileName,
                    destinationPath = File(modelsDir, fileName).absolutePath,
                    expectedSha256 = expectedSha256,
                    status = DownloadStatus.FAILED,
                    error = "Mode hors-ligne actif dans les paramètres"
                )
            )
            return
        }
        val cleanUrl = url.trim()
        if (!cleanUrl.startsWith("https://") && !cleanUrl.startsWith("http://")) {
            updateTask(
                DownloadTaskState(
                    id = id,
                    title = title,
                    url = cleanUrl,
                    fileName = fileName,
                    destinationPath = File(modelsDir, fileName).absolutePath,
                    status = DownloadStatus.FAILED,
                    error = "URL invalide (HTTP/HTTPS requis)"
                )
            )
            return
        }

        jobs[id]?.cancel()
        val safeName = fileName.replace(Regex("[^a-zA-Z0-9._-]"), "_").trimStart('.').ifBlank { "model.bin" }
        val dst = File(modelsDir, safeName)
        val part = File(modelsDir, "$safeName.part")
        if (!modelsDir.exists()) modelsDir.mkdirs()

        val existingBytes = if (part.exists()) part.length() else 0L
        updateTask(
            DownloadTaskState(
                id = id,
                title = title,
                url = cleanUrl,
                fileName = safeName,
                destinationPath = dst.absolutePath,
                expectedSha256 = expectedSha256?.trim()?.ifBlank { null },
                bytesDownloaded = existingBytes,
                status = DownloadStatus.DOWNLOADING
            )
        )

        jobs[id] = scope.launch {
            runDownloadLoop(id, title, cleanUrl, safeName, dst, part, expectedSha256?.trim()?.ifBlank { null })
        }
    }

    fun pause(id: String) {
        jobs.remove(id)?.cancel()
        _tasks.update { map ->
            val cur = map[id] ?: return@update map
            map + (id to cur.copy(status = DownloadStatus.PAUSED, bytesPerSec = 0L, etaSeconds = -1L))
        }
    }

    fun cancel(id: String) {
        jobs.remove(id)?.cancel()
        val cur = _tasks.value[id]
        if (cur != null) {
            File(modelsDir, "${cur.fileName}.part").delete()
            _tasks.update { it + (id to cur.copy(status = DownloadStatus.CANCELLED, bytesPerSec = 0L, etaSeconds = -1L)) }
        }
    }

    private suspend fun runDownloadLoop(
        id: String,
        title: String,
        url: String,
        fileName: String,
        dst: File,
        part: File,
        expectedSha256: String?
    ) {
        try {
            val resumeOffset = if (part.exists()) part.length() else 0L
            val reqBuilder = Request.Builder().url(url).header("User-Agent", "mali-llm-android/1.0")
            if (resumeOffset > 0L) {
                reqBuilder.header("Range", "bytes=$resumeOffset-")
            }

            client.newCall(reqBuilder.build()).execute().use { resp ->
                if (resp.code == 416) { part.delete(); throw IllegalStateException("Reprise impossible, relancez le téléchargement") }
                if (!resp.isSuccessful && resp.code != 206) {
                    throw IllegalStateException("HTTP ${resp.code} ${resp.message}")
                }
                val isPartial = resp.code == 206
                val startOffset = if (isPartial) resumeOffset else 0L
                val body = resp.body ?: throw IllegalStateException("Réponse vide")
                val contentLen = body.contentLength()
                val totalBytes = if (contentLen > 0L) startOffset + contentLen else -1L

                var downloaded = startOffset
                var windowStartMs = System.currentTimeMillis()
                var windowBytes = 0L
                var speed = 0L

                FileOutputStream(part, isPartial).use { out ->
                    body.byteStream().use { ins ->
                        val buf = ByteArray(256 * 1024)
                        while (true) {
                            if (!currentCoroutineContext().isActive) throw CancellationException()
                            val n = ins.read(buf)
                            if (n <= 0) break
                            out.write(buf, 0, n)
                            downloaded += n
                            windowBytes += n
                            val now = System.currentTimeMillis()
                            val elapsed = now - windowStartMs
                            if (elapsed >= 350L) {
                                speed = (windowBytes * 1000L) / maxOf(1L, elapsed)
                                val eta = DownloadMetrics.computeEtaSeconds(downloaded, totalBytes, speed)
                                updateTask(
                                    DownloadTaskState(
                                        id = id,
                                        title = title,
                                        url = url,
                                        fileName = fileName,
                                        destinationPath = dst.absolutePath,
                                        expectedSha256 = expectedSha256,
                                        bytesDownloaded = downloaded,
                                        totalBytes = totalBytes,
                                        bytesPerSec = speed,
                                        etaSeconds = eta,
                                        status = DownloadStatus.DOWNLOADING
                                    )
                                )
                                windowStartMs = now
                                windowBytes = 0L
                            }
                        }
                    }
                }

                // Verify SHA-256 and binary header
                updateTask(
                    DownloadTaskState(
                        id = id,
                        title = title,
                        url = url,
                        fileName = fileName,
                        destinationPath = dst.absolutePath,
                        expectedSha256 = expectedSha256,
                        bytesDownloaded = downloaded,
                        totalBytes = maxOf(totalBytes, downloaded),
                        status = DownloadStatus.VERIFYING
                    )
                )

                val sha = computeFileSha256(part)
                if (!expectedSha256.isNullOrBlank() && !sha.equals(expectedSha256, ignoreCase = true)) {
                    part.delete()
                    throw IllegalStateException("Échec SHA-256 : obtenu ${sha.take(12)}…")
                }

                val meta = MaliHeaderParser.inspectFile(part)
                if (meta != null && !meta.isIntact) {
                    throw IllegalStateException(
                        "Fichier incomplet (${part.length()} / ${meta.expectedFileSizeBytes} o)"
                    )
                }

                if (dst.exists()) dst.delete()
                if (!part.renameTo(dst)) {
                    part.copyTo(dst, overwrite = true)
                    part.delete()
                }

                updateTask(
                    DownloadTaskState(
                        id = id,
                        title = title,
                        url = url,
                        fileName = fileName,
                        destinationPath = dst.absolutePath,
                        expectedSha256 = expectedSha256,
                        bytesDownloaded = dst.length(),
                        totalBytes = dst.length(),
                        status = DownloadStatus.COMPLETED,
                        computedSha256 = sha
                    )
                )
                onDownloadCompleted(dst)
            }
        } catch (_: CancellationException) {
            // Handled cleanly by pause() / cancel()
        } catch (t: Throwable) {
            val cur = _tasks.value[id]
            updateTask(
                (cur ?: DownloadTaskState(id, title, url, fileName, dst.absolutePath)).copy(
                    status = DownloadStatus.FAILED,
                    bytesPerSec = 0L,
                    etaSeconds = -1L,
                    error = t.message ?: "Erreur réseau"
                )
            )
        } finally {
            if (jobs[id] === currentCoroutineContext()[Job]) jobs.remove(id)
        }
    }

    private fun computeFileSha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(1024 * 1024)
        file.inputStream().use { ins ->
            while (true) {
                val n = ins.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    private fun updateTask(state: DownloadTaskState) {
        _tasks.update { it + (state.id to state) }
    }
}
