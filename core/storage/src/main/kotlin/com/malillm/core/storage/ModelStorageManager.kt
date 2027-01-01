package com.malillm.core.storage

import android.content.Context
import com.malillm.core.model.MaliHeaderParser
import com.malillm.core.model.ModelMetadata
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.security.MessageDigest

data class StorageSummary(
    val modelsDir: File,
    val totalModelBytes: Long,
    val freeSpaceBytes: Long,
    val unusedFiles: List<File>,
    val unusedBytes: Long
)

data class IntegrityReport(
    val file: File,
    val metadata: ModelMetadata?,
    val sha256: String,
    val isIntact: Boolean,
    val detail: String
)

/**
 * Manages the app-private `filesDir/models/` storage directory:
 *  - Space accounting & free UFS storage detection
 *  - Orphan / `.part` / unused file detection and cleanup
 *  - Duplicate prevention
 *  - SHA-256 & MALI header integrity verification
 */
class ModelStorageManager(private val context: Context) {
    val modelsDir: File = File(context.filesDir, "models").apply {
        if (!exists()) mkdirs()
    }

    suspend fun summarize(referencedPaths: Set<String>): StorageSummary = withContext(Dispatchers.IO) {
        if (!modelsDir.exists()) modelsDir.mkdirs()
        val files = modelsDir.listFiles()?.filter { it.isFile }.orEmpty()
        val total = files.sumOf { it.length() }
        val normalizedRefs = referencedPaths.mapNotNull { runCatching { File(it).canonicalPath }.getOrNull() }.toSet()

        val unused = files.filter { f ->
            val name = f.name
            val isPartOrTmp = name.endsWith(".part") || name.endsWith(".tmp")
            val isTokenizer = name.contains("_tok.bin")
            val canonical = runCatching { f.canonicalPath }.getOrElse { f.absolutePath }
            isPartOrTmp || (!isTokenizer && canonical !in normalizedRefs && MaliHeaderParser.inspectFile(f) == null)
        }
        StorageSummary(
            modelsDir = modelsDir,
            totalModelBytes = total,
            freeSpaceBytes = modelsDir.usableSpace,
            unusedFiles = unused,
            unusedBytes = unused.sumOf { it.length() }
        )
    }

    suspend fun deleteModelFile(path: String): Boolean = withContext(Dispatchers.IO) {
        val f = File(path)
        if (!f.exists()) return@withContext false
        val inAppDir = runCatching {
            f.canonicalPath.startsWith(modelsDir.canonicalPath + File.separator)
        }.getOrDefault(false)
        if (!inAppDir) return@withContext false
        f.delete()
    }

    suspend fun deleteUnusedFiles(files: List<File>): Int = withContext(Dispatchers.IO) {
        var deleted = 0
        for (f in files) {
            if (f.exists() && f.parentFile?.canonicalPath == modelsDir.canonicalPath && f.delete()) {
                deleted++
            }
        }
        deleted
    }

    suspend fun verifyIntegrity(file: File, expectedSha256: String? = null): IntegrityReport =
        withContext(Dispatchers.IO) {
            if (!file.exists()) {
                return@withContext IntegrityReport(file, null, "", false, "Fichier introuvable")
            }
            val meta = MaliHeaderParser.inspectFile(file)
            val digest = computeSha256(file)
            val shaMatch = expectedSha256.isNullOrBlank() || digest.equals(expectedSha256.trim(), ignoreCase = true)
            val headerOk = meta != null && meta.isIntact
            val ok = headerOk && shaMatch
            val detail = when {
                meta == null -> "En-tête MALI/MTOK non reconnu"
                !meta.isIntact -> "Fichier tronqué (${file.length()} o sur ${meta.expectedFileSizeBytes} o attendus)"
                !shaMatch -> "Somme SHA-256 différente de la valeur attendue"
                else -> "Intègre (${meta.format.label} · ${meta.arch} ${meta.quant})"
            }
            IntegrityReport(file, meta, digest, ok, detail)
        }

    fun isDuplicate(fileName: String, expectedSize: Long): Boolean {
        val candidate = File(modelsDir, fileName)
        return candidate.exists() && candidate.length() == expectedSize && expectedSize > 0L
    }

    fun computeSha256(file: File): String {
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
}
