package com.malillm.core.storage

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import com.malillm.core.model.MaliHeaderParser
import com.malillm.core.model.ModelMetadata
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import java.io.File
import java.security.MessageDigest

sealed interface ImportProgress {
    data class Copying(
        val fileName: String,
        val fileIndex: Int,
        val totalFiles: Int,
        val bytesCopied: Long,
        val totalBytes: Long
    ) : ImportProgress {
        val fraction: Float
            get() = if (totalBytes > 0L) (bytesCopied.toDouble() / totalBytes).toFloat().coerceIn(0f, 1f) else 0f
    }

    data class ImportedFile(
        val fileName: String,
        val destination: File,
        val metadata: ModelMetadata?,
        val sha256: String,
        val warning: String? = null
    ) : ImportProgress

    data class Completed(val imported: List<ImportedFile>, val skippedDuplicates: List<String>) : ImportProgress
    data class Failed(val message: String) : ImportProgress
}

/**
 * Android Storage Access Framework (SAF) multi-file importer for `.bin` checkpoints and tokenizers.
 * Streams through SHA-256, validates MALI/MTOK binary headers, prevents duplicates, and cleans up
 * temporary `.part` files on cancellation or I/O error.
 */
class SafModelImporter(
    private val context: Context,
    private val storageManager: ModelStorageManager
) {
    fun importUris(uris: List<Uri>): Flow<ImportProgress> = flow {
        if (uris.isEmpty()) {
            emit(ImportProgress.Failed("Aucun fichier sélectionné"))
            return@flow
        }
        val imported = mutableListOf<ImportProgress.ImportedFile>()
        val skipped = mutableListOf<String>()
        val modelsDir = storageManager.modelsDir
        if (!modelsDir.exists()) modelsDir.mkdirs()

        uris.forEachIndexed { idx, uri ->
            val (name, size) = queryDisplayNameAndSize(uri)
            val safeName = name.replace(Regex("[^a-zA-Z0-9._-]"), "_").trimStart('.').ifBlank { "model.bin" }
            if (size > 0L && storageManager.isDuplicate(safeName, size)) {
                skipped += safeName
                return@forEachIndexed
            }

            val dst = File(modelsDir, safeName)
            val part = File(modelsDir, "$safeName.part")
            val digest = MessageDigest.getInstance("SHA-256")
            var copied = 0L

            try {
                val input = context.contentResolver.openInputStream(uri)
                    ?: throw IllegalStateException("Impossible d'ouvrir $safeName")
                input.use { ins ->
                    part.outputStream().use { out ->
                        val buf = ByteArray(512 * 1024)
                        var lastEmit = 0L
                        while (true) {
                            val n = ins.read(buf)
                            if (n <= 0) break
                            out.write(buf, 0, n)
                            digest.update(buf, 0, n)
                            copied += n
                            val now = System.currentTimeMillis()
                            if (now - lastEmit >= 120L || copied == size) {
                                emit(ImportProgress.Copying(safeName, idx + 1, uris.size, copied, size))
                                lastEmit = now
                            }
                        }
                    }
                }
                if (dst.exists()) dst.delete()
                if (!part.renameTo(dst)) {
                    part.copyTo(dst, overwrite = true)
                    part.delete()
                }

                val meta = MaliHeaderParser.inspectFile(dst)
                val sha = digest.digest().joinToString("") { "%02x".format(it) }
                val warning = when {
                    meta == null -> "Format non reconnu (attendu : MALI v1/v2/v3 ou MTOK v1/v2)"
                    !meta.isIntact -> "Attention : fichier potentiellement incomplet (${dst.length()} / ${meta.expectedFileSizeBytes} o)"
                    else -> null
                }
                val item = ImportProgress.ImportedFile(safeName, dst, meta, sha, warning)
                imported += item
                emit(item)
            } catch (t: Throwable) {
                part.delete()
                emit(ImportProgress.Failed("Erreur sur $safeName : ${t.message ?: "I/O"}"))
                return@flow
            }
        }
        emit(ImportProgress.Completed(imported, skipped))
    }.flowOn(Dispatchers.IO)

    fun readTextAttachment(uri: Uri, maxBytes: Int = 128 * 1024): Pair<String, String>? {
        val (name, _) = queryDisplayNameAndSize(uri)
        return runCatching {
            val bytes = context.contentResolver.openInputStream(uri)?.use { ins ->
                val out = ByteArray(maxBytes)
                var total = 0
                while (total < maxBytes) {
                    val n = ins.read(out, total, maxBytes - total)
                    if (n <= 0) break
                    total += n
                }
                out.copyOf(total)
            } ?: return null
            name to String(bytes, Charsets.UTF_8)
        }.getOrNull()
    }

    private fun queryDisplayNameAndSize(uri: Uri): Pair<String, Long> {
        var name = "model_${System.currentTimeMillis()}.bin"
        var size = -1L
        context.contentResolver.query(uri, null, null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                val nIdx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                val sIdx = c.getColumnIndex(OpenableColumns.SIZE)
                if (nIdx >= 0) c.getString(nIdx)?.let { if (it.isNotBlank()) name = it }
                if (sIdx >= 0) size = c.getLong(sIdx)
            }
        }
        return name to size
    }
}
