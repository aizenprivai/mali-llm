package com.malillm.core.storage

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Extracts bundled Vulkan 1.3 SPIR-V compute shaders from APK `assets/shaders/`
 * into `filesDir/shaders/` so the native C11 Vulkan engine can load them by path.
 *
 * Uses streaming `assets.open()` (never `openFd()`, which throws on DEFLATE-compressed
 * `.spv` assets) and tracks APK `lastUpdateTime` so app upgrades always refresh shaders.
 */
class ShaderAssetExtractor(private val context: Context) {
    val shaderDir: File = File(context.filesDir, "shaders")

    suspend fun ensureExtracted(): File = withContext(Dispatchers.IO) {
        if (!shaderDir.exists()) shaderDir.mkdirs()

        val stampFile = File(shaderDir, ".apk_stamp")
        val currentStamp = runCatching {
            val info = context.packageManager.getPackageInfo(context.packageName, 0)
            "${info.longVersionCode}:${info.lastUpdateTime}"
        }.getOrElse { "unknown" }
        val needsRefresh = !stampFile.exists() || runCatching { stampFile.readText().trim() != currentStamp }.getOrDefault(true)

        val assets = context.assets.list("shaders").orEmpty().filter { it.endsWith(".spv") }
        for (name in assets) {
            val dst = File(shaderDir, name)
            val tmp = File(shaderDir, "$name.tmp")
            if (needsRefresh || !dst.exists() || dst.length() == 0L) {
                context.assets.open("shaders/$name").use { input ->
                    tmp.outputStream().use { out -> input.copyTo(out) }
                }
                if (dst.exists()) dst.delete()
                if (!tmp.renameTo(dst)) {
                    tmp.copyTo(dst, overwrite = true)
                    tmp.delete()
                }
            }
        }
        runCatching { stampFile.writeText(currentStamp) }
        shaderDir
    }
}
