package com.malillm.core.storage

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Extracts bundled Vulkan 1.3 SPIR-V compute shaders from APK `assets/shaders/`
 * into `filesDir/shaders/` so the native C11 Vulkan engine can load them by path.
 */
class ShaderAssetExtractor(private val context: Context) {
    val shaderDir: File = File(context.filesDir, "shaders")

    suspend fun ensureExtracted(): File = withContext(Dispatchers.IO) {
        if (!shaderDir.exists()) shaderDir.mkdirs()
        val assets = context.assets.list("shaders").orEmpty().filter { it.endsWith(".spv") }
        for (name in assets) {
            val dst = File(shaderDir, name)
            val tmp = File(shaderDir, "$name.tmp")
            val assetLen = context.assets.openFd("shaders/$name").use { it.length }
            if (!dst.exists() || dst.length() != assetLen) {
                context.assets.open("shaders/$name").use { input ->
                    tmp.outputStream().use { out -> input.copyTo(out) }
                }
                if (dst.exists()) dst.delete()
                tmp.renameTo(dst)
            }
        }
        shaderDir
    }
}
