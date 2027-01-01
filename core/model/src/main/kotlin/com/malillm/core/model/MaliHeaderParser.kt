package com.malillm.core.model

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Binary header inspector for native mali-llm formats:
 *  - MALI v1 (Qwen3 dense)
 *  - MALI v2 (Qwen4 MoE + DeltaNet + QSA)
 *  - MALI v3 (MiniCPM5-2B with exact byte-size integrity field)
 *  - MTOK v1 / v2 (BPE tokenizer binary)
 */
object MaliHeaderParser {
    private const val HEADER_READ_BYTES = 256
    private const val MALI_QUANT_Q4_0 = 0
    private const val MALI_QUANT_Q8_0 = 1

    fun inspectFile(file: File): ModelMetadata? {
        if (!file.exists() || !file.isFile || file.length() < 32L) return null
        val buf = ByteArray(minOf(HEADER_READ_BYTES.toLong(), file.length()).toInt())
        RandomAccessFile(file, "r").use { raf ->
            raf.readFully(buf)
        }
        return parseHeader(buf, file.length())
    }

    fun parseHeader(bytes: ByteArray, actualFileSize: Long): ModelMetadata? {
        if (bytes.size < 20) return null
        val magic = String(bytes, 0, 4, Charsets.US_ASCII)
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

        return when (magic) {
            "MTOK" -> parseTokenizerHeader(bb, actualFileSize)
            "MALI" -> {
                val version = bb.getInt(4)
                when (version) {
                    1 -> parseMaliV1(bb, actualFileSize)
                    2 -> parseMaliV2(bb, actualFileSize)
                    3 -> parseMaliV3(bb, actualFileSize)
                    else -> null
                }
            }
            else -> null
        }
    }

    private fun parseTokenizerHeader(bb: ByteBuffer, actualSize: Long): ModelMetadata {
        val version = bb.getInt(4)
        val vocabSize = bb.getInt(8)
        val format = if (version >= 2) ModelFormat.MTOK_V2 else ModelFormat.MTOK_V1
        val arch = if (version >= 2) "Tokenizer BPE v2" else "Tokenizer BPE v1"
        return ModelMetadata(
            format = format,
            version = version,
            arch = arch,
            quant = "BPE",
            vocabSize = vocabSize,
            fileSizeBytes = actualSize,
            expectedFileSizeBytes = actualSize,
            isIntact = vocabSize in 1024..512_000 && actualSize > 1024L
        )
    }

    private fun parseMaliV1(bb: ByteBuffer, actualSize: Long): ModelMetadata? {
        if (bb.capacity() < 44) return null
        val nLayers = bb.getInt(8)
        val dim = bb.getInt(12)
        val ffnDim = bb.getInt(16)
        val nHeads = bb.getInt(20)
        val nKvHeads = bb.getInt(24)
        val headDim = bb.getInt(28)
        val vocabSize = bb.getInt(32)
        if (nLayers <= 0 || dim <= 0 || vocabSize <= 0) return null

        val kv4k = estimateFp16KvBytes(nLayers, 4096, nKvHeads, headDim)
        val estGpu = (actualSize * 0.90).toLong()
        return ModelMetadata(
            format = ModelFormat.MALI_V1,
            version = 1,
            arch = "Qwen3-Dense",
            quant = "Q4_0",
            layers = nLayers,
            dim = dim,
            ffnDim = ffnDim,
            heads = nHeads,
            kvHeads = nKvHeads,
            headDim = headDim,
            vocabSize = vocabSize,
            maxPosEmbed = 32768,
            fileSizeBytes = actualSize,
            expectedFileSizeBytes = actualSize,
            isIntact = actualSize > 16L * 1024L * 1024L,
            estimatedGpuBytes = estGpu,
            estimatedKv4kBytes = kv4k
        )
    }

    private fun parseMaliV2(bb: ByteBuffer, actualSize: Long): ModelMetadata? {
        if (bb.capacity() < 76) return null
        val nLayers = bb.getInt(8)
        val dim = bb.getInt(12)
        val vocabSize = bb.getInt(16)
        val qsaHeads = bb.getInt(44)
        val qsaKvHeads = bb.getInt(48)
        val qsaHeadDim = bb.getInt(52)
        val moeInterDim = bb.getInt(64)
        if (nLayers <= 0 || dim <= 0 || vocabSize <= 0) return null

        val qsaLayers = maxOf(1, nLayers / 4)
        val kv4k = estimateFp16KvBytes(qsaLayers, 4096, qsaKvHeads, qsaHeadDim)
        return ModelMetadata(
            format = ModelFormat.MALI_V2,
            version = 2,
            arch = "Qwen4-MoE",
            quant = "Q4_0 MoE",
            layers = nLayers,
            dim = dim,
            ffnDim = moeInterDim,
            heads = qsaHeads,
            kvHeads = qsaKvHeads,
            headDim = qsaHeadDim,
            vocabSize = vocabSize,
            maxPosEmbed = 131072,
            fileSizeBytes = actualSize,
            expectedFileSizeBytes = actualSize,
            isIntact = actualSize > 16L * 1024L * 1024L,
            estimatedGpuBytes = minOf(actualSize, 3_600_000_000L),
            estimatedKv4kBytes = kv4k
        )
    }

    private fun parseMaliV3(bb: ByteBuffer, actualSize: Long): ModelMetadata? {
        // Exact layout matching MaliV3Header in src/model_minicpm5.h (256 bytes packed)
        if (bb.capacity() < 160) return null
        val nLayers = bb.getInt(8)
        val dim = bb.getInt(12)
        val ffnDim = bb.getInt(16)
        val nHeads = bb.getInt(20)
        val nKvHeads = bb.getInt(24)
        val headDim = bb.getInt(28)
        val vocabSize = bb.getInt(32)
        val maxPosEmbed = bb.getInt(36)
        val quantType = bb.getInt(56)
        val lmHeadQuant = bb.getInt(60)
        val totalFileBytes = bb.getLong(80)

        if (nLayers <= 0 || dim <= 0 || vocabSize <= 0) return null

        val nameBytes = ByteArray(64)
        bb.position(88)
        bb.get(nameBytes)
        val zeroIdx = nameBytes.indexOf(0.toByte()).let { if (it < 0) nameBytes.size else it }
        val headerName = String(nameBytes, 0, zeroIdx, Charsets.UTF_8).trim()

        val quantLabel = when {
            quantType == MALI_QUANT_Q8_0 -> "Q8_0"
            lmHeadQuant == MALI_QUANT_Q8_0 -> "Q4_0+Q8_head"
            quantType == MALI_QUANT_Q4_0 -> "Q4_0"
            else -> "Q$quantType"
        }

        val kv4k = estimateFp16KvBytes(nLayers, 4096, nKvHeads, headDim)
        // Embedding table stays FP16 on CPU (~535 MB for 130560*2048*2), rest resides on Vulkan GPU
        val embBytes = vocabSize.toLong() * dim.toLong() * 2L
        val estGpu = maxOf(0L, actualSize - embBytes)
        val intact = totalFileBytes > 0L && totalFileBytes == actualSize

        return ModelMetadata(
            format = ModelFormat.MALI_V3,
            version = 3,
            arch = "MiniCPM5-2B",
            quant = quantLabel,
            layers = nLayers,
            dim = dim,
            ffnDim = ffnDim,
            heads = nHeads,
            kvHeads = nKvHeads,
            headDim = headDim,
            vocabSize = vocabSize,
            maxPosEmbed = if (maxPosEmbed > 0) maxPosEmbed else 131072,
            fileSizeBytes = actualSize,
            expectedFileSizeBytes = totalFileBytes,
            isIntact = intact,
            estimatedGpuBytes = estGpu,
            estimatedKv4kBytes = kv4k,
            modelNameInHeader = headerName
        )
    }

    fun estimateFp16KvBytes(layers: Int, ctxLen: Int, kvHeads: Int, headDim: Int): Long {
        if (layers <= 0 || ctxLen <= 0 || kvHeads <= 0 || headDim <= 0) return 0L
        return 2L * layers.toLong() * ctxLen.toLong() * kvHeads.toLong() * headDim.toLong() * 2L
    }
}
