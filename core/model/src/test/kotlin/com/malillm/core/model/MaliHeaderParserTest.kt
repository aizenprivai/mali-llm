package com.malillm.core.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MaliHeaderParserTest {

    private fun buildMaliV3Header(
        quantType: Int,
        lmHeadQuant: Int,
        totalBytes: Long,
        name: String
    ): ByteArray {
        val buf = ByteBuffer.allocate(256).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("MALI".toByteArray(Charsets.US_ASCII))
        buf.putInt(4, 3)         // version
        buf.putInt(8, 42)        // n_layers
        buf.putInt(12, 2048)     // dim
        buf.putInt(16, 6144)     // ffn_dim
        buf.putInt(20, 16)       // n_heads
        buf.putInt(24, 2)        // n_kv_heads
        buf.putInt(28, 128)      // head_dim
        buf.putInt(32, 130560)   // vocab_size
        buf.putInt(36, 131072)   // max_pos_embed
        buf.putInt(56, quantType)
        buf.putInt(60, lmHeadQuant)
        buf.putLong(80, totalBytes)
        val nameBytes = name.toByteArray(Charsets.UTF_8)
        buf.position(88)
        buf.put(nameBytes, 0, minOf(nameBytes.size, 63))
        return buf.array()
    }

    @Test
    fun parsesIntactMiniCpm5Q4Header() {
        val size = 1_800_646_656L
        val raw = buildMaliV3Header(0, 0, size, "MiniCPM5-2B-Q4_0")
        val meta = MaliHeaderParser.parseHeader(raw, size)
        assertNotNull(meta)
        assertEquals(ModelFormat.MALI_V3, meta!!.format)
        assertEquals("MiniCPM5-2B", meta.arch)
        assertEquals("Q4_0", meta.quant)
        assertEquals(42, meta.layers)
        assertEquals(2048, meta.dim)
        assertEquals(130560, meta.vocabSize)
        assertTrue(meta.isIntact)
        assertEquals("MiniCPM5-2B-Q4_0", meta.modelNameInHeader)
        // 42L * 4096 * 2 kv_heads * 128 head_dim * 2 (K+V) * 2 bytes (FP16) = 176,160,768 bytes (168 MB)
        assertEquals(176_160_768L, meta.estimatedKv4kBytes)
    }

    @Test
    fun detectsTruncatedMaliV3File() {
        val expected = 1_800_646_656L
        val raw = buildMaliV3Header(0, 1, expected, "MiniCPM5-2B-Q4_0-Q8H")
        val meta = MaliHeaderParser.parseHeader(raw, expected - 4096L)
        assertNotNull(meta)
        assertEquals("Q4_0+Q8_head", meta!!.quant)
        assertFalse(meta.isIntact)
    }

    @Test
    fun parsesMtokV2TokenizerHeader() {
        val buf = ByteBuffer.allocate(64).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("MTOK".toByteArray(Charsets.US_ASCII))
        buf.putInt(4, 2)
        buf.putInt(8, 130560)
        val meta = MaliHeaderParser.parseHeader(buf.array(), 5_200_000L)
        assertNotNull(meta)
        assertEquals(ModelFormat.MTOK_V2, meta!!.format)
        assertEquals(130560, meta.vocabSize)
        assertTrue(meta.isIntact)
    }

    @Test
    fun rejectsInvalidMagic() {
        val garbage = "GGUF\u0003\u0000\u0000\u00000123456789abcdef".toByteArray()
        assertNull(MaliHeaderParser.parseHeader(garbage, 4096L))
    }
}
