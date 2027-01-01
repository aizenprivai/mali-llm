package com.malillm.core.network

import org.junit.Assert.assertEquals
import org.junit.Test

class DownloadMetricsTest {
    @Test
    fun computesEtaAndFormatting() {
        assertEquals(100L, DownloadMetrics.computeEtaSeconds(500L, 1500L, 10L))
        assertEquals(-1L, DownloadMetrics.computeEtaSeconds(1500L, 1500L, 10L))
        assertEquals("2.0 Mo/s", DownloadMetrics.formatSpeed(2L * 1024L * 1024L))
        assertEquals("1m 30s", DownloadMetrics.formatEta(90L))
        assertEquals("1h 1m", DownloadMetrics.formatEta(3665L))
    }
}
