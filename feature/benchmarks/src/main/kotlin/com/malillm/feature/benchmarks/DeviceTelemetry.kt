package com.malillm.feature.benchmarks

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager

data class DeviceTelemetrySnapshot(
    val totalRamBytes: Long,
    val availableRamBytes: Long,
    val usedRamBytes: Long,
    val thermalStatusLabel: String,
    val thermalHeadroomWarning: Boolean,
    val batteryTempCelsius: Float?
)

object DeviceTelemetryReader {
    fun read(context: Context): DeviceTelemetrySnapshot {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(mi)
        val total = mi.totalMem
        val avail = mi.availMem
        val used = maxOf(0L, total - avail)

        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val thermalCode = runCatching { pm?.currentThermalStatus ?: -1 }.getOrDefault(-1)
        val (thermalLabel, warn) = when (thermalCode) {
            PowerManager.THERMAL_STATUS_NONE -> "Nominal" to false
            PowerManager.THERMAL_STATUS_LIGHT -> "Léger" to false
            PowerManager.THERMAL_STATUS_MODERATE -> "Modéré" to true
            PowerManager.THERMAL_STATUS_SEVERE -> "Élevé (throttling)" to true
            PowerManager.THERMAL_STATUS_CRITICAL -> "Critique" to true
            PowerManager.THERMAL_STATUS_EMERGENCY -> "Urgence thermique" to true
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "Arrêt imminent" to true
            else -> "Non exposé" to false
        }

        val batteryIntent = runCatching {
            context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }.getOrNull()
        val rawTemp = batteryIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            ?: Int.MIN_VALUE
        val tempC = if (rawTemp != Int.MIN_VALUE && rawTemp > 0) rawTemp / 10f else null

        return DeviceTelemetrySnapshot(
            totalRamBytes = total,
            availableRamBytes = avail,
            usedRamBytes = used,
            thermalStatusLabel = thermalLabel,
            thermalHeadroomWarning = warn,
            batteryTempCelsius = tempC
        )
    }
}
