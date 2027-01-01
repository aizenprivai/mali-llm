package com.malillm.core.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/**
 * Semantic design tokens for Mali-LLM's Silicon Obsidian Cybercore identity
 * (deep slate obsidian surfaces + restrained precision cyan signal accent).
 */
@Immutable
data class MaliPalette(
    val isDark: Boolean,
    val background: Color,       // Deep void obsidian chassis
    val chatSurface: Color,      // Slate silicon workspace
    val elevated: Color,         // Panels, composer, technical controls
    val elevatedHover: Color,
    val border: Color,           // Hairline steel border
    val userBubble: Color,       // Dark cyan-tinted prompt block
    val userBubbleText: Color,
    val textPrimary: Color,
    val textSecondary: Color,
    val textMuted: Color,
    val accent: Color,           // Precision cyan signal accent
    val codeBackground: Color,
    val codeHeader: Color,
    val success: Color,
    val warning: Color,
    val danger: Color
)

val DarkMaliPalette = MaliPalette(
    isDark = true,
    background = Color(0xFF07090D),
    chatSurface = Color(0xFF0B0F16),
    elevated = Color(0xFF111722),
    elevatedHover = Color(0xFF161F2E),
    border = Color(0xFF1E2A3B),
    userBubble = Color(0xFF101E2E),
    userBubbleText = Color(0xFFE8F3FA),
    textPrimary = Color(0xFFE6EDF5),
    textSecondary = Color(0xFF94A3B8),
    textMuted = Color(0xFF64748B),
    accent = Color(0xFF22D3EE),
    codeBackground = Color(0xFF06080C),
    codeHeader = Color(0xFF0D121B),
    success = Color(0xFF34D399),
    warning = Color(0xFFF59E0B),
    danger = Color(0xFFFB7185)
)

val LightMaliPalette = MaliPalette(
    isDark = false,
    background = Color(0xFFE8EDF2),
    chatSurface = Color(0xFFF4F7FA),
    elevated = Color(0xFFFFFFFF),
    elevatedHover = Color(0xFFE2E8F0),
    border = Color(0xFFCBD5E1),
    userBubble = Color(0xFFE0F2FE),
    userBubbleText = Color(0xFF0C4A6E),
    textPrimary = Color(0xFF0F172A),
    textSecondary = Color(0xFF475569),
    textMuted = Color(0xFF64748B),
    accent = Color(0xFF0284C7),
    codeBackground = Color(0xFFEEF2F6),
    codeHeader = Color(0xFFE2E8F0),
    success = Color(0xFF059669),
    warning = Color(0xFFD97706),
    danger = Color(0xFFE11D48)
)

val LocalMaliPalette = staticCompositionLocalOf { DarkMaliPalette }

private val MaliTypography = Typography(
    titleLarge = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.SemiBold,
        fontSize = 18.sp,
        lineHeight = 24.sp,
        letterSpacing = (-0.3).sp
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 15.5.sp,
        lineHeight = 22.sp
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 15.sp,
        lineHeight = 23.sp
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 13.5.sp,
        lineHeight = 20.sp
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 11.5.sp,
        lineHeight = 16.sp
    )
)

@Composable
fun MaliTheme(
    themeMode: AppThemeMode = AppThemeMode.DARK,
    content: @Composable () -> Unit
) {
    val dark = when (themeMode) {
        AppThemeMode.DARK -> true
        AppThemeMode.LIGHT -> false
        AppThemeMode.SYSTEM -> isSystemInDarkTheme()
    }
    val palette = if (dark) DarkMaliPalette else LightMaliPalette
    val onAccent = if (dark) Color(0xFF041016) else Color.White
    val scheme = if (dark) {
        darkColorScheme(
            primary = palette.accent,
            onPrimary = onAccent,
            background = palette.background,
            onBackground = palette.textPrimary,
            surface = palette.chatSurface,
            onSurface = palette.textPrimary,
            surfaceVariant = palette.elevated,
            onSurfaceVariant = palette.textSecondary,
            outline = palette.border,
            error = palette.danger
        )
    } else {
        lightColorScheme(
            primary = palette.accent,
            onPrimary = onAccent,
            background = palette.background,
            onBackground = palette.textPrimary,
            surface = palette.chatSurface,
            onSurface = palette.textPrimary,
            surfaceVariant = palette.elevated,
            onSurfaceVariant = palette.textSecondary,
            outline = palette.border,
            error = palette.danger
        )
    }

    CompositionLocalProvider(LocalMaliPalette provides palette) {
        MaterialTheme(
            colorScheme = scheme,
            typography = MaliTypography,
            content = content
        )
    }
}
