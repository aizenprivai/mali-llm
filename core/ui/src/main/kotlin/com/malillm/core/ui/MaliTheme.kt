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
 * Semantic design tokens faithfully reproducing Claude Mobile's OLED dark & warm light palettes.
 */
@Immutable
data class MaliPalette(
    val isDark: Boolean,
    val background: Color,       // OLED black outer frame
    val chatSurface: Color,      // Warm anthracite conversation sheet
    val elevated: Color,         // Cards, composer, circular top buttons
    val elevatedHover: Color,
    val border: Color,
    val userBubble: Color,       // Signature deep blue user message pill
    val userBubbleText: Color,
    val textPrimary: Color,
    val textSecondary: Color,
    val textMuted: Color,
    val accent: Color,           // Warm terracotta accent
    val codeBackground: Color,
    val codeHeader: Color,
    val success: Color,
    val warning: Color,
    val danger: Color
)

val DarkMaliPalette = MaliPalette(
    isDark = true,
    background = Color(0xFF000000),
    chatSurface = Color(0xFF1C1C1B),
    elevated = Color(0xFF262624),
    elevatedHover = Color(0xFF30302D),
    border = Color(0xFF2E2E2B),
    userBubble = Color(0xFF1C3454),
    userBubbleText = Color(0xFFF1F4F8),
    textPrimary = Color(0xFFECECE9),
    textSecondary = Color(0xFF9E9D98),
    textMuted = Color(0xFF6E6D68),
    accent = Color(0xFFD97757),
    codeBackground = Color(0xFF141413),
    codeHeader = Color(0xFF222220),
    success = Color(0xFF4ADE80),
    warning = Color(0xFFFBBF24),
    danger = Color(0xFFF87171)
)

val LightMaliPalette = MaliPalette(
    isDark = false,
    background = Color(0xFFF4F2EC),
    chatSurface = Color(0xFFFAF9F5),
    elevated = Color(0xFFFFFFFF),
    elevatedHover = Color(0xFFEEECE5),
    border = Color(0xFFE3E0D6),
    userBubble = Color(0xFFDCE8F7),
    userBubbleText = Color(0xFF14263E),
    textPrimary = Color(0xFF1C1B19),
    textSecondary = Color(0xFF62605A),
    textMuted = Color(0xFF8C8982),
    accent = Color(0xFFC76444),
    codeBackground = Color(0xFFF0EFEA),
    codeHeader = Color(0xFFE6E4DD),
    success = Color(0xFF16A34A),
    warning = Color(0xFFD97706),
    danger = Color(0xFFDC2626)
)

val LocalMaliPalette = staticCompositionLocalOf { DarkMaliPalette }

private val MaliTypography = Typography(
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 20.sp,
        lineHeight = 26.sp
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 16.sp,
        lineHeight = 22.sp
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 15.5.sp,
        lineHeight = 24.sp
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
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
    val scheme = if (dark) {
        darkColorScheme(
            primary = palette.accent,
            onPrimary = Color.White,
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
            onPrimary = Color.White,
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
