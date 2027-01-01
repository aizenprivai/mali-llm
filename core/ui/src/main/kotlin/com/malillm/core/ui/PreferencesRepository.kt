package com.malillm.core.ui

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.malillm.core.model.GenerationConfig
import com.malillm.core.model.InferenceProfile
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

private val Context.maliPrefsDataStore: DataStore<Preferences> by preferencesDataStore(name = "mali_llm_prefs")

enum class AppThemeMode(val label: String) {
    DARK("Sombre"),
    LIGHT("Clair"),
    SYSTEM("Système")
}

data class AppPreferences(
    val themeMode: AppThemeMode = AppThemeMode.DARK,
    val defaultModelId: String = "",
    val offlineOnly: Boolean = true,
    val generation: GenerationConfig = GenerationConfig()
)

class PreferencesRepository(private val context: Context) {
    private object Keys {
        val THEME = stringPreferencesKey("theme_mode")
        val DEFAULT_MODEL = stringPreferencesKey("default_model_id")
        val OFFLINE_ONLY = booleanPreferencesKey("offline_only")
        val PROFILE = stringPreferencesKey("profile")
        val TEMP = floatPreferencesKey("temperature")
        val TOP_P = floatPreferencesKey("top_p")
        val TOP_K = intPreferencesKey("top_k")
        val MIN_P = floatPreferencesKey("min_p")
        val PRESENCE = floatPreferencesKey("presence_penalty")
        val REPEAT = floatPreferencesKey("repeat_penalty")
        val MAX_TOKENS = intPreferencesKey("max_tokens")
        val CTX_LEN = intPreferencesKey("ctx_len")
        val SEED = longPreferencesKey("seed")
        val THINKING = booleanPreferencesKey("enable_thinking")
        val USE_CPU = booleanPreferencesKey("use_cpu")
        val SYS_PROMPT = stringPreferencesKey("system_prompt")
    }

    val preferences: Flow<AppPreferences> = context.maliPrefsDataStore.data.map { p ->
        val theme = runCatching {
            AppThemeMode.valueOf(p[Keys.THEME] ?: AppThemeMode.DARK.name)
        }.getOrDefault(AppThemeMode.DARK)
        val profile = runCatching {
            InferenceProfile.valueOf(p[Keys.PROFILE] ?: InferenceProfile.BALANCED.name)
        }.getOrDefault(InferenceProfile.BALANCED)
        AppPreferences(
            themeMode = theme,
            defaultModelId = p[Keys.DEFAULT_MODEL] ?: "",
            offlineOnly = p[Keys.OFFLINE_ONLY] ?: true,
            generation = GenerationConfig(
                profile = profile,
                temperature = p[Keys.TEMP] ?: 0.65f,
                topP = p[Keys.TOP_P] ?: 0.90f,
                topK = p[Keys.TOP_K] ?: 40,
                minP = p[Keys.MIN_P] ?: 0.03f,
                presencePenalty = p[Keys.PRESENCE] ?: 0.10f,
                repeatPenalty = p[Keys.REPEAT] ?: 1.08f,
                maxTokens = p[Keys.MAX_TOKENS] ?: 1024,
                contextLength = p[Keys.CTX_LEN] ?: 4096,
                seed = p[Keys.SEED] ?: 0L,
                enableThinking = p[Keys.THINKING] ?: false,
                useCpuBackend = p[Keys.USE_CPU] ?: false,
                systemPrompt = p[Keys.SYS_PROMPT] ?: ""
            )
        )
    }

    suspend fun current(): AppPreferences = preferences.first()

    suspend fun setTheme(mode: AppThemeMode) {
        context.maliPrefsDataStore.edit { it[Keys.THEME] = mode.name }
    }

    suspend fun setDefaultModel(modelId: String) {
        context.maliPrefsDataStore.edit { it[Keys.DEFAULT_MODEL] = modelId }
    }

    suspend fun setOfflineOnly(offline: Boolean) {
        context.maliPrefsDataStore.edit { it[Keys.OFFLINE_ONLY] = offline }
    }

    suspend fun updateGeneration(config: GenerationConfig) {
        context.maliPrefsDataStore.edit { p ->
            p[Keys.PROFILE] = config.profile.name
            p[Keys.TEMP] = config.temperature
            p[Keys.TOP_P] = config.topP
            p[Keys.TOP_K] = config.topK
            p[Keys.MIN_P] = config.minP
            p[Keys.PRESENCE] = config.presencePenalty
            p[Keys.REPEAT] = config.repeatPenalty
            p[Keys.MAX_TOKENS] = config.maxTokens
            p[Keys.CTX_LEN] = config.contextLength
            p[Keys.SEED] = config.seed
            p[Keys.THINKING] = config.enableThinking
            p[Keys.USE_CPU] = config.useCpuBackend
            p[Keys.SYS_PROMPT] = config.systemPrompt
        }
    }
}
