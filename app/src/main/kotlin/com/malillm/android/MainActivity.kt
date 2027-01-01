package com.malillm.android

import android.content.Intent
import android.os.Bundle
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

class MainActivity : ComponentActivity(), TextToSpeech.OnInitListener {

    private lateinit var container: AppContainer
    private var dictationText by mutableStateOf<String?>(null)
    private var tts: TextToSpeech? = null
    private var ttsReady = false

    private val chatAttachmentLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri == null) return@registerForActivityResult
            lifecycleScope.launch {
                val attachment = withContext(Dispatchers.IO) {
                    container.safImporter.readTextAttachment(uri)
                }
                if (attachment != null) {
                    container.chatViewModel.addAttachment(attachment.first, attachment.second)
                } else {
                    Toast.makeText(
                        this@MainActivity,
                        "Impossible de lire la pièce jointe",
                        Toast.LENGTH_SHORT
                    ).show()
                }
            }
        }

    private val importModelsLauncher =
        registerForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
            if (uris.isNotEmpty()) {
                container.modelsViewModel.importFromUris(uris)
            }
        }

    private val importBackupLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri == null) return@registerForActivityResult
            lifecycleScope.launch {
                val content = withContext(Dispatchers.IO) {
                    container.safImporter.readTextAttachment(uri, maxBytes = 8 * 1024 * 1024)?.second
                }
                if (content != null) {
                    container.settingsViewModel.restoreFromBackupJson(content)
                } else {
                    Toast.makeText(
                        this@MainActivity,
                        "Impossible de lire la sauvegarde JSON",
                        Toast.LENGTH_SHORT
                    ).show()
                }
            }
        }

    private val voiceDictationLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            if (result.resultCode == RESULT_OK) {
                val matches = result.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)
                val spoken = matches?.firstOrNull()?.trim()
                if (!spoken.isNullOrEmpty()) {
                    dictationText = spoken
                }
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        container = (application as MaliApplication).container
        tts = TextToSpeech(this, this)

        setContent {
            MaliAppShell(
                container = container,
                dictationText = dictationText,
                onConsumeDictation = { dictationText = null },
                onRequestChatAttachment = {
                    chatAttachmentLauncher.launch(
                        arrayOf("text/*", "application/json", "application/xml", "*/*")
                    )
                },
                onRequestImportModels = {
                    importModelsLauncher.launch(arrayOf("*/*"))
                },
                onRequestImportBackup = {
                    importBackupLauncher.launch(arrayOf("application/json", "text/*", "*/*"))
                },
                onRequestMic = { launchVoiceDictation() },
                onShareText = { text -> sharePlainText(text) },
                onSpeakText = { text -> speakText(text) }
            )
        }
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val langResult = tts?.setLanguage(Locale.getDefault())
            ttsReady = langResult != TextToSpeech.LANG_MISSING_DATA &&
                langResult != TextToSpeech.LANG_NOT_SUPPORTED
        }
    }

    private fun launchVoiceDictation() {
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(
                RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                RecognizerIntent.LANGUAGE_MODEL_FREE_FORM
            )
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault())
            putExtra(RecognizerIntent.EXTRA_PROMPT, "Dicter votre message…")
        }
        runCatching {
            voiceDictationLauncher.launch(intent)
        }.onFailure {
            Toast.makeText(
                this,
                "Reconnaissance vocale indisponible sur cet appareil",
                Toast.LENGTH_SHORT
            ).show()
        }
    }

    private fun sharePlainText(text: String) {
        val sendIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, text)
        }
        startActivity(Intent.createChooser(sendIntent, "Partager"))
    }

    private fun speakText(text: String) {
        val engine = tts
        if (engine == null || !ttsReady) {
            Toast.makeText(this, "Synthèse vocale indisponible", Toast.LENGTH_SHORT).show()
            return
        }
        if (engine.isSpeaking) {
            engine.stop()
        } else {
            engine.speak(text.take(3900), TextToSpeech.QUEUE_FLUSH, null, "mali-llm-tts")
        }
    }

    override fun onDestroy() {
        tts?.stop()
        tts?.shutdown()
        tts = null
        super.onDestroy()
    }
}
