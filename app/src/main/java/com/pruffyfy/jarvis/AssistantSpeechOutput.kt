package com.pruffyfy.jarvis

import android.content.Context
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong

/**
 * Device-native text-to-speech. No microphone permission or remote speech API is required.
 *
 * The installed Android TTS engine supplies the actual voice and language data. Some engines
 * may download language data or use network services; offline availability depends on the
 * engine and installed voice pack.
 */
internal class AssistantSpeechOutput(
    context: Context,
    private val onReadyChanged: (Boolean) -> Unit,
    private val onSpeakingChanged: (Boolean) -> Unit,
    private val onError: (String) -> Unit
) {
    private var engine: TextToSpeech? = null
    @Volatile
    private var ready = false
    @Volatile
    private var finalUtteranceId: String? = null
    private val requestCounter = AtomicLong(0)

    val isReady: Boolean
        get() = ready

    val isSpeaking: Boolean
        get() = finalUtteranceId != null

    init {
        try {
            engine = TextToSpeech(context.applicationContext) { status ->
                val current = engine
                if (status != TextToSpeech.SUCCESS || current == null) {
                    ready = false
                    onReadyChanged(false)
                    return@TextToSpeech
                }

                current.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String?) = Unit

                    override fun onDone(utteranceId: String?) {
                        finishIfLastUtterance(utteranceId)
                    }

                    @Deprecated("Deprecated in Android API")
                    override fun onError(utteranceId: String?) {
                        failIfLastUtterance(utteranceId, "Android не смог озвучить ответ.")
                    }

                    override fun onError(utteranceId: String?, errorCode: Int) {
                        failIfLastUtterance(
                            utteranceId,
                            "Ошибка озвучивания Android TTS (код $errorCode)."
                        )
                    }

                    override fun onStop(utteranceId: String?, interrupted: Boolean) {
                        finishIfLastUtterance(utteranceId)
                    }
                })

                ready = true
                onReadyChanged(true)
            }
        } catch (error: Exception) {
            ready = false
            onReadyChanged(false)
            onError(
                error.message?.take(MAX_ERROR_CHARS)
                    ?: "Не удалось запустить системное озвучивание Android."
            )
        }
    }

    @Synchronized
    fun speak(text: String): Boolean {
        val current = engine
        if (!ready || current == null) {
            onError("Системный голос ещё не готов. Проверь установленный движок озвучивания Android.")
            return false
        }

        val chunks = SpeechText.splitForSpeech(text)
        if (chunks.isEmpty()) {
            onError("Нечего озвучивать: текст пустой.")
            return false
        }

        val requestedLocale = Locale.forLanguageTag(SpeechText.languageTagFor(text))
        val selectedLocale = chooseSupportedLocale(current, requestedLocale)
            ?: run {
                onError("На устройстве нет подходящего голосового пакета для этого языка.")
                return false
            }

        try {
            // Clear the previous request before stop() emits its completion callback.
            finalUtteranceId = null
            current.stop()
            onSpeakingChanged(false)
            current.language = selectedLocale
            current.setSpeechRate(DEFAULT_SPEECH_RATE)
            current.setPitch(DEFAULT_PITCH)

            val requestId = "jarvis-tts-${requestCounter.incrementAndGet()}"
            finalUtteranceId = "$requestId:${chunks.lastIndex}"
            onSpeakingChanged(true)

            chunks.forEachIndexed { index, chunk ->
                val mode = if (index == 0) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
                val result = current.speak(
                    chunk,
                    mode,
                    Bundle(),
                    "$requestId:$index"
                )
                if (result == TextToSpeech.ERROR) {
                    current.stop()
                    finalUtteranceId = null
                    onSpeakingChanged(false)
                    onError("Android TTS не смог поставить текст в очередь.")
                    return false
                }
            }
            return true
        } catch (error: Exception) {
            finalUtteranceId = null
            onSpeakingChanged(false)
            onError(
                error.message?.take(MAX_ERROR_CHARS)
                    ?: "Не удалось озвучить ответ."
            )
            return false
        }
    }

    @Synchronized
    fun stop() {
        finalUtteranceId = null
        try {
            engine?.stop()
        } catch (_: Exception) {
            // The TTS service may already have stopped the active utterance.
        }
        onSpeakingChanged(false)
    }

    @Synchronized
    fun shutdown() {
        finalUtteranceId = null
        ready = false
        try {
            engine?.stop()
            engine?.shutdown()
        } catch (_: Exception) {
            // Shutdown must remain safe during Activity destruction.
        }
        engine = null
    }

    private fun chooseSupportedLocale(
        current: TextToSpeech,
        requested: Locale
    ): Locale? {
        if (current.isLanguageAvailable(requested) >= TextToSpeech.LANG_AVAILABLE) {
            return requested
        }

        val fallback = Locale.getDefault()
        if (current.isLanguageAvailable(fallback) >= TextToSpeech.LANG_AVAILABLE) {
            return fallback
        }

        val english = Locale.US
        if (current.isLanguageAvailable(english) >= TextToSpeech.LANG_AVAILABLE) {
            return english
        }

        return null
    }

    private fun finishIfLastUtterance(utteranceId: String?) {
        if (utteranceId == null || utteranceId != finalUtteranceId) return
        finalUtteranceId = null
        onSpeakingChanged(false)
    }

    private fun failIfLastUtterance(utteranceId: String?, message: String) {
        if (utteranceId == null || utteranceId != finalUtteranceId) return
        finalUtteranceId = null
        onSpeakingChanged(false)
        onError(message)
    }

    private companion object {
        const val MAX_ERROR_CHARS = 500
        const val DEFAULT_SPEECH_RATE = 1.0f
        const val DEFAULT_PITCH = 1.0f
    }
}
