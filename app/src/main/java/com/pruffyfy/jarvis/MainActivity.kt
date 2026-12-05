package com.pruffyfy.jarvis

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.nio.charset.StandardCharsets
import java.security.KeyStore
import java.util.concurrent.Executors
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import org.json.JSONArray
import org.json.JSONObject

/**
 * Conversation primitives are independent from the UI.
 * A Jarvis-owned inference runtime can implement AssistantEngine later
 * without changing MainActivity or the conversation store.
 */
private data class ChatMessage(
    val role: String,
    val content: String,
    val timestamp: Long = System.currentTimeMillis()
)

private sealed class EngineResult {
    data class Success(val text: String) : EngineResult()
    data class Failure(val message: String) : EngineResult()
}

private interface AssistantEngine {
    fun respond(conversation: List<ChatMessage>): EngineResult
}

private object ConversationWindow {
    private const val MAX_MESSAGES = 24
    private const val MAX_TOTAL_CHARS = 18_000
    private const val MAX_MESSAGE_CHARS = 8_000

    fun select(messages: List<ChatMessage>): List<ChatMessage> {
        val selected = ArrayList<ChatMessage>()
        var totalChars = 0

        for (message in messages.asReversed()) {
            if (selected.size >= MAX_MESSAGES) break

            val safeContent = if (message.content.length > MAX_MESSAGE_CHARS) {
                message.content.take(MAX_MESSAGE_CHARS) +
                    "\n[сообщение сокращено для передачи контекста]"
            } else {
                message.content
            }

            if (totalChars + safeContent.length > MAX_TOTAL_CHARS) {
                if (selected.isEmpty()) {
                    selected.add(message.copy(content = safeContent.take(MAX_TOTAL_CHARS)))
                }
                break
            }

            selected.add(message.copy(content = safeContent))
            totalChars += safeContent.length
        }

        return selected.asReversed()
    }
}

/**
 * AES/GCM encryption with a non-exportable key protected by Android Keystore.
 * API credentials and saved dialogue are encrypted before SharedPreferences.
 */
private class SecureStringStore(context: Context) {
    private val preferences = context.applicationContext.getSharedPreferences(
        "jarvis_secure_store",
        Context.MODE_PRIVATE
    )

    @Synchronized
    fun put(name: String, value: String) {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, getOrCreateKey())

        val iv = cipher.iv
        val encrypted = cipher.doFinal(value.toByteArray(StandardCharsets.UTF_8))
        val payload = ByteArray(iv.size + encrypted.size)
        System.arraycopy(iv, 0, payload, 0, iv.size)
        System.arraycopy(encrypted, 0, payload, iv.size, encrypted.size)

        val saved = preferences.edit()
            .putString(name, Base64.encodeToString(payload, Base64.NO_WRAP))
            .commit()
        check(saved) { "Не удалось сохранить зашифрованные данные." }
    }

    @Synchronized
    fun get(name: String): String? {
        val encoded = preferences.getString(name, null) ?: return null
        try {
            val payload = Base64.decode(encoded, Base64.NO_WRAP)
            val ivSize = 12
            require(payload.size > ivSize) { "Повреждённый зашифрованный блок." }

            val iv = payload.copyOfRange(0, ivSize)
            val encrypted = payload.copyOfRange(ivSize, payload.size)
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(
                Cipher.DECRYPT_MODE,
                getOrCreateKey(),
                GCMParameterSpec(128, iv)
            )
            return String(cipher.doFinal(encrypted), StandardCharsets.UTF_8)
        } catch (error: Exception) {
            throw IllegalStateException(
                "Не удалось расшифровать локальные данные Jarvis. Они не были удалены.",
                error
            )
        }
    }

    @Synchronized
    fun remove(name: String) {
        val saved = preferences.edit().remove(name).commit()
        check(saved) { "Не удалось удалить сохранённый секрет." }
    }

    private fun getOrCreateKey(): SecretKey {
        val keyStore = KeyStore.getInstance("AndroidKeyStore")
        keyStore.load(null)

        val existing = keyStore.getKey(KEY_ALIAS, null)
        if (existing is SecretKey) return existing

        val generator = KeyGenerator.getInstance(
            KeyProperties.KEY_ALGORITHM_AES,
            "AndroidKeyStore"
        )
        val spec = KeyGenParameterSpec.Builder(
            KEY_ALIAS,
            KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
        )
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setRandomizedEncryptionRequired(true)
            .build()

        generator.init(spec)
        return generator.generateKey()
    }

    private companion object {
        const val KEY_ALIAS = "jarvis.local.data.aes.v1"
    }
}

private class ConversationMemory(context: Context) {
    private val secureStore = SecureStringStore(context)

    @Synchronized
    fun load(): List<ChatMessage> {
        val raw = secureStore.get(CONVERSATION_KEY) ?: return emptyList()
        return try {
            val array = JSONArray(raw)
            buildList {
                for (index in 0 until array.length()) {
                    val item = array.optJSONObject(index) ?: continue
                    val role = item.optString("role")
                    val message = item.optString("content")
                    if ((role == "user" || role == "assistant") && message.isNotBlank()) {
                        add(
                            ChatMessage(
                                role = role,
                                content = message,
                                timestamp = item.optLong("timestamp", 0L)
                            )
                        )
                    }
                }
            }
        } catch (error: Exception) {
            throw IllegalStateException(
                "История Jarvis повреждена или недоступна. Исходные данные сохранены.",
                error
            )
        }
    }

    @Synchronized
    fun append(message: ChatMessage) {
        val boundedMessage = if (message.content.length > MAX_MESSAGE_CHARS) {
            message.copy(content = message.content.take(MAX_MESSAGE_CHARS))
        } else {
            message
        }

        val updated = (load() + boundedMessage).takeLast(MAX_SAVED_MESSAGES).toMutableList()
        var totalChars = updated.sumOf { it.content.length }
        while (updated.size > 1 && totalChars > MAX_TOTAL_CHARS) {
            totalChars -= updated.removeAt(0).content.length
        }

        val array = JSONArray()
        updated.forEach { item ->
            array.put(
                JSONObject()
                    .put("role", item.role)
                    .put("content", item.content)
                    .put("timestamp", item.timestamp)
            )
        }
        secureStore.put(CONVERSATION_KEY, array.toString())
    }

    @Synchronized
    fun clear() {
        secureStore.remove(CONVERSATION_KEY)
    }

    private companion object {
        const val CONVERSATION_KEY = "conversation.v1"
        const val MAX_SAVED_MESSAGES = 60
        const val MAX_MESSAGE_CHARS = 12_000
        const val MAX_TOTAL_CHARS = 120_000
    }
}

/**
 * Temporary network adapter. The application depends on AssistantEngine,
 * not on this protocol. The future owned model will use another implementation.
 */
private class OpenAiCompatibleEngine(
    private val endpoint: String,
    private val apiKey: String,
    private val model: String
) : AssistantEngine {

    override fun respond(conversation: List<ChatMessage>): EngineResult {
        var connection: HttpURLConnection? = null
        return try {
            validateEndpoint(endpoint)
            require(apiKey.isNotBlank()) { "Не задан API-ключ." }
            require(model.isNotBlank()) { "Не указана модель." }
            require(conversation.isNotEmpty()) { "В диалоге пока нет сообщений." }

            connection = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = READ_TIMEOUT_MS
                doOutput = true
                useCaches = false
                setRequestProperty("Authorization", "Bearer $apiKey")
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("Accept", "application/json")
            }

            val requestBody = buildRequestBody(conversation).toString()
            connection.outputStream.use { output ->
                output.write(requestBody.toByteArray(StandardCharsets.UTF_8))
            }

            val statusCode = connection.responseCode
            val responseStream = if (statusCode in 200..299) {
                connection.inputStream
            } else {
                connection.errorStream
            }
            val responseBody = responseStream?.bufferedReader(StandardCharsets.UTF_8)
                ?.use { it.readText() }
                .orEmpty()

            if (statusCode !in 200..299) {
                val detail = responseBody.take(MAX_ERROR_CHARS)
                EngineResult.Failure(
                    if (detail.isBlank()) "Сервис вернул HTTP $statusCode."
                    else "Сервис вернул HTTP $statusCode: $detail"
                )
            } else {
                val answer = extractAnswer(responseBody)
                if (answer.isBlank()) {
                    EngineResult.Failure("Сервис вернул пустой ответ.")
                } else {
                    EngineResult.Success(answer)
                }
            }
        } catch (error: Exception) {
            EngineResult.Failure(
                error.message?.take(MAX_ERROR_CHARS)
                    ?.takeIf { it.isNotBlank() }
                    ?: "Неизвестная ошибка при обращении к модели."
            )
        } finally {
            connection?.disconnect()
        }
    }

    private fun buildRequestBody(conversation: List<ChatMessage>): JSONObject {
        val messages = JSONArray()
        messages.put(
            JSONObject()
                .put("role", "system")
                .put(
                    "content",
                    "Ты Jarvis — внимательный мобильный AI-помощник. " +
                        "Учитывай весь переданный диалог, не выдумывай факты и прямо отмечай неопределённость. " +
                        "Отвечай на языке пользователя. Не утверждай, что выполнил действие, если инструмент его не выполнил."
                )
        )

        ConversationWindow.select(conversation).forEach { message ->
            messages.put(
                JSONObject()
                    .put("role", message.role)
                    .put("content", message.content)
            )
        }

        return JSONObject()
            .put("model", model)
            .put("messages", messages)
            .put("temperature", 0.7)
            .put("stream", false)
    }

    private fun extractAnswer(responseBody: String): String {
        val root = JSONObject(responseBody)
        val choices = root.optJSONArray("choices")
            ?: throw IllegalStateException("В ответе API отсутствует массив choices.")
        val firstChoice = choices.optJSONObject(0)
            ?: throw IllegalStateException("API не вернул вариант ответа.")
        val message = firstChoice.optJSONObject("message")
            ?: throw IllegalStateException("В ответе API отсутствует объект message.")
        return message.optString("content").trim()
    }

    companion object {
        private const val CONNECT_TIMEOUT_MS = 15_000
        private const val READ_TIMEOUT_MS = 90_000
        private const val MAX_ERROR_CHARS = 1_000

        fun validateEndpoint(value: String) {
            val uri = URI(value.trim())
            val scheme = uri.scheme?.lowercase()
            val host = uri.host?.lowercase()
            require(host != null && uri.userInfo == null) {
                "Укажи корректный URL API без логина и пароля в адресе."
            }
            require(
                scheme == "https" ||
                    (scheme == "http" && host in setOf("localhost", "127.0.0.1", "::1"))
            ) {
                "Для удалённого сервера нужен HTTPS. HTTP разрешён только для localhost."
            }
        }
    }
}

class MainActivity : Activity() {
    private lateinit var messages: LinearLayout
    private lateinit var input: EditText
    private lateinit var status: TextView
    private lateinit var scrollView: ScrollView
    private lateinit var sendButton: Button
    private lateinit var voiceButton: Button
    private lateinit var autoSpeakButton: Button
    private lateinit var settingsButton: Button
    private lateinit var newChatButton: Button
    private var speechOutput: AssistantSpeechOutput? = null
    private var activeSpeakButton: Button? = null
    private var autoSpeakReplies = false

    private val preferences by lazy {
        getSharedPreferences("jarvis", MODE_PRIVATE)
    }
    private val secureStore by lazy {
        SecureStringStore(applicationContext)
    }
    private val conversationMemory by lazy {
        ConversationMemory(applicationContext)
    }
    private val executor = Executors.newSingleThreadExecutor()
    private var speechRecognizer: SpeechRecognizer? = null
    private var speechActive = false

    @Volatile
    private var requestInProgress = false

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        autoSpeakReplies = preferences.getBoolean(AUTO_SPEAK_KEY, false)
        buildUi()
        initializeSpeechOutput()
        val migrationStatus = migrateLegacyApiKey()
        restoreConversation()
        migrationStatus?.let { status.text = it }
    }

    /**
     * The previous app version stored "api_key" in ordinary preferences.
     * Migrate it only after the encrypted write has been committed; if that
     * fails, leave the original value untouched so the user does not lose it.
     */
    private fun migrateLegacyApiKey(): String? {
        val legacyKey = preferences.getString("api_key", null) ?: return null

        if (legacyKey.isBlank()) {
            val removed = preferences.edit().remove("api_key").commit()
            return if (removed) {
                "Старая пустая запись ключа удалена"
            } else {
                "Не удалось очистить старую запись ключа"
            }
        }

        return try {
            val alreadyEncrypted = secureStore.get(API_KEY_NAME)
            if (alreadyEncrypted.isNullOrBlank()) {
                secureStore.put(API_KEY_NAME, legacyKey)
            }

            val removed = preferences.edit().remove("api_key").commit()
            if (removed) {
                "Старый API-ключ перенесён в защищённое хранилище"
            } else {
                "Ключ зашифрован, но старая незашифрованная запись пока осталась"
            }
        } catch (error: Exception) {
            "Не удалось перенести старый API-ключ: " +
                (error.message ?: "неизвестная ошибка") +
                ". Исходная запись не удалялась."
        }
    }

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(20, 16, 20, 14)
            setBackgroundColor(Color.rgb(13, 15, 21))
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        header.addView(
            TextView(this).apply {
                text = "JARVIS"
                textSize = 27f
                setTextColor(Color.WHITE)
                typeface = Typeface.DEFAULT_BOLD
                letterSpacing = 0.08f
            },
            LinearLayout.LayoutParams(0, 52, 1f)
        )

        autoSpeakButton = Button(this).apply {
            textSize = 17f
            setTextColor(Color.WHITE)
            background = rounded(Color.rgb(34, 38, 49), 18)
            contentDescription = "Автоозвучивание ответов"
            setOnClickListener { toggleAutoSpeakReplies() }
        }
        updateAutoSpeakButton()
        header.addView(
            autoSpeakButton,
            LinearLayout.LayoutParams(46, 44).apply { rightMargin = 7 }
        )

        newChatButton = Button(this).apply {
            text = "Новый чат"
            textSize = 12f
            setTextColor(Color.LTGRAY)
            background = rounded(Color.rgb(34, 38, 49), 18)
            setOnClickListener { confirmNewChat() }
        }
        header.addView(
            newChatButton,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                44
            )
        )
        root.addView(header)

        status = TextView(this).apply {
            text = "Локальная история защищена"
            textSize = 12f
            setTextColor(Color.rgb(145, 155, 174))
        }
        root.addView(status, LinearLayout.LayoutParams(-1, 28))

        messages = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(2, 8, 2, 12)
        }

        scrollView = ScrollView(this).apply {
            isFillViewport = true
            addView(messages)
        }
        root.addView(scrollView, LinearLayout.LayoutParams(-1, 0, 1f))

        val inputRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        input = EditText(this).apply {
            hint = "Напиши Jarvis…"
            setHintTextColor(Color.rgb(120, 128, 144))
            setTextColor(Color.WHITE)
            textSize = 15f
            maxLines = 4
            minLines = 1
            gravity = Gravity.CENTER_VERTICAL
            setPadding(18, 8, 18, 8)
            background = rounded(Color.rgb(29, 33, 43), 22)
        }
        voiceButton = Button(this).apply {
            text = "🎙"
            textSize = 19f
            setTextColor(Color.WHITE)
            contentDescription = "Голосовой ввод"
            background = rounded(Color.rgb(34, 38, 49), 22)
            setOnClickListener { requestVoiceInput() }
        }
        inputRow.addView(
            voiceButton,
            LinearLayout.LayoutParams(54, 58).apply { rightMargin = 8 }
        )
        inputRow.addView(input, LinearLayout.LayoutParams(0, 58, 1f))

        sendButton = Button(this).apply {
            text = "➤"
            textSize = 19f
            setTextColor(Color.WHITE)
            background = rounded(Color.rgb(54, 105, 242), 22)
            setOnClickListener { sendMessage() }
        }
        inputRow.addView(
            sendButton,
            LinearLayout.LayoutParams(62, 58).apply { leftMargin = 9 }
        )
        root.addView(inputRow)

        settingsButton = Button(this).apply {
            text = "Настройки подключения модели"
            setTextColor(Color.LTGRAY)
            background = rounded(Color.rgb(29, 33, 43), 18)
            setOnClickListener { showSettings() }
        }
        root.addView(
            settingsButton,
            LinearLayout.LayoutParams(-1, 48).apply { topMargin = 10 }
        )

        setContentView(root)
    }

    private fun restoreConversation() {
        try {
            val saved = conversationMemory.load()
            saved.forEach { addMessage(it.role, it.content) }

            if (saved.isEmpty()) {
                addMessage(
                    "assistant",
                    "Я готов. История диалога хранится на устройстве в зашифрованном виде. " +
                        "Подключение модели настраивается отдельно."
                )
            } else {
                status.text = "Восстановлено сообщений: ${saved.size}"
            }
        } catch (error: Exception) {
            status.text = "Ошибка чтения защищённой истории"
            addMessage(
                "assistant",
                error.message ?: "Не удалось прочитать локальную историю. Она не была удалена."
            )
        }
        scrollToBottom()
    }

    /**
     * Starts one user-requested recognition session. Nothing is recorded in the background.
     * Recognized words are placed in the input field and are not sent automatically.
     */
    private fun requestVoiceInput() {
        if (requestInProgress) return
        if (speechActive) {
            cancelVoiceRecognition("Голосовой ввод остановлен пользователем.")
            return
        }

        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            setVoiceButtonListening(false)
            status.text = "На устройстве нет доступной службы распознавания речи."
            return
        }

        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            voiceButton.isEnabled = false
            requestPermissions(
                arrayOf(Manifest.permission.RECORD_AUDIO),
                REQUEST_AUDIO_PERMISSION
            )
            return
        }

        startVoiceRecognition()
    }

    private fun startVoiceRecognition() {
        if (isFinishing || isDestroyed) return

        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            setVoiceButtonListening(false)
            voiceButton.isEnabled = true
            status.text = "Служба распознавания речи недоступна."
            return
        }

        val recognizer = try {
            speechRecognizer ?: SpeechRecognizer.createSpeechRecognizer(this).also { created ->
                created.setRecognitionListener(object : RecognitionListener {
                    override fun onReadyForSpeech(params: Bundle?) {
                        if (speechActive) status.text = "Слушаю один запрос…"
                    }

                    override fun onBeginningOfSpeech() {
                        if (speechActive) status.text = "Говори…"
                    }

                    override fun onRmsChanged(rmsdB: Float) = Unit

                    override fun onBufferReceived(buffer: ByteArray?) = Unit

                    override fun onEndOfSpeech() {
                        if (speechActive) status.text = "Распознаю речь…"
                    }

                    override fun onError(error: Int) {
                        finishVoiceRecognition(
                            recognizedText = null,
                            message = speechErrorMessage(error)
                        )
                    }

                    override fun onResults(results: Bundle?) {
                        val recognized = results
                            ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                            ?.firstOrNull()
                            ?.trim()
                            .orEmpty()
                        finishVoiceRecognition(
                            recognizedText = recognized,
                            message = if (recognized.isBlank()) {
                                "Не удалось распознать речь. Попробуй ещё раз."
                            } else {
                                "Речь распознана."
                            }
                        )
                    }

                    override fun onPartialResults(partialResults: Bundle?) = Unit

                    override fun onEvent(eventType: Int, params: Bundle?) = Unit
                })
                speechRecognizer = created
            }
        } catch (error: Exception) {
            setVoiceButtonListening(false)
            voiceButton.isEnabled = true
            status.text = "Не удалось запустить распознавание: " +
                (error.message ?: "служба речи недоступна")
            return
        }

        val recognitionIntent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(
                RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                RecognizerIntent.LANGUAGE_MODEL_FREE_FORM
            )
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
            putExtra(RecognizerIntent.EXTRA_PROMPT, "Скажи запрос для Jarvis")
        }

        speechActive = true
        setVoiceButtonListening(true)
        voiceButton.isEnabled = true
        voiceButton.alpha = 1f
        sendButton.isEnabled = false
        sendButton.alpha = 0.55f
        status.text = "Слушаю один запрос. Нажми «Стоп», чтобы отменить."

        try {
            recognizer.startListening(recognitionIntent)
        } catch (error: Exception) {
            speechActive = false
            setVoiceButtonListening(false)
            voiceButton.isEnabled = true
            voiceButton.alpha = 1f
            sendButton.isEnabled = true
            sendButton.alpha = 1f
            status.text = "Не удалось начать запись: " +
                (error.message ?: "служба речи недоступна")
        }
    }

    private fun finishVoiceRecognition(recognizedText: String?, message: String) {
        if (!speechActive || isFinishing || isDestroyed) return

        speechActive = false
        setVoiceButtonListening(false)
        voiceButton.isEnabled = !requestInProgress
        voiceButton.alpha = if (voiceButton.isEnabled) 1f else 0.55f
        sendButton.isEnabled = !requestInProgress
        sendButton.alpha = if (sendButton.isEnabled) 1f else 0.55f

        if (!recognizedText.isNullOrBlank()) {
            input.setText(recognizedText)
            input.setSelection(input.text.length)
            status.text = "Текст распознан. Проверь его и нажми «Отправить»."
        } else {
            status.text = message
        }
    }

    private fun cancelVoiceRecognition(message: String) {
        if (!speechActive) return
        speechActive = false
        try {
            speechRecognizer?.cancel()
        } catch (_: Exception) {
            // The recognition service may already have released its audio session.
        }
        setVoiceButtonListening(false)
        voiceButton.isEnabled = !requestInProgress
        voiceButton.alpha = if (voiceButton.isEnabled) 1f else 0.55f
        sendButton.isEnabled = !requestInProgress
        sendButton.alpha = if (sendButton.isEnabled) 1f else 0.55f
        status.text = message
    }

    private fun setVoiceButtonListening(listening: Boolean) {
        voiceButton.text = if (listening) "■" else "🎙"
        voiceButton.contentDescription = if (listening) {
            "Остановить голосовой ввод"
        } else {
            "Голосовой ввод"
        }
    }

    private fun speechErrorMessage(error: Int): String = when (error) {
        SpeechRecognizer.ERROR_AUDIO -> "Ошибка аудиозаписи. Проверь микрофон."
        SpeechRecognizer.ERROR_CLIENT -> "Распознавание речи было остановлено."
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS ->
            "Android не предоставил разрешение на микрофон."
        SpeechRecognizer.ERROR_NETWORK -> "Служба распознавания не смогла подключиться к сети."
        SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "Истекло время ожидания распознавания речи."
        SpeechRecognizer.ERROR_NO_MATCH -> "Речь не распознана. Попробуй сказать ещё раз."
        SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Служба распознавания уже занята."
        SpeechRecognizer.ERROR_SERVER -> "Служба распознавания вернула ошибку."
        SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "Я не услышал речь. Попробуй ещё раз."
        else -> "Не удалось распознать речь. Код ошибки: $error."
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQUEST_AUDIO_PERMISSION) return

        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            startVoiceRecognition()
        } else {
            setVoiceButtonListening(false)
            voiceButton.isEnabled = true
            voiceButton.alpha = 1f
            status.text = "Разрешение на микрофон не выдано. Голосовой ввод не запускался."
        }
    }

    override fun onPause() {
        if (speechActive) {
            cancelVoiceRecognition("Голосовой ввод остановлен: Jarvis ушёл в фон.")
        }
        speechOutput?.stop()
        super.onPause()
    }

    private fun sendMessage() {
        if (requestInProgress || speechActive) return

        val prompt = input.text.toString().trim()
        if (prompt.isEmpty()) return

        try {
            conversationMemory.append(ChatMessage("user", prompt))
            addMessage("user", prompt)
            input.text.clear()
        } catch (error: Exception) {
            status.text = "Не удалось сохранить сообщение"
            addMessage("assistant", error.message ?: "Ошибка защищённого хранилища.")
            return
        }

        if (executeMobileCommand(prompt)) return

        val endpoint = preferences.getString("endpoint", "").orEmpty().trim()
        val model = preferences.getString("model", "").orEmpty().trim()
        val apiKey = try {
            secureStore.get(API_KEY_NAME).orEmpty()
        } catch (error: Exception) {
            status.text = "Ошибка защищённого хранилища"
            addMessage("assistant", error.message ?: "Не удалось прочитать ключ.")
            return
        }

        if (endpoint.isBlank() || model.isBlank() || apiKey.isBlank()) {
            status.text = "Модель не подключена"
            addMessage(
                "assistant",
                "Сообщение сохранено. Настрой HTTPS endpoint, название модели и API-ключ, " +
                    "затем отправь следующий запрос. Я не буду выдавать отсутствие модели за собственный ответ."
            )
            return
        }

        requestInProgress = true
        setControlsEnabled(false)
        status.text = "Jarvis обрабатывает диалог…"

        executor.execute {
            val result = try {
                OpenAiCompatibleEngine(endpoint, apiKey, model)
                    .respond(conversationMemory.load())
            } catch (error: Exception) {
                EngineResult.Failure(error.message ?: "Не удалось загрузить историю диалога.")
            }

            runOnUiThread {
                when (result) {
                    is EngineResult.Success -> {
                        try {
                            conversationMemory.append(ChatMessage("assistant", result.text))
                            addMessage("assistant", result.text, speakAutomatically = true)
                            status.text = "Готов • история сохранена"
                        } catch (error: Exception) {
                            addMessage(
                                "assistant",
                                "Ответ получен, но сохранить его в защищённую историю не удалось: " +
                                    (error.message ?: "неизвестная ошибка")
                            )
                            status.text = "Ошибка сохранения истории"
                        }
                    }

                    is EngineResult.Failure -> {
                        addMessage("assistant", "Не удалось получить ответ: ${result.message}")
                        status.text = "Ошибка запроса"
                    }
                }

                requestInProgress = false
                setControlsEnabled(true)
                scrollToBottom()
            }
        }
    }

    /**
     * Handles supported phone actions locally. Unrecognized requests continue to the AI endpoint.
     */
    private fun executeMobileCommand(prompt: String): Boolean {
        val command = MobileCommandParser.parse(prompt) ?: return false
        val response = try {
            PhoneActionExecutor.execute(this, command)
        } catch (error: Exception) {
            "Не удалось выполнить Android-команду: " +
                (error.message ?: "неизвестная ошибка")
        }

        return try {
            conversationMemory.append(ChatMessage("assistant", response))
            addMessage("assistant", response, speakAutomatically = true)
            status.text = "Ответ Android-команды сформирован локально"
            true
        } catch (error: Exception) {
            addMessage(
                "assistant",
                response + "\n\nНе удалось сохранить результат в защищённую историю: " +
                    (error.message ?: "неизвестная ошибка")
            )
            status.text = "Ошибка сохранения истории"
            true
        }
    }

    private fun showSettings() {
        val form = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 8, 24, 4)
        }

        val endpointInput = EditText(this).apply {
            hint = "HTTPS endpoint, например https://server/v1/chat/completions"
            setSingleLine(true)
            setText(preferences.getString("endpoint", ""))
        }
        val modelInput = EditText(this).apply {
            hint = "Идентификатор модели"
            setSingleLine(true)
            setText(preferences.getString("model", ""))
        }
        val keyInput = EditText(this).apply {
            hint = "API-ключ (пусто — оставить сохранённый)"
            setSingleLine(true)
            inputType = 0x00000081
        }

        form.addView(endpointInput)
        form.addView(modelInput)
        form.addView(keyInput)

        val dialog = AlertDialog.Builder(this)
            .setTitle("Подключение модели")
            .setMessage(
                "Ключ сохраняется отдельно в зашифрованном хранилище Android Keystore. " +
                    "Не вставляй ключ в адрес сервера."
            )
            .setView(form)
            .setPositiveButton("Сохранить", null)
            .setNeutralButton("Удалить ключ", null)
            .setNegativeButton("Отмена", null)
            .create()

        dialog.setOnShowListener {
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val endpoint = endpointInput.text.toString().trim()
                val model = modelInput.text.toString().trim()
                val newKey = keyInput.text.toString()

                try {
                    OpenAiCompatibleEngine.validateEndpoint(endpoint)
                    require(model.isNotBlank()) { "Укажи идентификатор модели." }
                    if (newKey.isNotBlank()) {
                        secureStore.put(API_KEY_NAME, newKey)
                    }

                    preferences.edit()
                        .putString("endpoint", endpoint)
                        .putString("model", model)
                        .apply()

                    status.text = "Настройки сохранены"
                    dialog.dismiss()
                } catch (error: Exception) {
                    endpointInput.error = error.message ?: "Проверь настройки."
                }
            }

            dialog.getButton(AlertDialog.BUTTON_NEUTRAL).setOnClickListener {
                try {
                    secureStore.remove(API_KEY_NAME)
                    status.text = "Сохранённый ключ удалён"
                    dialog.dismiss()
                } catch (error: Exception) {
                    keyInput.error = error.message ?: "Не удалось удалить ключ."
                }
            }
        }
        dialog.show()
    }

    private fun confirmNewChat() {
        if (requestInProgress) return
        AlertDialog.Builder(this)
            .setTitle("Начать новый диалог?")
            .setMessage("Текущая зашифрованная история будет удалена с устройства.")
            .setNegativeButton("Отмена", null)
            .setPositiveButton("Очистить") { _, _ ->
                try {
                    conversationMemory.clear()
                    messages.removeAllViews()
                    addMessage(
                        "assistant",
                        "Новый диалог начат. Предыдущая история удалена из локального хранилища."
                    )
                    status.text = "Новый диалог"
                } catch (error: Exception) {
                    status.text = "Не удалось очистить историю"
                    addMessage("assistant", error.message ?: "Ошибка очистки.")
                }
            }
            .show()
    }

    private fun addMessage(
        role: String,
        messageText: String,
        speakAutomatically: Boolean = false
    ) {
        val isUser = role == "user"
        val messageColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = if (isUser) Gravity.END else Gravity.START
        }
        val bubble = TextView(this).apply {
            this.text = (if (isUser) "Вы" else "JARVIS") + "\n" + messageText
            textSize = 14.5f
            setTextColor(Color.rgb(239, 242, 248))
            setPadding(16, 13, 16, 13)
            background = rounded(
                if (isUser) Color.rgb(42, 75, 145) else Color.rgb(29, 33, 43),
                18
            )
            setTextIsSelectable(true)
            gravity = Gravity.START
        }
        messageColumn.addView(
            bubble,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            )
        )

        var messageSpeakButton: Button? = null
        if (!isUser) {
            messageSpeakButton = Button(this).apply {
                text = "▶ Озвучить"
                textSize = 11f
                setTextColor(Color.rgb(190, 202, 224))
                background = rounded(Color.rgb(24, 28, 37), 14)
                contentDescription = "Озвучить ответ Jarvis"
                setOnClickListener {
                    val output = speechOutput
                    if (output?.isSpeaking == true && activeSpeakButton === this) {
                        output.stop()
                    } else {
                        output?.stop()
                        activeSpeakButton = this
                        this.text = "…"
                        if (output?.speak(messageText) != true) {
                            this.text = "▶ Озвучить"
                            activeSpeakButton = null
                        }
                    }
                }
            }
            messageColumn.addView(
                messageSpeakButton,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    40
                ).apply { topMargin = 3 }
            )
        }

        val params = LinearLayout.LayoutParams(
            if (isUser) (resources.displayMetrics.widthPixels * 0.82f).toInt()
            else LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            bottomMargin = 10
            gravity = if (isUser) Gravity.END else Gravity.START
        }
        messages.addView(messageColumn, params)

        if (!isUser && speakAutomatically && autoSpeakReplies && messageSpeakButton != null) {
            activeSpeakButton?.text = "▶ Озвучить"
            activeSpeakButton = messageSpeakButton
            messageSpeakButton.text = "…"
            if (speechOutput?.speak(messageText) != true) {
                messageSpeakButton.text = "▶ Озвучить"
                activeSpeakButton = null
            }
        }
        scrollToBottom()
    }

    private fun initializeSpeechOutput() {
        speechOutput = AssistantSpeechOutput(
            context = applicationContext,
            onReadyChanged = { ready ->
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    autoSpeakButton.isEnabled = ready
                    autoSpeakButton.alpha = if (ready) 1f else 0.5f
                    if (!ready) {
                        status.text = "Системное озвучивание недоступно на устройстве."
                    }
                }
            },
            onSpeakingChanged = { speaking ->
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    val button = activeSpeakButton
                    if (button != null) {
                        button.text = if (speaking) "■ Стоп" else "▶ Озвучить"
                    }
                    if (!speaking) activeSpeakButton = null
                }
            },
            onError = { message ->
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    activeSpeakButton?.text = "▶ Озвучить"
                    activeSpeakButton = null
                    status.text = message
                }
            }
        )
    }

    private fun toggleAutoSpeakReplies() {
        autoSpeakReplies = !autoSpeakReplies
        preferences.edit().putBoolean(AUTO_SPEAK_KEY, autoSpeakReplies).apply()
        updateAutoSpeakButton()
        if (!autoSpeakReplies) {
            speechOutput?.stop()
            status.text = "Автоозвучивание выключено."
        } else {
            status.text = "Новые ответы будут озвучиваться автоматически."
        }
    }

    private fun updateAutoSpeakButton() {
        if (!::autoSpeakButton.isInitialized) return
        autoSpeakButton.text = if (autoSpeakReplies) "🔊" else "🔈"
        autoSpeakButton.contentDescription = if (autoSpeakReplies) {
            "Автоозвучивание включено"
        } else {
            "Автоозвучивание выключено"
        }
    }

    private fun setControlsEnabled(enabled: Boolean) {
        input.isEnabled = enabled
        sendButton.isEnabled = enabled && !speechActive
        voiceButton.isEnabled = enabled
        autoSpeakButton.isEnabled = enabled && (speechOutput?.isReady == true)
        settingsButton.isEnabled = enabled
        newChatButton.isEnabled = enabled
        sendButton.alpha = if (enabled && !speechActive) 1f else 0.55f
        voiceButton.alpha = if (enabled) 1f else 0.55f
        autoSpeakButton.alpha = if (autoSpeakButton.isEnabled) 1f else 0.55f
    }

    private fun scrollToBottom() {
        if (::scrollView.isInitialized) {
            scrollView.post { scrollView.fullScroll(View.FOCUS_DOWN) }
        }
    }

    private fun rounded(color: Int, radiusDp: Int): GradientDrawable {
        val density = resources.displayMetrics.density
        return GradientDrawable().apply {
            setColor(color)
            cornerRadius = radiusDp * density
        }
    }

    override fun onDestroy() {
        speechActive = false
        try {
            speechRecognizer?.cancel()
        } catch (_: Exception) {
            // The recognition service may already have released its audio session.
        }
        speechRecognizer?.destroy()
        speechRecognizer = null
        speechOutput?.shutdown()
        speechOutput = null
        executor.shutdownNow()
        super.onDestroy()
    }

    private companion object {
        const val API_KEY_NAME = "provider.api_key.v1"
        const val AUTO_SPEAK_KEY = "auto_speak_replies.v1"
        const val REQUEST_AUDIO_PERMISSION = 8102
    }
}
