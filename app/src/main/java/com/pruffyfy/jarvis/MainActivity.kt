package com.pruffyfy.jarvis

import android.app.Activity
import android.app.AlertDialog
import android.Manifest
import android.content.pm.PackageManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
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
import java.util.Locale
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
private data class SourceReference(
    val title: String,
    val url: String?,
    val license: String?
)

private data class ChatMessage(
    val role: String,
    val content: String,
    val timestamp: Long = System.currentTimeMillis(),
    val engine: String? = null,
    val sources: List<SourceReference> = emptyList(),
    val knowledgeFound: Boolean? = null
)

private sealed class EngineResult {
    data class Success(
        val text: String,
        val engine: String,
        val sources: List<SourceReference>,
        val knowledgeFound: Boolean
    ) : EngineResult()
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
                        val sourcesJson = item.optJSONArray("sources") ?: JSONArray()
                        val sources = buildList {
                            for (sourceIndex in 0 until sourcesJson.length()) {
                                val source = sourcesJson.optJSONObject(sourceIndex) ?: continue
                                val title = source.optString("title").ifBlank {
                                    source.optString("source", "Локальный источник")
                                }
                                val url = if (source.isNull("url")) {
                                    null
                                } else {
                                    source.optString("url")
                                        .takeIf { OpenAiCompatibleEngine.isTrustedSourceUrl(it) }
                                }
                                val license = if (source.isNull("license")) {
                                    null
                                } else {
                                    source.optString("license").takeIf { it.isNotBlank() }
                                }
                                add(SourceReference(title, url, license))
                            }
                        }
                        val engine = if (item.isNull("engine")) {
                            null
                        } else {
                            item.optString("engine").takeIf { it.isNotBlank() }
                        }
                        val knowledgeFound = if (item.isNull("knowledge_found")) {
                            null
                        } else {
                            item.optBoolean("knowledge_found")
                        }
                        add(
                            ChatMessage(
                                role = role,
                                content = message,
                                timestamp = item.optLong("timestamp", 0L),
                                engine = engine,
                                sources = sources,
                                knowledgeFound = knowledgeFound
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
                    .put("engine", item.engine ?: JSONObject.NULL)
                    .put("knowledge_found", item.knowledgeFound ?: JSONObject.NULL)
                    .put(
                        "sources",
                        JSONArray().apply {
                            item.sources.forEach { source ->
                                put(
                                    JSONObject()
                                        .put("title", source.title)
                                        .put("url", source.url ?: JSONObject.NULL)
                                        .put("license", source.license ?: JSONObject.NULL)
                                )
                            }
                        }
                    )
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
                val root = JSONObject(responseBody)
                val answer = extractAnswer(root)
                if (answer.isBlank()) {
                    EngineResult.Failure("Сервис вернул пустой ответ.")
                } else {
                    EngineResult.Success(
                        text = answer,
                        engine = root.optString("engine", "unknown"),
                        sources = extractSources(root.optJSONArray("sources")),
                        knowledgeFound = root.optBoolean("knowledge_found", false)
                    )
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

    private fun extractAnswer(root: JSONObject): String {
        val choices = root.optJSONArray("choices")
            ?: throw IllegalStateException("В ответе API отсутствует массив choices.")
        val firstChoice = choices.optJSONObject(0)
            ?: throw IllegalStateException("API не вернул вариант ответа.")
        val message = firstChoice.optJSONObject("message")
            ?: throw IllegalStateException("В ответе API отсутствует объект message.")
        return message.optString("content").trim()
    }

    private fun extractSources(array: JSONArray?): List<SourceReference> {
        if (array == null) return emptyList()
        return buildList {
            for (index in 0 until minOf(array.length(), MAX_DISPLAYED_SOURCES)) {
                val item = array.optJSONObject(index) ?: continue
                val title = item.optString("title").ifBlank {
                    item.optString("source", "Локальный источник")
                }
                val rawUrl = item.optString("source_url")
                val safeUrl = rawUrl.takeIf { isTrustedSourceUrl(it) }
                val license = item.optString("license").takeIf { it.isNotBlank() }
                add(SourceReference(title, safeUrl, license))
            }
        }
    }

    private fun isTrustedSourceUrl(value: String): Boolean {
        return try {
            val uri = URI(value)
            uri.scheme.equals("https", ignoreCase = true) &&
                !uri.host.isNullOrBlank() &&
                uri.userInfo == null
        } catch (_: Exception) {
            false
        }
    }

    companion object {
        private const val CONNECT_TIMEOUT_MS = 15_000
        private const val READ_TIMEOUT_MS = 90_000
        private const val MAX_ERROR_CHARS = 1_000
        private const val MAX_DISPLAYED_SOURCES = 5

        fun isTrustedSourceUrl(value: String): Boolean {
            return try {
                val uri = URI(value)
                uri.scheme.equals("https", ignoreCase = true) &&
                    !uri.host.isNullOrBlank() &&
                    uri.userInfo == null
            } catch (_: Exception) {
                false
            }
        }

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
    private lateinit var settingsButton: Button
    private lateinit var browserButton: Button
    private lateinit var workspaceButton: Button
    private lateinit var newChatButton: Button
    private lateinit var voiceButton: Button
    private lateinit var speakButton: Button
    private var speechRecognizer: SpeechRecognizer? = null
    private var textToSpeech: TextToSpeech? = null
    private var speechOutputReady = false
    private var speechInputActive = false
    private var lastAssistantResponse = ""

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

    @Volatile
    private var requestInProgress = false

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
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
        speakButton = Button(this).apply {
            text = "🔊"
            contentDescription = "Озвучить последний ответ Jarvis"
            textSize = 17f
            setTextColor(Color.rgb(205, 217, 238))
            background = rounded(Color.rgb(29, 42, 63), 16)
            isEnabled = false
            setOnClickListener { speakLastResponse() }
        }
        header.addView(
            speakButton,
            LinearLayout.LayoutParams(48, 44).apply { leftMargin = 7 }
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
        inputRow.addView(input, LinearLayout.LayoutParams(0, 58, 1f))

        voiceButton = Button(this).apply {
            text = "🎙"
            contentDescription = "Продиктовать сообщение"
            textSize = 17f
            setTextColor(Color.rgb(208, 222, 255))
            background = rounded(Color.rgb(38, 57, 82), 19)
            setOnClickListener { startVoiceInput() }
        }
        inputRow.addView(
            voiceButton,
            LinearLayout.LayoutParams(52, 58).apply { leftMargin = 7 }
        )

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

        workspaceButton = Button(this).apply {
            text = "Память, документы и проекты"
            setTextColor(Color.rgb(210, 224, 255))
            background = rounded(Color.rgb(39, 55, 74), 18)
            setOnClickListener {
                startActivity(Intent(this@MainActivity, WorkspaceActivity::class.java))
            }
        }
        root.addView(
            workspaceButton,
            LinearLayout.LayoutParams(-1, 48).apply { topMargin = 10 }
        )

        browserButton = Button(this).apply {
            text = "Открыть браузер Jarvis"
            setTextColor(Color.rgb(210, 224, 255))
            background = rounded(Color.rgb(34, 49, 73), 18)
            setOnClickListener {
                startActivity(Intent(this@MainActivity, BrowserActivity::class.java))
            }
        }
        root.addView(
            browserButton,
            LinearLayout.LayoutParams(-1, 48).apply { topMargin = 10 }
        )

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
            saved.forEach {
                addMessage(
                    role = it.role,
                    text = it.content,
                    engine = it.engine,
                    sources = it.sources,
                    knowledgeFound = it.knowledgeFound
                )
            }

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

    private fun sendMessage() {
        if (requestInProgress) return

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
                            conversationMemory.append(
                                ChatMessage(
                                    role = "assistant",
                                    content = result.text,
                                    engine = result.engine,
                                    sources = result.sources,
                                    knowledgeFound = result.knowledgeFound
                                )
                            )
                            addMessage(
                                role = "assistant",
                                text = result.text,
                                engine = result.engine,
                                sources = result.sources,
                                knowledgeFound = result.knowledgeFound
                            )
                            status.text = engineStatus(result.engine, result.sources.size)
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
        text: String,
        engine: String? = null,
        sources: List<SourceReference> = emptyList(),
        knowledgeFound: Boolean? = null
    ) {
        val isUser = role == "user"
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(16, 13, 16, 13)
            background = rounded(
                if (isUser) Color.rgb(42, 75, 145) else Color.rgb(29, 33, 43),
                18
            )
        }

        card.addView(TextView(this).apply {
            this.text = if (isUser) "ВЫ" else "JARVIS"
            textSize = 10f
            letterSpacing = 0.08f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(
                if (isUser) Color.rgb(208, 222, 255)
                else Color.rgb(128, 166, 255)            )
        })

        card.addView(TextView(this).apply {
            this.text = text
            textSize = 14.5f
            setTextColor(Color.rgb(239, 242, 248))
            setPadding(0, 6, 0, 0)
            setTextIsSelectable(true)
            gravity = Gravity.START
        })

        if (!isUser && !engine.isNullOrBlank()) {
            val evidenceLabel = when {
                engine == "local_retrieval" && knowledgeFound == true ->
                    "Локальная база знаний • подтверждений: " + sources.size
                engine == "local_retrieval" ->
                    "Локальная база знаний • достаточных подтверждений нет"
                engine == "transformer" && knowledgeFound == false ->
                    "Transformer • ответ без подтверждённых локальных источников"
                engine == "transformer" ->
                    "Собственная модель Jarvis"
                else -> "Локальный инструмент • " + engine
            }
            card.addView(TextView(this).apply {
                this.text = evidenceLabel
                textSize = 10.5f
                setTextColor(Color.rgb(157, 170, 194))
                setPadding(0, 10, 0, 0)
            })
        }

        if (!isUser) {
            lastAssistantResponse = text
            if (::speakButton.isInitialized) {
                speakButton.isEnabled = speechOutputReady && !requestInProgress
            }
        }

        if (!isUser && sources.isNotEmpty()) {
            sources.forEach { source ->
                val sourceLabel = buildString {
                    append("↗  ")
                    append(source.title)
                    source.license?.let { append("  ·  " + it) }
                }
                card.addView(TextView(this).apply {
                    this.text = sourceLabel
                    textSize = 11.5f
                    setTextColor(Color.rgb(126, 171, 255))
                    setPadding(0, 8, 0, 0)
                    isClickable = !source.url.isNullOrBlank()
                    isFocusable = isClickable
                    if (isClickable) {
                        setOnClickListener { openSource(source.url!!) }
                    }
                })
            }
        }

        val params = LinearLayout.LayoutParams(
            if (isUser) (resources.displayMetrics.widthPixels * 0.82f).toInt()
            else LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            bottomMargin = 10
            gravity = if (isUser) Gravity.END else Gravity.START
        }
        messages.addView(card, params)
        scrollToBottom()
    }

    private fun engineStatus(engine: String, sourceCount: Int): String {
        return when (engine) {
            "local_retrieval" -> "Готов • локальных источников: " + sourceCount
            "transformer" -> "Готов • ответ сгенерирован Transformer"
            else -> "Готов • локальный инструмент: " + engine
        }
    }

    private fun openSource(value: String) {
        if (!OpenAiCompatibleEngine.isTrustedSourceUrl(value)) {
            status.text = "Ссылка на источник отклонена: разрешён только HTTPS"
            return
        }
        try {
            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(value)))
        } catch (_: Exception) {
            status.text = "Не удалось открыть источник"
        }
    }


    private fun initializeSpeechOutput() {
        textToSpeech = TextToSpeech(this) { result ->
            if (result == TextToSpeech.SUCCESS) {
                val engine = textToSpeech
                var languageResult = engine?.setLanguage(Locale.forLanguageTag("ru-RU"))
                    ?: TextToSpeech.LANG_NOT_SUPPORTED
                if (languageResult < 0) {
                    languageResult = engine?.setLanguage(Locale.getDefault())
                        ?: TextToSpeech.LANG_NOT_SUPPORTED
                }
                speechOutputReady = languageResult >= 0
                if (::speakButton.isInitialized) {
                    speakButton.isEnabled =
                        speechOutputReady && lastAssistantResponse.isNotBlank()
                }
                if (!speechOutputReady) {
                    status.text = "Озвучивание недоступно: установи голосовые данные русского языка в Android."
                }
            } else {
                speechOutputReady = false
                if (::speakButton.isInitialized) speakButton.isEnabled = false
                status.text = "Системный синтез речи не запустился."
            }
        }
    }

    private fun speakLastResponse() {
        val response = lastAssistantResponse.trim()
        if (response.isBlank()) {
            status.text = "Пока нечего озвучивать."
            return
        }
        if (!speechOutputReady || textToSpeech == null) {
            status.text = "Озвучивание недоступно. Проверь системный движок и голосовые данные."
            return
        }
        val text = response.take(3_500)
        val result = textToSpeech?.speak(
            text,
            TextToSpeech.QUEUE_FLUSH,
            null,
            "jarvis-answer"
        ) ?: TextToSpeech.ERROR
        status.text = when {
            result == TextToSpeech.ERROR -> "Не удалось запустить озвучивание."
            response.length > text.length -> "Озвучивается сокращённый ответ. Полный текст остаётся в чате."
            else -> "Озвучивается последний ответ Jarvis."
        }
    }

    private fun startVoiceInput() {
        if (speechInputActive) {
            speechRecognizer?.stopListening()
            status.text = "Завершаю распознавание…"
            return
        }
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            status.text = "На устройстве нет доступной системной службы распознавания речи."
            return
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(
                arrayOf(Manifest.permission.RECORD_AUDIO),
                REQUEST_RECORD_AUDIO
            )
            return
        }
        beginVoiceRecognition()
    }

    private fun beginVoiceRecognition() {
        if (speechRecognizer == null) {
            speechRecognizer = try {
                SpeechRecognizer.createSpeechRecognizer(this).apply {
                    setRecognitionListener(object : RecognitionListener {
                        override fun onReadyForSpeech(params: Bundle?) {
                            status.text = "Слушаю. Скажи сообщение, затем проверь распознанный текст."
                        }

                        override fun onBeginningOfSpeech() {
                            status.text = "Речь распознаётся…"
                        }

                        override fun onRmsChanged(rmsdB: Float) = Unit
                        override fun onBufferReceived(buffer: ByteArray?) = Unit

                        override fun onEndOfSpeech() {
                            status.text = "Обрабатываю речь…"
                        }

                        override fun onError(error: Int) {
                            speechInputActive = false
                            voiceButton.text = "🎙"
                            voiceButton.isEnabled = !requestInProgress
                            status.text = when (error) {
                                SpeechRecognizer.ERROR_AUDIO -> "Ошибка аудиозаписи."
                                SpeechRecognizer.ERROR_CLIENT -> "Служба распознавания остановила запрос."
                                SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Нет разрешения на микрофон."
                                SpeechRecognizer.ERROR_NETWORK,
                                SpeechRecognizer.ERROR_NETWORK_TIMEOUT ->
                                    "Системная служба распознавания не смогла выполнить запрос. Офлайн-режим не гарантируется."
                                SpeechRecognizer.ERROR_NO_MATCH -> "Речь не распознана. Попробуй ещё раз."
                                SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Служба распознавания уже занята."
                                SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "Речь не обнаружена."
                                else -> "Ошибка распознавания речи: " + error
                            }
                        }

                        override fun onResults(results: Bundle?) {
                            speechInputActive = false
                            voiceButton.text = "🎙"
                            voiceButton.isEnabled = !requestInProgress
                            val candidates = results?.getStringArrayList(
                                SpeechRecognizer.RESULTS_RECOGNITION
                            )
                            val recognized = candidates?.firstOrNull()?.trim().orEmpty()
                            if (recognized.isBlank()) {
                                status.text = "Не удалось распознать текст. Попробуй ещё раз."
                            } else {
                                input.setText(recognized)
                                input.setSelection(input.text.length)
                                status.text = "Текст распознан. Проверь его и нажми отправить."
                            }
                        }

                        override fun onPartialResults(partialResults: Bundle?) = Unit
                        override fun onEvent(eventType: Int, params: Bundle?) = Unit
                    })
                }
            } catch (error: Exception) {
                status.text = "Не удалось открыть системное распознавание: " +
                    (error.message ?: "ошибка службы")
                null
            }
        }
        val recognizer = speechRecognizer
        if (recognizer == null) return

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(
                RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                RecognizerIntent.LANGUAGE_MODEL_FREE_FORM
            )
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "ru-RU")
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, "ru-RU")
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
        }
        try {
            speechInputActive = true
            voiceButton.text = "■"
            voiceButton.isEnabled = true
            status.text = "Запрашиваю системное распознавание. Офлайн-режим запрошен, но зависит от службы Android."
            recognizer.startListening(intent)
        } catch (error: Exception) {
            speechInputActive = false
            voiceButton.text = "🎙"
            voiceButton.isEnabled = !requestInProgress
            status.text = "Не удалось начать распознавание: " +
                (error.message ?: "ошибка службы")
        }
    }

    @Deprecated("Deprecated in Android API; retained for compatibility with the current Activity base class.")
    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQUEST_RECORD_AUDIO) return
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            beginVoiceRecognition()
        } else {
            status.text = "Разрешение микрофона не выдано. Остальные функции Jarvis работают без него."
        }
    }

    private fun setControlsEnabled(enabled: Boolean) {
        input.isEnabled = enabled
        sendButton.isEnabled = enabled
        voiceButton.isEnabled = enabled && !speechInputActive
        speakButton.isEnabled = enabled && speechOutputReady && lastAssistantResponse.isNotBlank()
        settingsButton.isEnabled = enabled
        browserButton.isEnabled = enabled
        workspaceButton.isEnabled = enabled
        newChatButton.isEnabled = enabled
        sendButton.alpha = if (enabled) 1f else 0.55f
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

    override fun onPause() {
        if (speechInputActive) {
            try {
                speechRecognizer?.cancel()
            } catch (_: Exception) {
                // Ignore teardown races with the Android recognition service.
            }
            speechInputActive = false
            if (::voiceButton.isInitialized) voiceButton.text = "🎙"
        }
        try {
            textToSpeech?.stop()
        } catch (_: Exception) {
            // Ignore TTS shutdown races.
        }
        super.onPause()
    }

    override fun onDestroy() {
        speechInputActive = false
        try {
            speechRecognizer?.cancel()
            speechRecognizer?.destroy()
        } catch (_: Exception) {
            // The recognition service may already have disconnected.
        }
        speechRecognizer = null
        try {
            textToSpeech?.stop()
            textToSpeech?.shutdown()
        } catch (_: Exception) {
            // Ignore shutdown failures from a system TTS engine.
        }
        textToSpeech = null
        executor.shutdownNow()
        super.onDestroy()
    }

    private companion object {
        const val API_KEY_NAME = "provider.api_key.v1"
        const val REQUEST_RECORD_AUDIO = 4_137
    }
}

/**
 * A separate Android browser client. Search uses the shared Jarvis browser API;
 * full pages are rendered by Android WebView. No JavaScript bridge, file access,
 * content-provider access, mixed content, or untrusted TLS override is enabled.
 */
class BrowserActivity : Activity() {
    private lateinit var searchInput: EditText
    private lateinit var addressInput: EditText
    private lateinit var status: TextView
    private lateinit var searchResults: LinearLayout
    private lateinit var webView: android.webkit.WebView
    private lateinit var searchButton: Button

    private val preferences by lazy {
        getSharedPreferences("jarvis", MODE_PRIVATE)
    }
    private val secureStore by lazy {
        SecureStringStore(applicationContext)
    }
    private val executor = Executors.newSingleThreadExecutor()

    @Volatile
    private var searchInProgress = false

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        buildBrowserUi()
        state?.let {
            val savedUrl = it.getString("browser.url")
            if (!savedUrl.isNullOrBlank() && isAllowedBrowserUrl(savedUrl)) {
                openPage(savedUrl)
            }
        }
    }

    private fun buildBrowserUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(12, 10, 12, 10)
            setBackgroundColor(Color.rgb(13, 15, 21))
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        header.addView(
            Button(this).apply {
                text = "‹ Назад"
                setTextColor(Color.LTGRAY)
                background = rounded(Color.rgb(29, 33, 43), 15)
                setOnClickListener { finish() }
            },
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                44
            )
        )
        header.addView(
            TextView(this).apply {
                text = "JARVIS  /  BROWSER"
                textSize = 17f
                typeface = Typeface.DEFAULT_BOLD
                letterSpacing = 0.06f
                setTextColor(Color.WHITE)
                gravity = Gravity.CENTER_VERTICAL
                setPadding(12, 0, 0, 0)
            },
            LinearLayout.LayoutParams(0, 48, 1f)
        )
        root.addView(header)

        val searchRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 8, 0, 6)
        }
        searchInput = EditText(this).apply {
            hint = "Поиск в интернете"
            setSingleLine(true)
            textSize = 14f
            setTextColor(Color.WHITE)
            setHintTextColor(Color.rgb(125, 136, 155))
            setPadding(14, 8, 14, 8)
            background = rounded(Color.rgb(29, 33, 43), 18)
            setOnEditorActionListener { _, _, _ ->
                startSearch()
                true
            }
        }
        searchRow.addView(searchInput, LinearLayout.LayoutParams(0, 48, 1f))
        searchButton = Button(this).apply {
            text = "Найти"
            textSize = 12f
            setTextColor(Color.WHITE)
            background = rounded(Color.rgb(54, 105, 242), 18)
            setOnClickListener { startSearch() }
        }
        searchRow.addView(
            searchButton,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                48
            ).apply { leftMargin = 7 }
        )
        root.addView(searchRow)

        val addressRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        addressInput = EditText(this).apply {
            hint = "https://example.com"
            setSingleLine(true)
            textSize = 12.5f
            setTextColor(Color.WHITE)
            setHintTextColor(Color.rgb(125, 136, 155))
            setPadding(13, 7, 13, 7)
            background = rounded(Color.rgb(29, 33, 43), 16)
            setOnEditorActionListener { _, _, _ ->
                navigateToAddress()
                true
            }
        }
        addressRow.addView(addressInput, LinearLayout.LayoutParams(0, 44, 1f))
        val goButton = Button(this).apply {
            text = "Перейти"
            textSize = 11f
            setTextColor(Color.WHITE)
            background = rounded(Color.rgb(44, 73, 115), 16)
            setOnClickListener { navigateToAddress() }
        }
        addressRow.addView(
            goButton,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                44
            ).apply { leftMargin = 7 }
        )
        root.addView(addressRow)

        val navigation = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 4, 0, 4)
        }
        fun navigationButton(label: String, action: () -> Unit): Button {
            return Button(this).apply {
                text = label
                textSize = 11f
                setTextColor(Color.rgb(195, 207, 226))
                background = rounded(Color.rgb(29, 33, 43), 14)
                setOnClickListener { action() }
            }
        }
        navigation.addView(
            navigationButton("←", { if (webView.canGoBack()) webView.goBack() }),
            LinearLayout.LayoutParams(0, 40, 1f).apply { rightMargin = 4 }
        )
        navigation.addView(
            navigationButton("→", { if (webView.canGoForward()) webView.goForward() }),
            LinearLayout.LayoutParams(0, 40, 1f).apply { rightMargin = 4 }
        )
        navigation.addView(
            navigationButton("Обновить", { webView.reload() }),
            LinearLayout.LayoutParams(0, 40, 1.7f).apply { rightMargin = 4 }
        )
        navigation.addView(
            navigationButton("Внешний браузер", { openExternally() }),
            LinearLayout.LayoutParams(0, 40, 2.5f)
        )
        root.addView(navigation)

        status = TextView(this).apply {
            text = "Поиск требует настроенного веб-провайдера. Можно открыть HTTPS-адрес напрямую."
            textSize = 10.5f
            setTextColor(Color.rgb(157, 170, 194))
            setPadding(2, 4, 2, 6)
        }
        root.addView(status)

        val resultsScroll = ScrollView(this).apply {
            isFillViewport = false
            background = rounded(Color.rgb(20, 27, 40), 14)
        }
        searchResults = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(8, 5, 8, 5)
        }
        resultsScroll.addView(searchResults)
        root.addView(resultsScroll, LinearLayout.LayoutParams(-1, 118))

        webView = android.webkit.WebView(this)
        configureWebView()
        root.addView(
            webView,
            LinearLayout.LayoutParams(-1, 0, 1f).apply { topMargin = 8 }
        )
        setContentView(root)
    }

    private fun configureWebView() {
        webView.settings.apply {
            javaScriptEnabled = true
            javaScriptCanOpenWindowsAutomatically = false
            domStorageEnabled = true
            databaseEnabled = false
            allowFileAccess = false
            allowContentAccess = false
            allowFileAccessFromFileURLs = false
            allowUniversalAccessFromFileURLs = false
            mixedContentMode = android.webkit.WebSettings.MIXED_CONTENT_NEVER_ALLOW
            safeBrowsingEnabled = true
            setSupportMultipleWindows(false)
            setSupportZoom(true)
            builtInZoomControls = true
            displayZoomControls = false
            defaultTextEncodingName = "UTF-8"
        }
        android.webkit.CookieManager.getInstance()
            .setAcceptThirdPartyCookies(webView, false)

        webView.webViewClient = object : android.webkit.WebViewClient() {
            override fun shouldOverrideUrlLoading(
                view: android.webkit.WebView,
                request: android.webkit.WebResourceRequest
            ): Boolean {
                val target = request.url.toString()
                if (isAllowedBrowserUrl(target)) {
                    return false
                }
                status.text = "Переход заблокирован: разрешены только HTTPS-страницы."
                return true
            }

            override fun onPageStarted(
                view: android.webkit.WebView,
                url: String,
                favicon: android.graphics.Bitmap?
            ) {
                if (isAllowedBrowserUrl(url)) {
                    addressInput.setText(url)
                }
                status.text = "Загружается страница…"
            }

            override fun onPageFinished(view: android.webkit.WebView, url: String) {
                val title = view.title?.takeIf { it.isNotBlank() } ?: url
                status.text = "Открыто: " + title.take(160)
                addressInput.setText(url)
            }

            override fun onReceivedError(
                view: android.webkit.WebView,
                request: android.webkit.WebResourceRequest,
                error: android.webkit.WebResourceError
            ) {
                if (request.isForMainFrame) {
                    status.text = "Не удалось загрузить страницу: " +
                        error.description.toString().take(180)
                }
            }

            override fun onReceivedSslError(
                view: android.webkit.WebView,
                handler: android.webkit.SslErrorHandler,
                error: android.net.http.SslError
            ) {
                handler.cancel()
                status.text = "TLS-сертификат сайта не прошёл проверку. Переход отменён."
            }
        }
        webView.webChromeClient = android.webkit.WebChromeClient()
        webView.setDownloadListener { _, _, _, _, _ ->
            status.text = "Загрузка файлов в этой версии браузера отключена."
        }
    }

    private fun isAllowedBrowserUrl(value: String): Boolean {
        return try {
            val uri = URI(value.trim())
            val host = uri.host?.lowercase()?.trimEnd('.') ?: return false
            val isIpLiteral = host.matches(Regex("""[0-9]{1,3}([.][0-9]{1,3}){3}""")) ||
                host.contains(':')
            val isLocalName = host == "localhost" ||
                host.endsWith(".localhost") ||
                host.endsWith(".local") ||
                host.endsWith(".internal") ||
                host.endsWith(".lan")
            uri.scheme.equals("https", ignoreCase = true) &&
                !isIpLiteral &&
                !isLocalName &&
                uri.userInfo == null &&
                (uri.port == -1 || uri.port == 443)
        } catch (_: Exception) {
            false
        }
    }

    private fun navigateToAddress() {
        var value = addressInput.text.toString().trim()
        if (value.isBlank()) return
        if (!value.contains("://")) {
            value = "https://" + value
        }
        openPage(value)
    }

    private fun openPage(value: String) {
        if (!isAllowedBrowserUrl(value)) {
            status.text = "Адрес отклонён. Нужен корректный публичный HTTPS URL."
            return
        }
        addressInput.setText(value)
        webView.loadUrl(value)
    }

    private fun openExternally() {
        val value = addressInput.text.toString().trim()
        if (!isAllowedBrowserUrl(value)) {
            status.text = "Сначала открой корректную HTTPS-страницу."
            return
        }
        try {
            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(value)))
        } catch (_: Exception) {
            status.text = "Не удалось открыть внешний браузер."
        }
    }

    private fun startSearch() {
        if (searchInProgress) return
        val query = searchInput.text.toString().trim()
        if (query.isBlank()) {
            status.text = "Введи поисковый запрос."
            return
        }
        searchInProgress = true
        searchButton.isEnabled = false
        status.text = "Jarvis ищет по подключённым источникам…"

        executor.execute {
            val result = try {
                Result.success(postBrowserApi(
                    "/api/v1/browser/search",
                    JSONObject().put("query", query).put("limit", 8)
                ))
            } catch (error: Exception) {
                Result.failure<JSONObject>(error)
            }
            runOnUiThread {
                searchInProgress = false
                searchButton.isEnabled = true
                result.onSuccess { payload ->
                    renderSearchResults(payload)
                }.onFailure { error ->
                    status.text = error.message?.take(350)
                        ?: "Поиск не выполнился. Проверь подключение к API."
                }
            }
        }
    }

    private fun renderSearchResults(payload: JSONObject) {
        searchResults.removeAllViews()
        val results = payload.optJSONArray("results") ?: JSONArray()
        val providers = payload.optJSONArray("providers") ?: JSONArray()
        for (index in 0 until results.length()) {
            val item = results.optJSONObject(index) ?: continue
            val title = item.optString("title").ifBlank { "Результат без заголовка" }
            val url = item.optString("url")
            if (!isAllowedBrowserUrl(url)) continue
            val provider = item.optString("provider", "Источник")
            val date = item.optString("published_at").ifBlank {
                item.optString("revised_at").ifBlank { "дата не указана" }
            }
            val snippet = item.optString("snippet")
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(10, 8, 10, 8)
                background = rounded(Color.rgb(29, 39, 57), 12)
                isClickable = true
                isFocusable = true
                setOnClickListener { openPage(url) }
            }
            card.addView(TextView(this).apply {
                text = title
                textSize = 12.5f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(Color.rgb(145, 184, 255))
            })
            card.addView(TextView(this).apply {
                text = provider + " · " + date + "\n" + snippet.take(230)
                textSize = 10.5f
                setTextColor(Color.rgb(200, 210, 226))
                setPadding(0, 3, 0, 0)
            })
            searchResults.addView(
                card,
                LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = 6 }
            )
        }

        val errors = payload.optJSONObject("provider_errors")
        val providerNames = (0 until providers.length())
            .mapNotNull { index -> providers.optString(index).takeIf { value -> value.isNotBlank() } }
            .joinToString()
        status.text = buildString {
            append("Результатов: ")
            append(searchResults.childCount)
            append(" · источники: ")
            append(providerNames.ifBlank { "не указаны" })
            if (errors != null && errors.length() > 0) {
                append(" · часть источников не ответила")
            }
            if (searchResults.childCount == 0) {
                append(" · результатов нет")
            }
        }
    }

    private fun postBrowserApi(path: String, payload: JSONObject): JSONObject {
        val configuredEndpoint = preferences.getString("endpoint", "").orEmpty().trim()
        OpenAiCompatibleEngine.validateEndpoint(configuredEndpoint)
        val endpointUri = URI(configuredEndpoint)
        val origin = URI(
            endpointUri.scheme,
            null,
            endpointUri.host,
            endpointUri.port,
            null,
            null,
            null
        ).toASCIIString().trimEnd('/')
        val connection = (URL(origin + path).openConnection() as HttpURLConnection)
        try {
            connection.requestMethod = "POST"
            connection.connectTimeout = 12_000
            connection.readTimeout = 20_000
            connection.doOutput = true
            connection.useCaches = false
            connection.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            connection.setRequestProperty("Accept", "application/json")
            val apiKey = secureStore.get("provider.api_key.v1").orEmpty()
            if (apiKey.isNotBlank()) {
                connection.setRequestProperty("Authorization", "Bearer " + apiKey)
            }
            connection.outputStream.use { output ->
                output.write(payload.toString().toByteArray(StandardCharsets.UTF_8))
            }

            val responseCode = connection.responseCode
            val stream = if (responseCode in 200..299) {
                connection.inputStream
            } else {
                connection.errorStream
            }
            val body = stream?.bufferedReader(StandardCharsets.UTF_8)
                ?.use { it.readText().take(2_000_001) }
                .orEmpty()
            if (body.length > 2_000_000) {
                throw IllegalStateException("Ответ браузерного API слишком большой.")
            }
            if (responseCode !in 200..299) {
                val message = try {
                    JSONObject(body).optJSONObject("error")
                        ?.optString("message")
                        ?.takeIf { it.isNotBlank() }
                } catch (_: Exception) {
                    null
                }
                throw IllegalStateException(
                    message ?: "Браузерный API вернул HTTP " + responseCode
                )
            }
            return JSONObject(body)
        } finally {
            connection.disconnect()
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        if (::webView.isInitialized) {
            outState.putString("browser.url", webView.url)
        }
        super.onSaveInstanceState(outState)
    }

    @Suppress("DEPRECATION")
    override fun onBackPressed() {
        if (::webView.isInitialized && webView.canGoBack()) {
            webView.goBack()
        } else {
            super.onBackPressed()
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
        if (::webView.isInitialized) {
            webView.stopLoading()
            webView.webChromeClient = null
            webView.webViewClient = android.webkit.WebViewClient()
            (webView.parent as? android.view.ViewGroup)?.removeView(webView)
            webView.destroy()
        }
        executor.shutdownNow()
        super.onDestroy()
    }
}


/**
 * Android workspace backed by the same authenticated Jarvis API as Windows.
 * Persistent/destructive actions are confirmed in the UI. Applying a coding
 * patch requires both successful review and a second explicit confirmation.
 */
class WorkspaceActivity : Activity() {
    private val preferences by lazy { getSharedPreferences("jarvis", MODE_PRIVATE) }
    private val secureStore by lazy { SecureStringStore(applicationContext) }
    private val executor = Executors.newSingleThreadExecutor()

    @Volatile private var requestInProgress = false

    private lateinit var status: TextView
    private lateinit var capabilitiesOutput: TextView
    private lateinit var memoryContentInput: EditText
    private lateinit var memoryCategoryInput: EditText
    private lateinit var memoryQueryInput: EditText
    private lateinit var memoryList: LinearLayout
    private lateinit var libraryTitleInput: EditText
    private lateinit var libraryContentInput: EditText
    private lateinit var libraryRightsInput: EditText
    private lateinit var libraryQueryInput: EditText
    private lateinit var libraryList: LinearLayout
    private lateinit var projectPathInput: EditText
    private lateinit var projectOutput: TextView
    private lateinit var filePathInput: EditText
    private lateinit var fileContentInput: EditText
    private lateinit var fileOutput: TextView
    private lateinit var fileDiffOutput: TextView
    private var pendingWorkspaceWrite: JSONObject? = null
    private lateinit var codingTaskInput: EditText
    private lateinit var codingOutput: TextView
    private lateinit var commandNameInput: EditText
    private lateinit var commandDescriptionInput: EditText
    private lateinit var commandExamplesInput: EditText
    private lateinit var commandInstructionsInput: EditText
    private lateinit var commandMatchInput: EditText
    private lateinit var commandMatchOutput: TextView
    private lateinit var commandList: LinearLayout
    private var selectedCommandId: String? = null
    private var selectedCommandEnabled = true

    private var codingSessionId: String? = null
    private var codingReviewPassed = false

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        buildWorkspaceUi()
    }

    private fun buildWorkspaceUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(14, 10, 14, 12)
            setBackgroundColor(Color.rgb(13, 15, 21))
        }
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        header.addView(
            Button(this).apply {
                text = "‹ Назад"
                textSize = 11f
                setTextColor(Color.LTGRAY)
                background = rounded(Color.rgb(29, 33, 43), 15)
                setOnClickListener { finish() }
            },
            LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, 44)
        )
        header.addView(
            TextView(this).apply {
                text = "JARVIS  /  WORKSPACE"
                textSize = 16f
                typeface = Typeface.DEFAULT_BOLD
                letterSpacing = 0.045f
                setTextColor(Color.WHITE)
                setPadding(12, 0, 0, 0)
            },
            LinearLayout.LayoutParams(0, 48, 1f)
        )
        root.addView(header)

        status = TextView(this).apply {
            text = "Панели используют подключённый Jarvis API. Локальные данные остаются на сервере."
            textSize = 10.5f
            setTextColor(Color.rgb(157, 170, 194))
            setPadding(2, 6, 2, 8)
        }
        root.addView(status)

        val scroll = ScrollView(this).apply { isFillViewport = false }
        val content = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        scroll.addView(content)
        root.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        setContentView(root)

        buildCapabilitiesSection(content)
        buildMemorySection(content)
        buildLibrarySection(content)
        buildProjectSection(content)
        buildCodingSection(content)
        buildCommandsSection(content)
        buildCommandsSection(content)
    }

    private fun section(parent: LinearLayout, title: String, description: String): LinearLayout {
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(14, 13, 14, 14)
            background = rounded(Color.rgb(20, 27, 40), 16)
        }
        parent.addView(card, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = 10 })
        card.addView(TextView(this).apply {
            text = title
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Color.WHITE)
        })
        card.addView(TextView(this).apply {
            text = description
            textSize = 10.5f
            setTextColor(Color.rgb(151, 164, 186))
            setPadding(0, 4, 0, 9)
        })
        return card
    }

    private fun addInput(
        parent: LinearLayout,
        hint: String,
        multiline: Boolean = false,
        defaultText: String = ""
    ): EditText {
        val field = EditText(this).apply {
            this.hint = hint
            setText(defaultText)
            textSize = 13f
            setTextColor(Color.WHITE)
            setHintTextColor(Color.rgb(120, 132, 151))
            setPadding(12, 9, 12, 9)
            background = rounded(Color.rgb(29, 33, 43), 13)
            if (multiline) {
                minLines = 3
                maxLines = 7
                gravity = Gravity.TOP or Gravity.START
                inputType = android.text.InputType.TYPE_CLASS_TEXT or
                    android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE or
                    android.text.InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            } else {
                setSingleLine(true)
            }
        }
        parent.addView(
            field,
            LinearLayout.LayoutParams(-1, if (multiline) -2 else 46).apply { bottomMargin = 7 }
        )
        return field
    }

    private fun addAction(
        parent: LinearLayout,
        label: String,
        primary: Boolean = false,
        action: () -> Unit
    ) {
        parent.addView(
            Button(this).apply {
                text = label
                textSize = 11.5f
                setTextColor(if (primary) Color.WHITE else Color.rgb(205, 217, 238))
                background = rounded(
                    if (primary) Color.rgb(54, 105, 242) else Color.rgb(37, 48, 66),
                    14
                )
                setOnClickListener { action() }
            },
            LinearLayout.LayoutParams(-1, 44).apply { bottomMargin = 6 }
        )
    }

    private fun addOutput(parent: LinearLayout, initial: String): TextView {
        val view = TextView(this).apply {
            text = initial
            textSize = 10.5f
            setTextColor(Color.rgb(193, 205, 224))
            setPadding(10, 9, 10, 9)
            background = rounded(Color.rgb(12, 18, 28), 12)
        }
        parent.addView(view, LinearLayout.LayoutParams(-1, -2).apply { topMargin = 3 })
        return view
    }


    private fun checkApiHealth() {
        if (requestInProgress) {
            status.text = "Дождись завершения предыдущего запроса."
            return
        }
        requestInProgress = true
        status.text = "Проверка соединения с Jarvis API…"
        executor.execute {
            var health: JSONObject? = null
            var failure: String? = null
            try {
                val configuredEndpoint = preferences.getString("endpoint", "").orEmpty().trim()
                OpenAiCompatibleEngine.validateEndpoint(configuredEndpoint)
                val endpointUri = URI(configuredEndpoint)
                val origin = URI(
                    endpointUri.scheme,
                    null,
                    endpointUri.host,
                    endpointUri.port,
                    null,
                    null,
                    null
                ).toASCIIString().trimEnd('/')
                val connection = (URL(origin + "/api/v1/health").openConnection() as HttpURLConnection)
                try {
                    connection.requestMethod = "GET"
                    connection.connectTimeout = 10_000
                    connection.readTimeout = 15_000
                    connection.useCaches = false
                    connection.setRequestProperty("Accept", "application/json")
                    val apiKey = secureStore.get("provider.api_key.v1").orEmpty()
                    if (apiKey.isNotBlank()) {
                        connection.setRequestProperty("Authorization", "Bearer " + apiKey)
                    }
                    val code = connection.responseCode
                    val stream = if (code in 200..299) connection.inputStream else connection.errorStream
                    val body = stream?.bufferedReader(StandardCharsets.UTF_8)
                        ?.use { it.readText().take(200_001) }
                        .orEmpty()
                    if (body.length > 200_000) {
                        throw IllegalStateException("Ответ health API слишком большой.")
                    }
                    if (code !in 200..299) {
                        val message = try {
                            JSONObject(body).optJSONObject("error")
                                ?.optString("message")
                                ?.takeIf { it.isNotBlank() }
                        } catch (_: Exception) {
                            null
                        }
                        throw IllegalStateException(message ?: "Jarvis API вернул HTTP " + code)
                    }
                    health = JSONObject(body)
                } finally {
                    connection.disconnect()
                }
            } catch (error: Exception) {
                failure = error.message ?: "Не удалось проверить соединение."
            }
            runOnUiThread {
                requestInProgress = false
                val result = health
                if (result == null) {
                    status.text = "API недоступен: " + (failure ?: "неизвестная ошибка").take(260)
                    capabilitiesOutput.text = status.text
                } else {
                    val providers = result.optJSONArray("web_research_providers") ?: JSONArray()
                    val providerNames = (0 until providers.length())
                        .mapNotNull { index -> providers.optString(index).takeIf { it.isNotBlank() } }
                        .joinToString()
                    val report = buildString {
                        append("Подключено к Jarvis API\n")
                        append("Модель: " + result.optString("model", "не указана") + "\n")
                        append("Устройство: " + result.optString("device", "не указано") + "\n")
                        append("Память: " + if (result.optBoolean("persistent_memory_enabled")) "доступна" else "не подключена")
                        append("\nБиблиотека: " + if (result.optBoolean("document_library_enabled")) "доступна" else "не подключена")
                        append("\nWorkspace: " + if (result.optBoolean("workspace_enabled")) "доступен" else "не подключён")
                        append("\nПоиск: " + if (result.optBoolean("web_research_enabled")) providerNames.ifBlank { "включён" } else "выключен")
                    }
                    status.text = "Jarvis API подключён"
                    capabilitiesOutput.text = report
                }
            }
        }
    }

    private fun buildCapabilitiesSection(parent: LinearLayout) {
        val card = section(
            parent,
            "Возможности Jarvis",
            "Реестр показывает только подключённые серверные функции, а не планы на будущее."
        )
        capabilitiesOutput = addOutput(card, "Каталог ещё не загружен.")
        addAction(card, "Проверить соединение с Jarvis API") { checkApiHealth() }
        addAction(card, "Обновить список возможностей", primary = true) {
            runApi(
                "Загрузка каталога",
                "/api/v1/capabilities/list",
                JSONObject(),
                capabilitiesOutput
            ) { payload ->
                val entries = payload.optJSONArray("capabilities") ?: JSONArray()
                val available = payload.optInt("available_count", 0)
                val total = payload.optInt("total", entries.length())
                val lines = mutableListOf(
                    "Доступно: " + available + " из " + total,
                    "Не подключено: " + payload.optInt(
                        "unavailable_count",
                        maxOf(0, total - available)
                    ),
                    ""
                )
                for (index in 0 until entries.length()) {
                    val item = entries.optJSONObject(index) ?: continue
                    val mark = if (item.optBoolean("available")) "●" else "○"
                    lines += mark + " " + item.optString(
                        "name",
                        item.optString("capability_id")
                    )
                    lines += "  " + item.optString("description")
                    lines += "  " + item.optString("endpoint")
                }
                capabilitiesOutput.text = lines.joinToString("\n").take(18_000)
            }
        }
    }

    private fun buildMemorySection(parent: LinearLayout) {
        val card = section(
            parent,
            "Долговременная память",
            "Записи хранятся отдельно от весов модели. Сохранение и удаление требуют подтверждения."
        )
        memoryContentInput = addInput(card, "Что Jarvis должен запомнить?", multiline = true)
        memoryCategoryInput = addInput(card, "Категория: preferences, project, general…", defaultText = "general")
        addAction(card, "Сохранить в память", primary = true) { saveMemory() }

        memoryQueryInput = addInput(card, "Найти запись в памяти")
        addAction(card, "Поиск по памяти") { recallMemory() }
        addAction(card, "Показать все записи") { loadMemory() }
        memoryList = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        card.addView(memoryList)
    }

    private fun saveMemory() {
        val value = memoryContentInput.text.toString().trim()
        val category = memoryCategoryInput.text.toString().trim().ifBlank { "general" }
        if (value.isBlank()) {
            status.text = "Сначала введи текст записи."
            return
        }
        confirm(
            "Сохранить запись?",
            "Текст будет записан в локальную базу памяти Jarvis. Он не будет автоматически добавлен в обучение."
        ) {
            runApi(
                "Сохранение памяти",
                "/api/v1/memory/remember",
                JSONObject()
                    .put("content", value)
                    .put("category", category)
                    .put("confirmed", true),
                null
            ) {
                memoryContentInput.text.clear()
                loadMemory()
            }
        }
    }

    private fun loadMemory() {
        runApi(
            "Загрузка памяти",
            "/api/v1/memory/list",
            JSONObject().put("limit", 100),
            null
        ) { payload ->
            renderMemory(payload.optJSONArray("entries") ?: JSONArray())
        }
    }

    private fun recallMemory() {
        val query = memoryQueryInput.text.toString().trim()
        if (query.isBlank()) {
            loadMemory()
            return
        }
        runApi(
            "Поиск памяти",
            "/api/v1/memory/recall",
            JSONObject().put("query", query).put("limit", 20),
            null
        ) { payload ->
            renderMemory(payload.optJSONArray("entries") ?: JSONArray())
        }
    }

    private fun renderMemory(entries: JSONArray) {
        memoryList.removeAllViews()
        if (entries.length() == 0) {
            memoryList.addView(TextView(this).apply {
                text = "Записей не найдено."
                setTextColor(Color.rgb(151, 164, 186))
                textSize = 11f
            })
            return
        }
        for (index in 0 until entries.length()) {
            val item = entries.optJSONObject(index) ?: continue
            val id = item.optString("id")
            val card = recordCard(
                "[" + item.optString("category", "general") + "] " +
                    item.optString("content").take(1_200)
            )
            addAction(card, "Удалить запись") {
                confirm(
                    "Удалить запись памяти?",
                    "Запись будет удалена из локальной базы Jarvis. Это действие нельзя отменить."
                ) {
                    runApi(
                        "Удаление памяти",
                        "/api/v1/memory/forget",
                        JSONObject().put("memory_id", id),
                        null
                    ) { loadMemory() }
                }
            }
            memoryList.addView(card, LinearLayout.LayoutParams(-1, -2).apply { topMargin = 6 })
        }
    }

    private fun buildLibrarySection(parent: LinearLayout) {
        val card = section(
            parent,
            "Локальная библиотека документов",
            "Документы не становятся частью обучения. Добавление разрешает локальный поиск по их содержимому."
        )
        libraryTitleInput = addInput(card, "Название документа")
        libraryRightsInput = addInput(
            card,
            "Основание прав: например, собственный текст пользователя",
            defaultText = "user-provided content"
        )
        libraryContentInput = addInput(card, "Текст документа", multiline = true)
        addAction(card, "Добавить документ", primary = true) { addLibraryDocument() }
        libraryQueryInput = addInput(card, "Поисковый запрос по документам")
        addAction(card, "Поиск по библиотеке") { searchLibrary() }
        addAction(card, "Показать все документы") { loadLibrary() }
        libraryList = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        card.addView(libraryList)
    }

    private fun addLibraryDocument() {
        val title = libraryTitleInput.text.toString().trim()
        val text = libraryContentInput.text.toString().trim()
        val rights = libraryRightsInput.text.toString().trim()
        if (title.isBlank() || text.isBlank() || rights.isBlank()) {
            status.text = "Для документа нужны название, текст и основание прав."
            return
        }
        confirm(
            "Добавить документ и разрешить поиск?",
            "Jarvis сохранит текст в локальной библиотеке и включит его в поиск. Проверь, что у тебя есть право использовать этот материал."
        ) {
            runApi(
                "Добавление документа",
                "/api/v1/library/add",
                JSONObject()
                    .put("title", title)
                    .put("content", text)
                    .put("rights_basis", rights)
                    .put("source_ref", "android-user:" + System.currentTimeMillis())
                    .put("approved_for_retrieval", true),
                null
            ) {
                libraryTitleInput.text.clear()
                libraryContentInput.text.clear()
                loadLibrary()
            }
        }
    }

    private fun loadLibrary() {
        runApi(
            "Загрузка библиотеки",
            "/api/v1/library/list",
            JSONObject().put("limit", 100),
            null
        ) { payload ->
            renderLibrary(payload.optJSONArray("documents") ?: JSONArray())
        }
    }

    private fun searchLibrary() {
        val query = libraryQueryInput.text.toString().trim()
        if (query.isBlank()) {
            loadLibrary()
            return
        }
        runApi(
            "Поиск по библиотеке",
            "/api/v1/library/search",
            JSONObject().put("query", query).put("limit", 30),
            null
        ) { payload ->
            renderLibrary(payload.optJSONArray("results") ?: JSONArray())
        }
    }

    private fun renderLibrary(entries: JSONArray) {
        libraryList.removeAllViews()
        if (entries.length() == 0) {
            libraryList.addView(TextView(this).apply {
                text = "Документы не найдены."
                setTextColor(Color.rgb(151, 164, 186))
                textSize = 11f
            })
            return
        }
        for (index in 0 until entries.length()) {
            val item = entries.optJSONObject(index) ?: continue
            val id = item.optString("id")
            val documentContent = item.optString("content")
            val snippet = item.optString("snippet")
            val displayed = if (documentContent.isNotBlank()) documentContent else snippet
            val card = recordCard(
                item.optString("title", "Документ") + "\n" + displayed.take(900)
            )
            addAction(card, "Удалить документ") {
                confirm(
                    "Удалить документ?",
                    "Документ будет удалён из локальной библиотеки и перестанет участвовать в поиске."
                ) {
                    runApi(
                        "Удаление документа",
                        "/api/v1/library/delete",
                        JSONObject().put("document_id", id),
                        null
                    ) { loadLibrary() }
                }
            }
            libraryList.addView(card, LinearLayout.LayoutParams(-1, -2).apply { topMargin = 6 })
        }
    }

    private fun buildProjectSection(parent: LinearLayout) {
        val card = section(
            parent,
            "Проекты и файлы",
            "Анализ проекта и чтение файлов выполняются без запуска кода. Запуск тестов доступен только в Windows workspace."
        )
        projectPathInput = addInput(
            card,
            "Папка проекта внутри JarvisWorkspace (пусто — корень)",
            defaultText = ""
        )
        projectOutput = addOutput(card, "Отчёт проекта появится здесь.")
        addAction(card, "Анализировать структуру проекта", primary = true) {
            runApi(
                "Анализ проекта",
                "/api/v1/workspace/inspect",
                JSONObject()
                    .put("relative_dir", projectPathInput.text.toString().trim())
                    .put("probe_toolchains", false),
                projectOutput
            ) { payload ->
                val projects = payload.optJSONArray("projects") ?: JSONArray()
                val lines = mutableListOf(
                    "Просмотрено файлов: " + payload.optInt("scanned_files"),
                    "Код проекта запускался: " + payload.optBoolean("executed_project_code"),
                    ""
                )
                for (index in 0 until projects.length()) {
                    val item = projects.optJSONObject(index) ?: continue
                    lines += item.optString("language") + " · " + item.optString("root")
                    val details = item.optJSONObject("details")
                    if (details != null) {
                        val packageName = details.optString("package_name")
                        val framework = details.optString("targetFramework")
                        if (packageName.isNotBlank()) lines += "  Пакет: " + packageName
                        if (framework.isNotBlank()) lines += "  Framework: " + framework
                    }
                }
                projectOutput.text = lines.joinToString("\n").take(10_000)
            }
        }
        addAction(card, "Список файлов рабочей папки") {
            runApi(
                "Список файлов",
                "/api/v1/workspace/list",
                JSONObject()
                    .put("relative_dir", projectPathInput.text.toString().trim())
                    .put("limit", 100),
                projectOutput
            ) { payload ->
                val files = payload.optJSONArray("files") ?: JSONArray()
                projectOutput.text = buildString {
                    append("Файлов: " + files.length() + "\n\n")
                    for (index in 0 until files.length()) {
                        val item = files.optJSONObject(index) ?: continue
                        append(item.optString("path"))
                        append("\n")
                    }
                }.take(12_000)
            }
        }

        filePathInput = addInput(card, "Путь к файлу внутри рабочей папки")
        fileOutput = addOutput(card, "Файл ещё не загружен.")
        fileContentInput = addInput(card, "Содержимое файла для просмотра/редактирования", multiline = true)
        fileDiffOutput = addOutput(card, "Предпросмотр изменений появится здесь.")
        addAction(card, "Прочитать файл (без изменения)") {
            val relativePath = filePathInput.text.toString().trim()
            if (relativePath.isBlank()) {
                status.text = "Укажи относительный путь к файлу."
                return@addAction
            }
            pendingWorkspaceWrite = null
            runApi(
                "Чтение файла",
                "/api/v1/workspace/read",
                JSONObject().put("path", relativePath),
                fileOutput
            ) { payload ->
                fileContentInput.setText(payload.optString("content"))
                val hash = payload.optString("sha256")
                fileOutput.text = "Файл загружен без изменений.\nSHA-256: " + hash
                fileDiffOutput.text = "Внеси изменения и запусти предпросмотр."
            }
        }
        addAction(card, "Предпросмотр изменений", primary = true) {
            previewWorkspaceWrite()
        }
        addAction(card, "Подтвердить и записать файл") {
            applyWorkspaceWrite()
        }
    }


    private fun previewWorkspaceWrite() {
        val relativePath = filePathInput.text.toString().trim()
        val content = fileContentInput.text.toString()
        if (relativePath.isBlank()) {
            status.text = "Укажи относительный путь к файлу."
            return
        }
        pendingWorkspaceWrite = null
        runApi(
            "Предпросмотр файла",
            "/api/v1/workspace/preview-write",
            JSONObject()
                .put("path", relativePath)
                .put("content", content),
            fileDiffOutput
        ) { preview ->
            val exists = preview.optBoolean("exists", false)
            val changed = preview.optBoolean("changed", false)
            val currentHash = preview.optString("current_sha256")
                .takeIf { it.isNotBlank() && it != "null" }
            val proposedHash = preview.optString("proposed_sha256")
            val diff = preview.optString("diff")
            if (!changed) {
                pendingWorkspaceWrite = null
                fileDiffOutput.text = "Изменений нет. Запись не требуется."
                status.text = "Файл не изменён"
                return@runApi
            }
            pendingWorkspaceWrite = JSONObject()
                .put("path", relativePath)
                .put("content", content)
                .put("exists", exists)
                .put("current_sha256", currentHash ?: JSONObject.NULL)
                .put("proposed_sha256", proposedHash)
                .put("diff", diff)
            fileDiffOutput.text = buildString {
                append(if (exists) "ФАЙЛ БУДЕТ ИЗМЕНЁН\n" else "БУДЕТ СОЗДАН НОВЫЙ ФАЙЛ\n")
                append("Путь: " + relativePath + "\n")
                append("Текущий SHA-256: " + (currentHash ?: "файл ещё не существует") + "\n")
                append("Новый SHA-256: " + proposedHash + "\n\n")
                append(diff.ifBlank { "(diff пуст)" })
                append("\n\nЭто только предпросмотр. Файл пока не записан.")
            }.take(12_000)
            status.text = "Предпросмотр готов. Проверь diff перед записью."
        }
    }

    private fun applyWorkspaceWrite() {
        val preview = pendingWorkspaceWrite
        if (preview == null) {
            status.text = "Сначала создай предпросмотр изменений."
            return
        }
        val relativePath = filePathInput.text.toString().trim()
        val content = fileContentInput.text.toString()
        if (relativePath != preview.optString("path") ||
            content != preview.optString("content")
        ) {
            pendingWorkspaceWrite = null
            status.text = "Содержимое изменилось после предпросмотра. Создай новый diff."
            return
        }
        val diff = preview.optString("diff")
        val exists = preview.optBoolean("exists", false)
        val currentHash = preview.optString("current_sha256")
            .takeIf { it.isNotBlank() && it != "null" }

        confirm(
            "Записать изменения в файл?",
            "Проверь diff ещё раз. Jarvis запишет только показанное содержимое в пределах рабочей папки. При конфликте SHA-256 сервер отклонит перезапись.\n\n" +
                diff.take(3_500)
        ) {
            val request = JSONObject()
                .put("path", relativePath)
                .put("content", content)
                .put("confirmed", true)
            if (exists && currentHash != null) {
                request.put("expected_sha256", currentHash)
            }
            runApi(
                "Запись файла после подтверждения",
                "/api/v1/workspace/write",
                request,
                fileOutput
            ) { result ->
                pendingWorkspaceWrite = null
                fileOutput.text = if (result.optBoolean("written")) {
                    "Файл записан.\nSHA-256: " + result.optString("sha256")
                } else {
                    "Файл не изменён: " + result.optString("reason", "unchanged")
                }
                fileDiffOutput.text = "Предпросмотр использован. Для следующего изменения создай новый diff."
                status.text = "Изменения подтверждены и отправлены на запись."
            }
        }
    }

    private fun buildCodingSection(parent: LinearLayout) {
        val card = section(
            parent,
            "Coding Agent",
            "План → предложение патча → ревью → применение после отдельного подтверждения. Самовольного изменения файлов нет."
        )
        codingTaskInput = addInput(card, "Опиши задачу для локального coding-agent", multiline = true)
        codingOutput = addOutput(card, "Результаты coding-agent появятся здесь.")
        addAction(card, "1. Составить план", primary = true) {
            val task = codingTaskInput.text.toString().trim()
            if (task.isBlank()) {
                status.text = "Сначала опиши задачу."
                return@addAction
            }
            codingSessionId = null
            codingReviewPassed = false
            runApi(
                "Планирование задачи",
                "/api/v1/coding/plan",
                JSONObject().put("task", task),
                codingOutput
            ) { payload ->
                codingSessionId = payload.optString("session_id").takeIf { it.isNotBlank() }
                codingOutput.text = pretty(payload)
                status.text = if (codingSessionId == null) {
                    "План не вернул идентификатор сессии."
                } else {
                    "План создан. Файлы ещё не менялись."
                }
            }
        }
        addAction(card, "2. Предложить патч") {
            withCodingSession { session ->
                codingReviewPassed = false
                runApi(
                    "Предложение патча",
                    "/api/v1/coding/propose",
                    JSONObject().put("session_id", session),
                    codingOutput
                ) { payload -> codingOutput.text = pretty(payload) }
            }
        }
        addAction(card, "3. Проверить патч") {
            withCodingSession { session ->
                runApi(
                    "Ревью патча",
                    "/api/v1/coding/review",
                    JSONObject().put("session_id", session),
                    codingOutput
                ) { payload ->
                    codingReviewPassed = payload.optBoolean("apply_allowed", false)
                    codingOutput.text = pretty(payload)
                    status.text = if (codingReviewPassed) {
                        "Ревью пройдено. Применение всё равно потребует подтверждения."
                    } else {
                        "Ревью не разрешило применение. Файлы не изменены."
                    }
                }
            }
        }
        addAction(card, "4. Применить после подтверждения", primary = true) {
            withCodingSession { session ->
                if (!codingReviewPassed) {
                    status.text = "Сначала нужен успешный этап ревью."
                    return@withCodingSession
                }
                confirm(
                    "Применить изменения к файлам?",
                    "Jarvis запишет только проверенный патч в выделенную рабочую папку. Убедись, что содержимое и список файлов в ревью тебя устраивают."
                ) {
                    runApi(
                        "Применение патча",
                        "/api/v1/coding/apply",
                        JSONObject()
                            .put("session_id", session)
                            .put("confirmed", true),
                        codingOutput
                    ) { payload ->
                        codingReviewPassed = false
                        codingOutput.text = pretty(payload)
                    }
                }
            }
        }
    }

    private fun withCodingSession(action: (String) -> Unit) {
        val session = codingSessionId
        if (session.isNullOrBlank()) {
            status.text = "Сначала создай план задачи."
            return
        }
        action(session)
    }


    private fun buildCommandsSection(parent: LinearLayout) {
        val card = section(
            parent,
            "Мои команды",
            "Создавай собственные текстовые рецепты для Jarvis. Они помогают выбрать сценарий по смыслу, но не запускают произвольные команды Windows или Android."
        )
        commandNameInput = addInput(card, "Название команды")
        commandDescriptionInput = addInput(card, "Краткое описание")
        commandExamplesInput = addInput(
            card,
            "Фразы вызова, каждая с новой строки (от 1 до 8)",
            multiline = true
        )
        commandInstructionsInput = addInput(
            card,
            "Что Jarvis должен учитывать или сделать",
            multiline = true
        )
        addAction(card, "Сохранить или обновить команду", primary = true) {
            saveCommand()
        }
        addAction(card, "Очистить форму") {
            selectedCommandId = null
            selectedCommandEnabled = true
            commandNameInput.text.clear()
            commandDescriptionInput.text.clear()
            commandExamplesInput.text.clear()
            commandInstructionsInput.text.clear()
            status.text = "Форма очищена. Создаётся новая команда."
        }

        commandMatchInput = addInput(card, "Проверить фразу на совпадение с командой")
        commandMatchOutput = addOutput(card, "Результат распознавания появится здесь.")
        addAction(card, "Проверить распознавание") { testCommandMatch() }

        addAction(card, "Обновить список команд") { loadCommands() }
        commandList = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        card.addView(commandList)
    }

    private fun loadCommands() {
        runApi(
            "Загрузка команд",
            "/api/v1/commands/list",
            JSONObject().put("limit", 100),
            null
        ) { payload ->
            renderCommands(payload.optJSONArray("commands") ?: JSONArray())
        }
    }

    private fun renderCommands(items: JSONArray) {
        commandList.removeAllViews()
        if (items.length() == 0) {
            commandList.addView(TextView(this).apply {
                text = "Сохранённых команд пока нет."
                textSize = 11f
                setTextColor(Color.rgb(151, 164, 186))
            })
            return
        }
        for (index in 0 until items.length()) {
            val item = items.optJSONObject(index) ?: continue
            val id = item.optString("id")
            val enabled = item.optBoolean("enabled", true)
            val examples = item.optJSONArray("examples") ?: JSONArray()
            val exampleLines = (0 until examples.length())
                .map { examples.optString(it) }
                .joinToString(" · ")
            val card = recordCard(
                (if (enabled) "● ВКЛЮЧЕНА · " else "○ ВЫКЛЮЧЕНА · ") +
                    item.optString("name") + "\n" +
                    item.optString("description") + "\n" +
                    "Примеры: " + exampleLines
            )
            addAction(card, "Редактировать") { fillCommandForm(item) }
            addAction(card, if (enabled) "Отключить" else "Включить") {
                setCommandEnabled(item, !enabled)
            }
            addAction(card, "Удалить") { deleteCommand(item) }
            commandList.addView(
                card,
                LinearLayout.LayoutParams(-1, -2).apply { topMargin = 6 }
            )
        }
    }

    private fun fillCommandForm(item: JSONObject) {
        selectedCommandId = item.optString("id").takeIf { it.isNotBlank() }
        selectedCommandEnabled = item.optBoolean("enabled", true)
        commandNameInput.setText(item.optString("name"))
        commandDescriptionInput.setText(item.optString("description"))
        val examples = item.optJSONArray("examples") ?: JSONArray()
        val phrases = (0 until examples.length()).map { examples.optString(it) }
        commandExamplesInput.setText(phrases.joinToString("\n"))
        commandInstructionsInput.setText(item.optString("instructions"))
        status.text = "Выбрана команда для редактирования: " + item.optString("name")
    }

    private fun saveCommand() {
        val name = commandNameInput.text.toString().trim()
        val description = commandDescriptionInput.text.toString().trim()
        val examples = commandExamplesInput.text.toString()
            .lineSequence()
            .map { it.trim() }
            .filter { it.isNotBlank() }
            .distinctBy { it.lowercase().replace('ё', 'е') }
            .toList()
        val instructions = commandInstructionsInput.text.toString().trim()
        if (name.isBlank() || instructions.isBlank() || examples.isEmpty()) {
            status.text = "Нужны название, инструкция и хотя бы одна фраза вызова."
            return
        }
        if (name.length > 80 || description.length > 500 ||
            instructions.length > 2_500 || examples.size > 8 ||
            examples.any { it.length > 180 }
        ) {
            status.text = "Превышен лимит поля: название 80, описание 500, инструкция 2500, примеры 8 × 180 символов."
            return
        }
        val payload = JSONObject()
            .put("name", name)
            .put("description", description)
            .put("instructions", instructions)
            .put("examples", JSONArray(examples))
            .put("enabled", selectedCommandEnabled)
            .put("confirmed", true)
        selectedCommandId?.let { payload.put("command_id", it) }
        confirm(
            if (selectedCommandId == null) "Создать пользовательскую команду?" else "Обновить пользовательскую команду?",
            "Команда будет сохранена как инструкция для локальной модели. Она не получает права запускать произвольные приложения или обходить подтверждения."
        ) {
            runApi(
                "Сохранение команды",
                "/api/v1/commands/save",
                payload,
                null
            ) { result ->
                selectedCommandId = result.optJSONObject("command")?.optString("id")
                status.text = "Команда сохранена."
                loadCommands()
            }
        }
    }

    private fun setCommandEnabled(item: JSONObject, enabled: Boolean) {
        val name = item.optString("name")
        confirm(
            if (enabled) "Включить команду?" else "Отключить команду?",
            "Команда «" + name + "» будет " +
                if (enabled) "участвовать в распознавании." else "исключена из распознавания, но останется сохранённой."
        ) {
            val payload = JSONObject()
                .put("command_id", item.optString("id"))
                .put("name", name)
                .put("description", item.optString("description"))
                .put("instructions", item.optString("instructions"))
                .put("examples", item.optJSONArray("examples") ?: JSONArray())
                .put("enabled", enabled)
                .put("confirmed", true)
            runApi(
                "Изменение команды",
                "/api/v1/commands/save",
                payload,
                null
            ) { loadCommands() }
        }
    }

    private fun deleteCommand(item: JSONObject) {
        confirm(
            "Удалить команду?",
            "«" + item.optString("name") + "» будет удалена из локального списка команд."
        ) {
            runApi(
                "Удаление команды",
                "/api/v1/commands/delete",
                JSONObject()
                    .put("command_id", item.optString("id"))
                    .put("confirmed", true),
                null
            ) {
                if (selectedCommandId == item.optString("id")) {
                    selectedCommandId = null
                }
                loadCommands()
            }
        }
    }

    private fun testCommandMatch() {
        val query = commandMatchInput.text.toString().trim()
        if (query.isBlank()) {
            status.text = "Введи фразу для проверки."
            return
        }
        runApi(
            "Проверка распознавания",
            "/api/v1/commands/match",
            JSONObject().put("query", query).put("limit", 5),
            commandMatchOutput
        ) { payload ->
            val selected = payload.optJSONObject("selected_command")
            val candidates = payload.optJSONArray("candidates") ?: JSONArray()
            val lines = mutableListOf(
                "Режим: " + payload.optString("selection_mode"),
                "Кандидатов: " + candidates.length(),
                ""
            )
            if (selected == null) {
                lines += "Команда не выбрана. Запрос останется обычным сообщением."
            } else {
                lines += "Выбрана: " + selected.optString("name")
                lines += selected.optString("description")
            }
            for (index in 0 until candidates.length()) {
                val item = candidates.optJSONObject(index) ?: continue
                lines += ""
                lines += (index + 1).toString() + ". " + item.optString("name")
                lines += "  Совпадение: " + item.optDouble("match_score", 0.0)
            }
            commandMatchOutput.text = lines.joinToString("\n").take(8_000)
        }
    }

    private fun recordCard(text: String): LinearLayout {
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(10, 9, 10, 9)
            background = rounded(Color.rgb(29, 39, 57), 12)
        }
        card.addView(TextView(this).apply {
            this.text = text
            textSize = 10.5f
            setTextColor(Color.rgb(205, 216, 233))
        })
        return card
    }

    private fun confirm(title: String, message: String, action: () -> Unit) {
        AlertDialog.Builder(this)
            .setTitle(title)
            .setMessage(message)
            .setNegativeButton("Отмена", null)
            .setPositiveButton("Подтвердить") { _, _ -> action() }
            .show()
    }

    private fun pretty(payload: JSONObject): String {
        return try {
            payload.toString(2).take(18_000)
        } catch (_: Exception) {
            payload.toString().take(18_000)
        }
    }

    private fun runApi(
        label: String,
        path: String,
        payload: JSONObject,
        output: TextView?,
        onSuccess: (JSONObject) -> Unit
    ) {
        if (requestInProgress) {
            status.text = "Дождись завершения предыдущего запроса."
            return
        }
        requestInProgress = true
        status.text = label + ": запрос к Jarvis API…"
        output?.text = "Выполняется…"

        executor.execute {
            var response: JSONObject? = null
            var failure: String? = null
            try {
                response = postApi(path, payload)
            } catch (error: Exception) {
                failure = error.message ?: "Неизвестная ошибка API."
            }
            runOnUiThread {
                requestInProgress = false
                val result = response
                if (result != null) {
                    status.text = label + ": готово"
                    onSuccess(result)
                } else {
                    val message = failure ?: "Запрос не выполнен."
                    status.text = label + ": ошибка · " + message.take(220)
                    output?.text = message.take(1_500)
                }
            }
        }
    }

    private fun postApi(path: String, payload: JSONObject): JSONObject {
        val configuredEndpoint = preferences.getString("endpoint", "").orEmpty().trim()
        OpenAiCompatibleEngine.validateEndpoint(configuredEndpoint)
        val endpointUri = URI(configuredEndpoint)
        val origin = URI(
            endpointUri.scheme,
            null,
            endpointUri.host,
            endpointUri.port,
            null,
            null,
            null
        ).toASCIIString().trimEnd('/')
        val connection = (URL(origin + path).openConnection() as HttpURLConnection)
        try {
            connection.requestMethod = "POST"
            connection.connectTimeout = 12_000
            connection.readTimeout = 60_000
            connection.doOutput = true
            connection.useCaches = false
            connection.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            connection.setRequestProperty("Accept", "application/json")
            val apiKey = secureStore.get("provider.api_key.v1").orEmpty()
            if (apiKey.isNotBlank()) {
                connection.setRequestProperty("Authorization", "Bearer " + apiKey)
            }
            connection.outputStream.use { output ->
                output.write(payload.toString().toByteArray(StandardCharsets.UTF_8))
            }

            val responseCode = connection.responseCode
            val stream = if (responseCode in 200..299) {
                connection.inputStream
            } else {
                connection.errorStream
            }
            val body = stream?.bufferedReader(StandardCharsets.UTF_8)
                ?.use { it.readText().take(2_000_001) }
                .orEmpty()
            if (body.length > 2_000_000) {
                throw IllegalStateException("Ответ Jarvis API слишком большой.")
            }
            if (responseCode !in 200..299) {
                val message = try {
                    JSONObject(body).optJSONObject("error")
                        ?.optString("message")
                        ?.takeIf { it.isNotBlank() }
                } catch (_: Exception) {
                    null
                }
                throw IllegalStateException(
                    message ?: "Jarvis API вернул HTTP " + responseCode
                )
            }
            return JSONObject(body)
        } finally {
            connection.disconnect()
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
        executor.shutdownNow()
        super.onDestroy()
    }
}
