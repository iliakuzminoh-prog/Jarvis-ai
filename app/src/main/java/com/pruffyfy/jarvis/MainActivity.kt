package com.pruffyfy.jarvis

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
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
    private lateinit var newChatButton: Button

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

    private fun setControlsEnabled(enabled: Boolean) {
        input.isEnabled = enabled
        sendButton.isEnabled = enabled
        settingsButton.isEnabled = enabled
        browserButton.isEnabled = enabled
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

    override fun onDestroy() {
        executor.shutdownNow()
        super.onDestroy()
    }

    private companion object {
        const val API_KEY_NAME = "provider.api_key.v1"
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
