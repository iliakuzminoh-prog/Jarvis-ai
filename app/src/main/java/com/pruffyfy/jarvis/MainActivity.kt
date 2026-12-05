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
import android.widget.FrameLayout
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
    private var welcomePanel: View? = null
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
    private val taskAgent by lazy {
        AndroidTaskAgent()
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
        window.statusBarColor = Color.rgb(9, 12, 19)
        window.navigationBarColor = Color.rgb(9, 12, 19)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(12), dp(18), dp(12))
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(10, 13, 21), Color.rgb(13, 17, 28), Color.rgb(10, 13, 20))
            )
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val brandMark = TextView(this).apply {
            text = "J"
            textSize = 25f
            typeface = Typeface.create("sans-serif", Typeface.BOLD)
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(88, 130, 255), Color.rgb(110, 82, 224))
            ).apply {
                shape = GradientDrawable.OVAL
                setStroke(dp(1), Color.rgb(135, 157, 255))
            }
            elevation = dp(5).toFloat()
        }
        header.addView(brandMark, LinearLayout.LayoutParams(dp(46), dp(46)).apply {
            rightMargin = dp(12)
        })

        val brandText = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_VERTICAL
        }
        brandText.addView(makeLabel("JARVIS", 20f, Color.WHITE, true))
        brandText.addView(makeLabel("PERSONAL AI ASSISTANT", 9.5f, Color.rgb(130, 151, 190), true))
        header.addView(brandText, LinearLayout.LayoutParams(0, -2, 1f))

        autoSpeakButton = Button(this).apply {
            textSize = 17f
            setTextColor(Color.rgb(224, 232, 249))
            isAllCaps = false
            minWidth = 0
            minHeight = 0
            setPadding(0, 0, 0, 0)
            background = rounded(Color.rgb(24, 31, 47), 15)
            contentDescription = "Автоозвучивание ответов"
            setOnClickListener { toggleAutoSpeakReplies() }
        }
        updateAutoSpeakButton()
        header.addView(autoSpeakButton, LinearLayout.LayoutParams(dp(42), dp(42)).apply {
            rightMargin = dp(7)
        })

        settingsButton = Button(this).apply {
            text = "⚙"
            textSize = 19f
            setTextColor(Color.rgb(224, 232, 249))
            isAllCaps = false
            minWidth = 0
            minHeight = 0
            setPadding(0, 0, 0, 0)
            background = rounded(Color.rgb(24, 31, 47), 15)
            contentDescription = "Настройки подключения модели"
            setOnClickListener { showSettings() }
        }
        header.addView(settingsButton, LinearLayout.LayoutParams(dp(42), dp(42)).apply {
            rightMargin = dp(7)
        })

        newChatButton = Button(this).apply {
            text = "＋"
            textSize = 22f
            setTextColor(Color.rgb(224, 232, 249))
            isAllCaps = false
            minWidth = 0
            minHeight = 0
            setPadding(0, 0, 0, 0)
            background = rounded(Color.rgb(24, 31, 47), 15)
            contentDescription = "Начать новый диалог"
            setOnClickListener { confirmNewChat() }
        }
        header.addView(newChatButton, LinearLayout.LayoutParams(dp(42), dp(42)))
        root.addView(header)

        status = TextView(this).apply {
            text = "●  Готов к работе  ·  Локальная история защищена"
            textSize = 11.5f
            setTextColor(Color.rgb(163, 180, 207))
            setPadding(dp(13), dp(9), dp(13), dp(9))
            maxLines = 2
            background = rounded(Color.rgb(18, 25, 39), 13)
        }
        root.addView(status, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = dp(14)
            bottomMargin = dp(12)
        })

        messages = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(14), dp(12), dp(14))
        }
        scrollView = ScrollView(this).apply {
            isFillViewport = true
            isVerticalScrollBarEnabled = false
            clipToPadding = false
            background = rounded(Color.rgb(13, 18, 29), 22)
            addView(messages, FrameLayout.LayoutParams(-1, -2))
        }
        root.addView(scrollView, LinearLayout.LayoutParams(-1, 0, 1f).apply {
            bottomMargin = dp(12)
        })

        showWelcomePanel()

        val composer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(10), dp(10), dp(10), dp(8))
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(23, 31, 47), Color.rgb(17, 23, 36))
            ).apply {
                cornerRadius = dp(22).toFloat()
                setStroke(dp(1), Color.rgb(48, 62, 88))
            }
            elevation = dp(3).toFloat()
        }

        val inputRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        input = EditText(this).apply {
            hint = "Сообщение для Jarvis…"
            setHintTextColor(Color.rgb(117, 132, 158))
            setTextColor(Color.rgb(242, 245, 251))
            textSize = 15.5f
            maxLines = 4
            minLines = 1
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(14), dp(11), dp(10), dp(11))
            background = rounded(Color.rgb(13, 19, 31), 16)
            contentDescription = "Текст сообщения"
        }
        inputRow.addView(input, LinearLayout.LayoutParams(0, dp(52), 1f).apply {
            rightMargin = dp(8)
        })

        voiceButton = Button(this).apply {
            text = "🎙"
            textSize = 18f
            setTextColor(Color.WHITE)
            isAllCaps = false
            minWidth = 0
            minHeight = 0
            setPadding(0, 0, 0, 0)
            contentDescription = "Голосовой ввод"
            background = rounded(Color.rgb(36, 48, 70), 16)
            setOnClickListener { requestVoiceInput() }
        }
        inputRow.addView(voiceButton, LinearLayout.LayoutParams(dp(48), dp(48)).apply {
            rightMargin = dp(8)
        })

        sendButton = Button(this).apply {
            text = "➤"
            textSize = 20f
            setTextColor(Color.WHITE)
            isAllCaps = false
            minWidth = 0
            minHeight = 0
            setPadding(0, 0, 0, 0)
            contentDescription = "Отправить сообщение"
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(81, 127, 255), Color.rgb(105, 88, 235))
            ).apply {
                cornerRadius = dp(16).toFloat()
            }
            elevation = dp(3).toFloat()
            setOnClickListener { sendMessage() }
        }
        inputRow.addView(sendButton, LinearLayout.LayoutParams(dp(50), dp(48)))
        composer.addView(inputRow)

        val composerHint = makeLabel(
            "МИКРОФОН ЗАПУСКАЕТСЯ ТОЛЬКО ПО НАЖАТИЮ",
            9f,
            Color.rgb(116, 135, 169),
            true
        )
        composerHint.gravity = Gravity.CENTER
        composerHint.setPadding(0, dp(7), 0, 0)
        composer.addView(composerHint)
        root.addView(composer, LinearLayout.LayoutParams(-1, -2))

        setContentView(root)
    }

    private fun showWelcomePanel() {
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(dp(20), dp(26), dp(20), dp(24))
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(22, 32, 54), Color.rgb(16, 23, 39), Color.rgb(19, 24, 43))
            ).apply {
                cornerRadius = dp(24).toFloat()
                setStroke(dp(1), Color.rgb(47, 64, 101))
            }
        }

        val orb = TextView(this).apply {
            text = "J"
            textSize = 35f
            typeface = Typeface.create("sans-serif", Typeface.BOLD)
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(94, 151, 255), Color.rgb(117, 86, 239), Color.rgb(62, 93, 197))
            ).apply {
                shape = GradientDrawable.OVAL
                setStroke(dp(2), Color.rgb(151, 176, 255))
            }
            elevation = dp(9).toFloat()
        }
        panel.addView(orb, LinearLayout.LayoutParams(dp(82), dp(82)).apply {
            bottomMargin = dp(19)
        })

        val eyebrow = makeLabel("ВАШ МОБИЛЬНЫЙ AI-ПОМОЩНИК", 9.5f, Color.rgb(143, 169, 226), true)
        eyebrow.gravity = Gravity.CENTER
        panel.addView(eyebrow)

        val heading = makeLabel("Привет. Я Jarvis.", 25f, Color.WHITE, true)
        heading.gravity = Gravity.CENTER
        heading.setPadding(0, dp(9), 0, dp(7))
        panel.addView(heading)

        val description = makeLabel(
            "Задавай вопросы, разбирай идеи и сложные темы. Подключи совместимую AI-модель в настройках, чтобы получать ответы от неё.",
            14f,
            Color.rgb(177, 190, 214)
        )
        description.gravity = Gravity.CENTER
        description.setLineSpacing(dp(4).toFloat(), 1f)
        panel.addView(description)

        val capabilityTitle = makeLabel("УЖЕ ДОСТУПНО НА УСТРОЙСТВЕ", 9f, Color.rgb(143, 169, 226), true)
        capabilityTitle.gravity = Gravity.CENTER
        capabilityTitle.setPadding(0, dp(21), 0, dp(10))
        panel.addView(capabilityTitle)

        val capabilityText = makeLabel(
            "Таймеры и будильники · сайты и приложения · заряд батареи · настройки Wi-Fi, Bluetooth, геолокации и звука · блокировка · меню питания · снимок экрана по команде · разделённый экран при поддержке Android",
            12f,
            Color.rgb(190, 202, 224)
        )
        capabilityText.gravity = Gravity.CENTER
        capabilityText.setLineSpacing(dp(3).toFloat(), 1f)
        panel.addView(capabilityText)

        val promptTitle = makeLabel("БЫСТРЫЙ СТАРТ", 9f, Color.rgb(143, 169, 226), true)
        promptTitle.gravity = Gravity.CENTER
        promptTitle.setPadding(0, dp(22), 0, dp(10))
        panel.addView(promptTitle)

        val firstSuggestions = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        firstSuggestions.addView(promptChip("Объясни термин", "Объясни простыми словами: "))
        firstSuggestions.addView(promptChip("Помоги с Android", "Помоги разобраться с Android: "))
        panel.addView(firstSuggestions)

        val secondSuggestions = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        secondSuggestions.addView(promptChip("Разбери идею", "Помоги оценить эту идею: "))
        panel.addView(secondSuggestions)

        messages.addView(panel, LinearLayout.LayoutParams(-1, -2).apply {
            bottomMargin = dp(12)
        })
        welcomePanel = panel
    }

    private fun promptChip(title: String, prompt: String): TextView {
        return TextView(this).apply {
            text = title
            textSize = 10.5f
            setTextColor(Color.rgb(205, 218, 243))
            gravity = Gravity.CENTER
            setPadding(dp(11), dp(10), dp(11), dp(10))
            background = GradientDrawable().apply {
                setColor(Color.rgb(29, 42, 66))
                cornerRadius = dp(14).toFloat()
                setStroke(dp(1), Color.rgb(55, 75, 111))
            }
            isClickable = true
            isFocusable = true
            contentDescription = "Подставить запрос: $title"
            setOnClickListener {
                input.setText(prompt)
                input.setSelection(input.text.length)
                input.requestFocus()
                status.text = "Запрос добавлен в поле ввода. Проверь его перед отправкой."
            }
            layoutParams = LinearLayout.LayoutParams(-2, dp(38)).apply {
                rightMargin = dp(5)
                leftMargin = dp(5)
                bottomMargin = dp(7)
            }
        }
    }

    private fun makeLabel(value: String, size: Float, color: Int, bold: Boolean = false): TextView {
        return TextView(this).apply {
            text = value
            textSize = size
            setTextColor(color)
            includeFontPadding = false
            if (bold) typeface = Typeface.create("sans-serif", Typeface.BOLD)
        }
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density + 0.5f).toInt()

    private fun restoreConversation() {
        try {
            val saved = conversationMemory.load()
            if (saved.isEmpty()) {
                status.text = "Готов к работе  ·  Подключи AI-модель в настройках"
                return
            }

            saved.forEach { addMessage(it.role, it.content) }
            status.text = "Восстановлено сообщений: ${saved.size}  ·  История защищена"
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
        val plan = taskAgent.plan(prompt) ?: return false

        requestInProgress = true
        setControlsEnabled(false)

        if (plan.requiresUserReview) {
            val steps = plan.steps.joinToString("\n") { step ->
                "${step.index}. ${step.description}"
            }
            AlertDialog.Builder(this)
                .setTitle("План Jarvis · ${plan.steps.size} шага")
                .setMessage(
                    steps + "\n\nЯ сначала проверил все команды. " +
                        "Ни одно действие ещё не выполнялось. Подтверди запуск всей последовательности."
                )
                .setNegativeButton("Отмена") { _, _ ->
                    finishAgentRequest(
                        "План отменён до выполнения. Ни одна команда не запускалась.",
                        "План отменён"
                    )
                }
                .setPositiveButton("Выполнить план") { _, _ ->
                    executeAgentPlan(plan)
                }
                .setOnCancelListener {
                    finishAgentRequest(
                        "План закрыт до выполнения. Ни одна команда не запускалась.",
                        "План закрыт"
                    )
                }
                .show()
        } else {
            executeAgentPlan(plan)
        }
        return true
    }

    private fun executeAgentPlan(plan: AgentTaskPlan) {
        status.text = "Jarvis выполняет план: 0/${plan.steps.size}"

        val result = taskAgent.execute(plan) { command ->
            val action = PhoneActionExecutor.execute(this, command)
            AgentActionOutcome(
                succeeded = action.succeeded,
                message = action.message
            )
        }

        val detail = result.events.joinToString("\n\n") { event ->
            val marker = if (event.succeeded) "✓" else "✕"
            "$marker ${event.stepIndex}. ${event.description}\n${event.message}"
        }
        val summary = when {
            result.succeeded ->
                "План выполнен: ${result.completedSteps}/${plan.steps.size} шагов."
            result.stoppedEarly ->
                "План остановлен после ошибки. Следующие действия не запускались."
            else ->
                "План не выполнен. Проверь результат последнего шага."
        }
        val response = if (detail.isBlank()) summary else "$summary\n\n$detail"
        val statusText = if (result.succeeded) {
            "План завершён: ${result.completedSteps}/${plan.steps.size}"
        } else {
            "План остановлен: ${result.completedSteps}/${plan.steps.size}"
        }
        finishAgentRequest(response, statusText)
    }

    private fun finishAgentRequest(response: String, statusText: String) {
        try {
            conversationMemory.append(ChatMessage("assistant", response))
            addMessage("assistant", response, speakAutomatically = true)
            status.text = statusText
        } catch (error: Exception) {
            addMessage(
                "assistant",
                response + "\n\nНе удалось сохранить результат в защищённую историю: " +
                    (error.message ?: "неизвестная ошибка")
            )
            status.text = "Ошибка сохранения истории"
        } finally {
            requestInProgress = false
            setControlsEnabled(true)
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
                    welcomePanel = null
                    showWelcomePanel()
                    status.text = "Новый диалог  ·  Локальная история очищена"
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
        welcomePanel?.let { panel ->
            messages.removeView(panel)
            welcomePanel = null
        }

        val isUser = role == "user"
        val messageColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = if (isUser) Gravity.END else Gravity.START
        }

        if (isUser) {
            val author = makeLabel("ВЫ", 9f, Color.rgb(130, 153, 191), true).apply {
                gravity = Gravity.END
                setPadding(0, 0, dp(4), dp(6))
            }
            messageColumn.addView(author)
        } else {
            val authorRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            val avatar = TextView(this).apply {
                text = "J"
                textSize = 12f
                typeface = Typeface.create("sans-serif", Typeface.BOLD)
                setTextColor(Color.WHITE)
                gravity = Gravity.CENTER
                background = GradientDrawable(
                    GradientDrawable.Orientation.TL_BR,
                    intArrayOf(Color.rgb(83, 132, 255), Color.rgb(105, 83, 218))
                ).apply { shape = GradientDrawable.OVAL }
            }
            authorRow.addView(avatar, LinearLayout.LayoutParams(dp(25), dp(25)).apply {
                rightMargin = dp(8)
            })
            authorRow.addView(makeLabel("JARVIS", 10f, Color.rgb(155, 178, 224), true))
            messageColumn.addView(authorRow, LinearLayout.LayoutParams(-1, -2).apply {
                bottomMargin = dp(7)
            })
        }

        val bubble = TextView(this).apply {
            text = messageText
            textSize = 15f
            setTextColor(Color.rgb(238, 242, 250))
            setPadding(dp(16), dp(14), dp(16), dp(14))
            background = if (isUser) {
                GradientDrawable(
                    GradientDrawable.Orientation.TL_BR,
                    intArrayOf(Color.rgb(43, 76, 134), Color.rgb(35, 57, 103))
                ).apply {
                    cornerRadius = dp(20).toFloat()
                    setStroke(dp(1), Color.rgb(70, 105, 171))
                }
            } else {
                GradientDrawable(
                    GradientDrawable.Orientation.TL_BR,
                    intArrayOf(Color.rgb(24, 32, 47), Color.rgb(20, 27, 40))
                ).apply {
                    cornerRadius = dp(20).toFloat()
                    setStroke(dp(1), Color.rgb(47, 61, 84))
                }
            }
            setTextIsSelectable(true)
            gravity = Gravity.START
            includeFontPadding = false
            setLineSpacing(dp(4).toFloat(), 1f)
        }
        messageColumn.addView(
            bubble,
            LinearLayout.LayoutParams(-1, -2)
        )

        var messageSpeakButton: Button? = null
        if (!isUser) {
            messageSpeakButton = Button(this).apply {
                text = "▶  Озвучить"
                textSize = 10.5f
                isAllCaps = false
                minWidth = 0
                minHeight = 0
                setPadding(dp(10), 0, dp(10), 0)
                setTextColor(Color.rgb(173, 192, 224))
                background = rounded(Color.rgb(19, 27, 42), 13)
                contentDescription = "Озвучить ответ Jarvis"
                setOnClickListener {
                    val output = speechOutput
                    if (output?.isSpeaking == true && activeSpeakButton === this) {
                        output.stop()
                    } else {
                        output?.stop()
                        activeSpeakButton?.text = "▶  Озвучить"
                        activeSpeakButton = this
                        this.text = "…"
                        if (output?.speak(messageText) != true) {
                            this.text = "▶  Озвучить"
                            activeSpeakButton = null
                        }
                    }
                }
            }
            messageColumn.addView(
                messageSpeakButton,
                LinearLayout.LayoutParams(-2, dp(36)).apply {
                    topMargin = dp(5)
                }
            )
        }

        val params = LinearLayout.LayoutParams(
            if (isUser) {
                minOf(
                    (resources.displayMetrics.widthPixels * 0.84f).toInt(),
                    dp(560)
                )
            } else {
                LinearLayout.LayoutParams.MATCH_PARENT
            },
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            bottomMargin = dp(17)
            gravity = if (isUser) Gravity.END else Gravity.START
        }
        messages.addView(messageColumn, params)
        messageColumn.alpha = 0f
        messageColumn.translationY = dp(7).toFloat()
        messageColumn.animate()
            .alpha(1f)
            .translationY(0f)
            .setDuration(180L)
            .start()

        if (!isUser && speakAutomatically && autoSpeakReplies && messageSpeakButton != null) {
            activeSpeakButton?.text = "▶  Озвучить"
            activeSpeakButton = messageSpeakButton
            messageSpeakButton.text = "…"
            if (speechOutput?.speak(messageText) != true) {
                messageSpeakButton.text = "▶  Озвучить"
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
        return GradientDrawable().apply {
            setColor(color)
            cornerRadius = dp(radiusDp).toFloat()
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
