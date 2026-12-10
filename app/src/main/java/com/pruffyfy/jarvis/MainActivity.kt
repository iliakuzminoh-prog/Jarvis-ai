package com.pruffyfy.jarvis

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.database.Cursor
import android.provider.OpenableColumns
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import android.view.Gravity
import android.view.View
import android.view.animation.LinearInterpolator
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.io.ByteArrayOutputStream
import java.util.Locale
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
 * The Jarvis-owned Transformer transport stays behind AssistantEngine, so
 * model/runtime changes do not require replacing the encrypted conversation store.
 */
private data class ChatMessage(
    val role: String,
    val content: String,
    val timestamp: Long = System.currentTimeMillis()
)

private sealed class EngineResult {
    data class Success(val text: String, val modelInfo: String? = null) : EngineResult()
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

private data class ChatSummary(
    val id: String,
    val title: String,
    val updatedAt: Long
)

private data class MemoryFact(
    val id: String,
    val text: String,
    val category: String,
    val sourceChatId: String,
    val updatedAt: Long,
    val occurrences: Int = 1
)

private class ConversationMemory(context: Context) {
    private val secureStore = SecureStringStore(context)
    private val chatSearchIndex = mutableMapOf<String, Pair<Long, Set<String>>>()

    @Synchronized
    fun listChats(): List<ChatSummary> {
        val current = readIndex()
        if (current.isNotEmpty()) return current.sortedByDescending { it.updatedAt }

        val legacy = secureStore.get(LEGACY_CONVERSATION_KEY)
        if (!legacy.isNullOrBlank()) {
            val messages = decodeMessages(legacy)
            secureStore.put(messageKey(DEFAULT_CHAT_ID), encodeMessages(messages))
            val summary = ChatSummary(
                id = DEFAULT_CHAT_ID,
                title = titleFrom(messages),
                updatedAt = messages.lastOrNull()?.timestamp ?: System.currentTimeMillis()
            )
            writeIndex(listOf(summary))
            secureStore.remove(LEGACY_CONVERSATION_KEY)
            return listOf(summary)
        }
        return emptyList()
    }

    @Synchronized
    fun createChat(): String {
        val id = java.util.UUID.randomUUID().toString()
        val updated = (listChats() + ChatSummary(
            id = id,
            title = "Новый диалог",
            updatedAt = System.currentTimeMillis()
        )).distinctBy { it.id }.sortedByDescending { it.updatedAt }.take(MAX_CHATS)
        writeIndex(updated)
        return id
    }

    @Synchronized
    fun load(chatId: String): List<ChatMessage> {
        val raw = secureStore.get(messageKey(chatId))
        if (!raw.isNullOrBlank()) return decodeMessages(raw)

        if (chatId == DEFAULT_CHAT_ID) {
            val legacy = secureStore.get(LEGACY_CONVERSATION_KEY)
            if (!legacy.isNullOrBlank()) {
                val messages = decodeMessages(legacy)
                secureStore.put(messageKey(chatId), encodeMessages(messages))
                secureStore.remove(LEGACY_CONVERSATION_KEY)
                return messages
            }
        }
        return emptyList()
    }

    @Synchronized
    fun append(chatId: String, message: ChatMessage) {
        require(chatId.isNotBlank()) { "Не выбран диалог." }
        val boundedMessage = if (message.content.length > MAX_MESSAGE_CHARS) {
            message.copy(content = message.content.take(MAX_MESSAGE_CHARS))
        } else {
            message
        }
        val updated = (load(chatId) + boundedMessage).takeLast(MAX_SAVED_MESSAGES).toMutableList()
        var totalChars = updated.sumOf { it.content.length }
        while (updated.size > 1 && totalChars > MAX_TOTAL_CHARS) {
            totalChars -= updated.removeAt(0).content.length
        }
        secureStore.put(messageKey(chatId), encodeMessages(updated))
        chatSearchIndex.remove(chatId)

        if (boundedMessage.role == "user") rememberFromMessage(chatId, boundedMessage.content)

        val index = listChats().toMutableList()
        val old = index.find { it.id == chatId }
        val summary = ChatSummary(
            id = chatId,
            title = titleFrom(updated).ifBlank { old?.title ?: "Новый диалог" },
            updatedAt = System.currentTimeMillis()
        )
        writeIndex((index.filterNot { it.id == chatId } + summary)
            .sortedByDescending { it.updatedAt }
            .take(MAX_CHATS))
    }

    @Synchronized
    fun deleteChat(chatId: String) {
        secureStore.remove(messageKey(chatId))
        chatSearchIndex.remove(chatId)
        writeIndex(listChats().filterNot { it.id == chatId })
        writeMemoryFacts(readMemoryFacts().filterNot { it.sourceChatId == chatId })
    }

    @Synchronized
    fun initializeMemory() {
        if (secureStore.get(MEMORY_INDEXED_KEY) == "1") return
        val initial = mutableListOf<MemoryFact>()
        for (chat in listChats()) {
            for (message in load(chat.id)) {
                if (message.role == "user") {
                    initial += extractMemoryFacts(chat.id, message.content)
                }
            }
        }
        mergeAndSaveMemory(initial)
        secureStore.put(MEMORY_INDEXED_KEY, "1")
    }

    @Synchronized
    fun memoryFacts(): List<MemoryFact> = readMemoryFacts()
        .sortedByDescending { it.updatedAt }

    @Synchronized
    fun clearMemory() {
        writeMemoryFacts(emptyList())
    }

    @Synchronized
    fun removeMemoryFact(id: String) {
        writeMemoryFacts(readMemoryFacts().filterNot { it.id == id })
    }

    @Synchronized
    fun searchChats(query: String): List<ChatSummary> {
        val normalized = query.trim()
        if (normalized.isBlank()) return listChats()
        val queryTokens = memoryTokens(normalized)
        if (queryTokens.isEmpty()) return emptyList()
        return listChats().mapNotNull { chat ->
            val cached = chatSearchIndex[chat.id]
            val indexedTokens = if (cached?.first == chat.updatedAt) {
                cached.second
            } else {
                val searchable = buildString {
                    append(chat.title)
                    append(' ')
                    load(chat.id).forEach { message ->
                        append(message.content)
                        append(' ')
                    }
                }
                memoryTokens(searchable).also { tokens ->
                    chatSearchIndex[chat.id] = chat.updatedAt to tokens
                }
            }
            val score = queryTokens.fold(0) { total, term ->
                total + when {
                    term in indexedTokens -> 3
                    indexedTokens.any { it.startsWith(term) || term.startsWith(it) } -> 1
                    else -> 0
                }
            }
            if (score > 0) chat to score else null
        }.sortedWith(compareByDescending<Pair<ChatSummary, Int>> { it.second }
            .thenByDescending { it.first.updatedAt })
            .map { it.first }
    }

    @Synchronized
    fun recallContext(query: String, excludeChatId: String): String {
        if (query.isBlank()) return ""
        val facts = memoryFacts()
            .map { it to scoreText(query, it.text) }
            .filter { it.second > 0 }
            .sortedWith(compareByDescending<Pair<MemoryFact, Int>> { it.second }
                .thenByDescending { it.first.updatedAt })
            .take(5)
        val related = searchChats(query)
            .filterNot { it.id == excludeChatId }
            .take(2)
        val sections = mutableListOf<String>()
        if (facts.isNotEmpty()) {
            sections += "[Автоматическая память Jarvis: учитывай как сохранённый контекст, но проверяй актуальность]\n" +
                facts.joinToString("\n") { "• " + it.first.text }
        }
        if (related.isNotEmpty()) {
            val snippets = related.mapNotNull { chat ->
                val messages = load(chat.id)
                val matchIndex = messages.indices.maxByOrNull { index -> scoreText(query, messages[index].content) }
                val hasContentMatch = matchIndex != null && scoreText(query, messages[matchIndex].content) > 0
                val selectedMessages = if (hasContentMatch) {
                    val from = maxOf(0, matchIndex!! - 1)
                    val to = minOf(messages.lastIndex, matchIndex + 1)
                    messages.subList(from, to + 1)
                } else {
                    messages.take(2)
                }
                if (selectedMessages.isEmpty()) return@mapNotNull null
                val excerpt = selectedMessages.joinToString("\n") { message ->
                    (if (message.role == "user") "Пользователь: " else "Jarvis: ") +
                        message.content.take(900)
                }
                "Диалог «${chat.title.take(90)}»:\n" + excerpt
            }
            if (snippets.isNotEmpty()) {
                sections += "[Фрагменты подходящих прошлых диалогов]\n" + snippets.joinToString("\n\n")
            }
        }
        return sections.joinToString("\n\n").take(4_800)
    }

    private fun rememberFromMessage(chatId: String, content: String) {
        val candidates = extractMemoryFacts(chatId, content)
        if (candidates.isNotEmpty()) mergeAndSaveMemory(candidates)
    }

    private fun extractMemoryFacts(chatId: String, content: String): List<MemoryFact> {
        val raw = content.trim()
        if (raw.length < 20 || SENSITIVE_PATTERN.containsMatchIn(raw) ||
            EMAIL_PATTERN.containsMatchIn(raw) || PHONE_PATTERN.containsMatchIn(raw)) return emptyList()
        return raw.replace("\r", "")
            .split(Regex("(?<=[.!?…])\\s+|\\n+"))
            .map { it.trim().replace(Regex("^[-*•]\\s*"), "") }
            .mapNotNull { sentence ->
                if (sentence.length !in 20..420 ||
                    SENSITIVE_PATTERN.containsMatchIn(sentence) ||
                    EMAIL_PATTERN.containsMatchIn(sentence) ||
                    PHONE_PATTERN.containsMatchIn(sentence)) return@mapNotNull null
                val category = when {
                    PREFERENCE_PATTERN.containsMatchIn(sentence) -> "preference"
                    WORKFLOW_PATTERN.containsMatchIn(sentence) -> "workflow"
                    PROJECT_PATTERN.containsMatchIn(sentence) -> "project"
                    else -> return@mapNotNull null
                }
                MemoryFact(
                    id = java.util.UUID.randomUUID().toString(),
                    text = sentence,
                    category = category,
                    sourceChatId = chatId,
                    updatedAt = System.currentTimeMillis()
                )
            }.distinctBy { it.text.lowercase(Locale.ROOT).replace(Regex("[^\\p{L}\\p{N}]"), "") }
            .take(4)
    }

    private fun mergeAndSaveMemory(incoming: List<MemoryFact>) {
        val facts = readMemoryFacts().toMutableList()
        for (candidate in incoming) {
            val candidateTokens = memoryTokens(candidate.text)
            val duplicate = facts.map { fact ->
                val existingTokens = memoryTokens(fact.text)
                val common = candidateTokens.intersect(existingTokens).size
                val ratio = common.toDouble() / maxOf(1, minOf(candidateTokens.size, existingTokens.size))
                fact to ratio
            }.maxByOrNull { it.second }
            if (duplicate != null && duplicate.second >= 0.72) {
                val index = facts.indexOfFirst { it.id == duplicate.first.id }
                if (index >= 0) {
                    val old = facts[index]
                    facts[index] = old.copy(
                        sourceChatId = candidate.sourceChatId,
                        updatedAt = candidate.updatedAt,
                        occurrences = (old.occurrences + 1).coerceAtMost(999),
                        text = if (candidate.text.length > old.text.length) candidate.text else old.text
                    )
                }
            } else {
                facts += candidate
            }
        }
        writeMemoryFacts(facts.sortedByDescending { it.updatedAt }.take(MAX_MEMORY_FACTS))
    }

    private fun readMemoryFacts(): List<MemoryFact> {
        val raw = secureStore.get(MEMORY_FACTS_KEY) ?: return emptyList()
        return try {
            val array = JSONArray(raw)
            buildList {
                for (index in 0 until array.length()) {
                    val item = array.optJSONObject(index) ?: continue
                    val text = item.optString("text")
                    if (text.length !in 20..420) continue
                    add(
                        MemoryFact(
                            id = item.optString("id").ifBlank { java.util.UUID.randomUUID().toString() },
                            text = text,
                            category = item.optString("category").ifBlank { "project" },
                            sourceChatId = item.optString("sourceChatId"),
                            updatedAt = item.optLong("updatedAt", 0L),
                            occurrences = item.optInt("occurrences", 1).coerceAtLeast(1)
                        )
                    )
                }
            }.take(MAX_MEMORY_FACTS)
        } catch (error: Exception) {
            throw IllegalStateException("Не удалось прочитать защищённую автопамять Jarvis. Данные не удалены.", error)
        }
    }

    private fun writeMemoryFacts(facts: List<MemoryFact>) {
        val array = JSONArray()
        facts.sortedByDescending { it.updatedAt }.take(MAX_MEMORY_FACTS).forEach { fact ->
            array.put(
                JSONObject()
                    .put("id", fact.id)
                    .put("text", fact.text)
                    .put("category", fact.category)
                    .put("sourceChatId", fact.sourceChatId)
                    .put("updatedAt", fact.updatedAt)
                    .put("occurrences", fact.occurrences)
            )
        }
        secureStore.put(MEMORY_FACTS_KEY, array.toString())
    }

    private fun scoreText(query: String, target: String): Int {
        val queryTokens = memoryTokens(query)
        val targetTokens = memoryTokens(target)
        if (queryTokens.isEmpty() || targetTokens.isEmpty()) return 0
        return queryTokens.fold(0) { total, term ->
            total + when {
                term in targetTokens -> 3
                targetTokens.any { it.startsWith(term) || term.startsWith(it) } -> 1
                else -> 0
            }
        }
    }

    private fun memoryTokens(value: String): Set<String> {
        val stopWords = setOf("это", "как", "что", "для", "или", "при", "над", "под", "его", "она", "они", "мне", "тебе", "когда", "если", "чтобы", "уже", "очень", "просто", "потом", "then", "that", "with", "from", "have")
        return Regex("[\\p{L}\\p{N}]{2,}")
            .findAll(value.lowercase(Locale.ROOT).replace('ё', 'е'))
            .map { it.value }
            .filterNot { it in stopWords }
            .toSet()
    }

    private fun titleFrom(messages: List<ChatMessage>): String {
        val firstUser = messages.firstOrNull { it.role == "user" }?.content.orEmpty()
        if (firstUser.isBlank()) return "Новый диалог"
        val firstLine = firstUser.lineSequence().firstOrNull().orEmpty().trim()
        return if (firstLine.length > 42) firstLine.take(41) + "…" else firstLine
    }

    private fun encodeMessages(messages: List<ChatMessage>): String {
        val array = JSONArray()
        messages.forEach { item ->
            array.put(
                JSONObject()
                    .put("role", item.role)
                    .put("content", item.content)
                    .put("timestamp", item.timestamp)
            )
        }
        return array.toString()
    }

    private fun decodeMessages(raw: String): List<ChatMessage> {
        return try {
            val array = JSONArray(raw)
            buildList {
                for (index in 0 until array.length()) {
                    val item = array.optJSONObject(index) ?: continue
                    val role = item.optString("role")
                    val content = item.optString("content")
                    if ((role == "user" || role == "assistant") && content.isNotBlank()) {
                        add(
                            ChatMessage(
                                role = role,
                                content = content,
                                timestamp = item.optLong("timestamp", 0L)
                            )
                        )
                    }
                }
            }.takeLast(MAX_SAVED_MESSAGES)
        } catch (error: Exception) {
            throw IllegalStateException(
                "История Jarvis повреждена или недоступна. Исходные данные не удалены.",
                error
            )
        }
    }

    private fun readIndex(): List<ChatSummary> {
        val raw = secureStore.get(CHAT_INDEX_KEY) ?: return emptyList()
        return try {
            val array = JSONArray(raw)
            buildList {
                for (index in 0 until array.length()) {
                    val item = array.optJSONObject(index) ?: continue
                    val id = item.optString("id")
                    if (id.isBlank()) continue
                    add(
                        ChatSummary(
                            id = id,
                            title = item.optString("title").ifBlank { "Новый диалог" },
                            updatedAt = item.optLong("updatedAt", 0L)
                        )
                    )
                }
            }.distinctBy { it.id }.take(MAX_CHATS)
        } catch (error: Exception) {
            throw IllegalStateException("Не удалось прочитать список диалогов. Данные не удалены.", error)
        }
    }

    private fun writeIndex(chats: List<ChatSummary>) {
        val array = JSONArray()
        chats.forEach { chat ->
            array.put(
                JSONObject()
                    .put("id", chat.id)
                    .put("title", chat.title)
                    .put("updatedAt", chat.updatedAt)
            )
        }
        secureStore.put(CHAT_INDEX_KEY, array.toString())
    }

    private fun messageKey(chatId: String): String = "conversation.messages.v2.$chatId"

    private companion object {
        const val CHAT_INDEX_KEY = "conversation.index.v2"
        const val LEGACY_CONVERSATION_KEY = "conversation.v1"
        const val DEFAULT_CHAT_ID = "default"
        const val MAX_CHATS = 40
        const val MAX_SAVED_MESSAGES = 60
        const val MAX_MESSAGE_CHARS = 12_000
        const val MAX_TOTAL_CHARS = 120_000
        const val MEMORY_FACTS_KEY = "conversation.memory.facts.v1"
        const val MEMORY_INDEXED_KEY = "conversation.memory.indexed.v1"
        const val MAX_MEMORY_FACTS = 80
        val SENSITIVE_PATTERN = Regex(
            "парол|password|api[ _-]?key|access[ _-]?token|токен доступа|личный код|секрет|secret|" +
                "паспорт|банков|номер карты|cvv|cvc|телефон|электронн(ая|ой) почт|e-?mail|домашн(ий|его) адрес|" +
                "диагноз|лекарств|болезн|медицин|травм|депресси|тревожн|самоповреж|суицид|" +
                "религи|вероисповед|церков|молитв|атеист|политическ|политика|партия|выборы|расов|этническ|" +
                "национальност|сексуальн(ая|ой) ориентац|гендерн(ая|ой) идентичност|" +
                "дата рождения|родил[сяась]|мне\\s+\\d{1,2}\\s+лет|живу в|проживаю в|место жительства|точный адрес|нахожусь по адресу",
            RegexOption.IGNORE_CASE
        )
        val EMAIL_PATTERN = Regex("\\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\\.[A-Z]{2,}\\b", RegexOption.IGNORE_CASE)
        val PHONE_PATTERN = Regex("\\b(?:\\+?\\d[\\d ()-]{8,}\\d)\\b")
        val PREFERENCE_PATTERN = Regex(
            "я предпочитаю|мне нравится|мне не нравится|мне важно|мне удобнее|мне не подходит|" +
                "я не хочу|я хочу,? чтобы|не предлагай|не делай|всегда учитывай|учитывай,? что|мой стиль работы",
            RegexOption.IGNORE_CASE
        )
        val PROJECT_PATTERN = Regex(
            "мой проект|наш проект|проект jarvis|проект novacraft|в проекте|для проекта|работаем над|" +
                "разрабатываю|разрабатываем|репозиторий|сайт jarvis|приложение jarvis|лаунчер minecraft",
            RegexOption.IGNORE_CASE
        )
        val WORKFLOW_PATTERN = Regex(
            "дальше делаем|следующий этап|мы решили|решили использовать|уже реализовано|сейчас реализовано|" +
                "необходимо проверить|перед публикацией|перед сборкой|перед деплоем",
            RegexOption.IGNORE_CASE
        )
    }
}

/**
 * Android transport for the Jarvis-owned Transformer gateway.
 * Trained model weights and inference stay on the Jarvis server; the app stores
 * only the personal Jarvis access code in Android Keystore.
 */
private class JarvisOwnBrainEngine(
    private val endpoint: String,
    private val apiKey: String
) : AssistantEngine {

    override fun respond(conversation: List<ChatMessage>): EngineResult {
        var connection: HttpURLConnection? = null
        return try {
            validateEndpoint(endpoint)
            require(apiKey.isNotBlank()) { "Не задан личный код доступа Jarvis." }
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
                val (answer, modelInfo) = extractAnswer(responseBody)
                if (answer.isBlank()) {
                    EngineResult.Failure("Сервис вернул пустой ответ.")
                } else {
                    EngineResult.Success(answer, modelInfo)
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
        val rememberedContext = conversation
            .filter { it.role == "system" }
            .joinToString("\\n\\n") { it.content }
        val systemPrompt = buildString {
            append("Ты Jarvis.pro v65 — внимательный мобильный AI-помощник. ")
            append("Учитывай весь переданный диалог, не выдумывай факты и прямо отмечай неопределённость. ")
            append("Отвечай на языке пользователя. Не утверждай, что выполнил действие, если инструмент его не выполнил.")
            if (rememberedContext.isNotBlank()) {
                append("\\n\\n")
                append(rememberedContext)
            }
        }
        messages.put(
            JSONObject()
                .put("role", "system")
                .put("content", systemPrompt)
        )

        ConversationWindow.select(conversation.filter { it.role != "system" }).forEach { message ->
            messages.put(
                JSONObject()
                    .put("role", message.role)
                    .put("content", message.content)
            )
        }

        return JSONObject()
            .put("model", JARVIS_MODEL_ID)
            .put("messages", messages)
            .put("temperature", 0.7)
            .put("stream", false)
    }

    private fun extractAnswer(responseBody: String): Pair<String, String?> {
        val root = JSONObject(responseBody)
        require(root.optString("engine") == JARVIS_ENGINE_ID &&
            root.optString("model") == JARVIS_MODEL_ID) {
            "Ответ отклонён: сервер не подтвердил собственное ядро Jarvis."
        }
        val architecture = root.optJSONObject("architecture")
        val modelInfo = architecture?.let {
            val total = it.optLong("parameters_total", 0L)
            val active = it.optLong("parameters_active_estimate", 0L)
            val experts = it.optInt("experts", 1)
            val selectedExperts = it.optInt("experts_per_token", 1)
            val context = it.optInt("context_length", 0)
            val inferenceDtype = root.optString("inference_dtype")
            buildList {
                if (active > 0) add("активно ${formatCount(active)}")
                else if (total > 0) add("${formatCount(total)} параметров")
                if (experts > 1) add("MoE $selectedExperts/$experts")
                if (context > 0) add("контекст $context")
                if (inferenceDtype.isNotBlank()) add(inferenceDtype)
            }.takeIf { values -> values.isNotEmpty() }?.joinToString(" · ")
        }
        val choices = root.optJSONArray("choices")
            ?: throw IllegalStateException("В ответе API отсутствует массив choices.")
        val firstChoice = choices.optJSONObject(0)
            ?: throw IllegalStateException("API не вернул вариант ответа.")
        val message = firstChoice.optJSONObject("message")
            ?: throw IllegalStateException("В ответе API отсутствует объект message.")
        return message.optString("content").trim() to modelInfo
    }

    private fun formatCount(value: Long): String = when {
        value >= 1_000_000_000L -> String.format(Locale.US, "%.1fB", value / 1_000_000_000.0)
        value >= 1_000_000L -> String.format(Locale.US, "%.1fM", value / 1_000_000.0)
        value >= 1_000L -> String.format(Locale.US, "%.1fK", value / 1_000.0)
        else -> value.toString()
    }

    companion object {
        private const val JARVIS_ENGINE_ID = "jarvis-transformer"
        private const val JARVIS_MODEL_ID = "jarvis-own-checkpoint"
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
    private lateinit var settingsButton: Button
    private lateinit var newChatButton: Button
    private lateinit var chatsButton: Button
    private lateinit var memoryButton: Button
    private lateinit var attachButton: Button
    private lateinit var voiceButton: Button
    private lateinit var networkButton: TextView
    private var activeChatId: String = "default"
    private var speakNextResponse: Boolean = false
    private var updateDialogShown: Boolean = false
    private var textToSpeech: TextToSpeech? = null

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
        val savedChats = try {
            conversationMemory.listChats().also { conversationMemory.initializeMemory() }
        } catch (error: Exception) {
            status.text = "Не удалось открыть список чатов"
            addMessage("assistant", error.message ?: "Проверь защищённое хранилище истории.")
            emptyList()
        }
        val savedChatId = preferences.getString("active_chat_id", null)
        activeChatId = savedChats.firstOrNull { it.id == savedChatId }?.id
            ?: savedChats.firstOrNull()?.id
            ?: conversationMemory.createChat()
        preferences.edit().putString("active_chat_id", activeChatId).apply()
        textToSpeech = TextToSpeech(this) { result ->
            if (result == TextToSpeech.SUCCESS) {
                val languageResult = textToSpeech?.setLanguage(resolveSpeechLocale())
                if (languageResult == TextToSpeech.LANG_MISSING_DATA ||
                    languageResult == TextToSpeech.LANG_NOT_SUPPORTED) {
                    runOnUiThread { status.text = "Голосовой движок не поддерживает русский язык" }
                }
            }
        }
        val migrationStatus = migrateLegacyApiKey()
        restoreConversation()
        migrationStatus?.let { status.text = it }
        checkForAppUpdate()
        checkBrainHealth()
    }

    private fun startNetworkOrbRotation() {
        if (!::networkButton.isInitialized || isFinishing || isDestroyed) return
        networkButton.animate().cancel()
        networkButton.animate()
            .rotationBy(360f)
            .setDuration(14_000L)
            .setInterpolator(LinearInterpolator())
            .withEndAction {
                if (!isFinishing && !isDestroyed) startNetworkOrbRotation()
            }
            .start()
    }

    private fun showNetworkHub() {
        val actions = arrayOf(
            "Новый диалог",
            "История диалогов",
            "Автоматическая память",
            "Проверить сеть и собственное ядро",
            "Настройки подключения",
            "Голосовой ввод"
        )
        AlertDialog.Builder(this)
            .setTitle("Центр Jarvis")
            .setItems(actions) { _, selected ->
                when (selected) {
                    0 -> confirmNewChat()
                    1 -> showChatHistory()
                    2 -> showMemory()
                    3 -> checkBrainHealth()
                    4 -> showSettings()
                    5 -> startVoiceInput()
                }
            }
            .setNegativeButton("Закрыть", null)
            .show()
    }

    private fun checkBrainHealth() {
        status.text = "Проверяю соединение с ядром Jarvis…"
        executor.execute {
            var result = "Не удалось связаться с сервером Jarvis."
            var connection: HttpURLConnection? = null
            try {
                connection = (URL("$DEFAULT_JARVIS_SITE/api/health").openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 5_000
                    readTimeout = 8_000
                    useCaches = false
                    setRequestProperty("Accept", "application/json")
                }
                val code = connection.responseCode
                if (code in 200..299) {
                    val body = connection.inputStream.bufferedReader(StandardCharsets.UTF_8).use { it.readText() }
                    val health = JSONObject(body)
                    val siteReady = health.optString("site") == "online"
                    val modelReady = health.optBoolean("configured", false)
                    result = when {
                        !siteReady -> "Сервер Jarvis доступен не полностью."
                        modelReady -> "Сеть активна · собственное ядро Jarvis отвечает."
                        else -> "Сайт доступен · обученные веса собственного ядра не подключены."
                    }
                } else {
                    result = "Сервер Jarvis вернул HTTP $code."
                }
            } catch (error: Exception) {
                result = "Проверка ядра не удалась: " + (error.message ?: "ошибка соединения")
            } finally {
                connection?.disconnect()
            }
            runOnUiThread {
                if (!isFinishing && !isDestroyed) status.text = result
            }
        }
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
            val alreadyEncrypted = secureStore.get(LEGACY_PROVIDER_KEY_NAME)
            if (alreadyEncrypted.isNullOrBlank()) {
                secureStore.put(LEGACY_PROVIDER_KEY_NAME, legacyKey)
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
        window.statusBarColor = Color.rgb(7, 13, 23)
        window.navigationBarColor = Color.rgb(7, 13, 23)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(13), dp(16), dp(12))
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(10, 22, 36), Color.rgb(8, 14, 25), Color.rgb(11, 17, 29))
            )
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(2), 0, dp(12))
        }

        val brandMark = TextView(this).apply {
            text = "J"
            textSize = 24f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Color.rgb(220, 254, 255))
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(57, 148, 166), Color.rgb(25, 54, 83))
            ).apply {
                cornerRadius = dp(13).toFloat()
                setStroke(dp(1), Color.rgb(104, 207, 220))
            }
            elevation = dp(5).toFloat()
        }
        header.addView(brandMark, LinearLayout.LayoutParams(dp(42), dp(42)).apply {
            rightMargin = dp(11)
        })

        val brandCopy = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_VERTICAL
        }
        brandCopy.addView(TextView(this).apply {
            text = "JARVIS.PRO"
            textSize = 16f
            letterSpacing = 0.12f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Color.rgb(235, 246, 255))
        })
        brandCopy.addView(TextView(this).apply {
            text = "PERSONAL AI  ·  V65.2"
            textSize = 8f
            letterSpacing = 0.12f
            setTextColor(Color.rgb(112, 151, 177))
            setPadding(0, dp(3), 0, 0)
        })
        header.addView(brandCopy, LinearLayout.LayoutParams(0, dp(46), 1f))

        networkButton = TextView(this).apply {
            text = "◎"
            textSize = 23f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            contentDescription = "Открыть центр приложений и модулей Jarvis"
            setTextColor(Color.rgb(203, 250, 255))
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(42, 114, 139), Color.rgb(19, 42, 72))
            ).apply {
                shape = GradientDrawable.OVAL
                setStroke(dp(1), Color.rgb(113, 220, 232))
            }
            elevation = dp(5).toFloat()
            setOnClickListener { showNetworkHub() }
        }
        header.addView(networkButton, LinearLayout.LayoutParams(dp(42), dp(42)).apply {
            rightMargin = dp(6)
        })
        networkButton.post { startNetworkOrbRotation() }

        newChatButton = Button(this).apply {
            text = "＋"
            minWidth = 0
            minHeight = dp(42)
            contentDescription = "Новый чат"
            textSize = 19f
            setAllCaps(false)
            setTextColor(Color.rgb(207, 242, 250))
            background = panel(Color.rgb(20, 43, 62), Color.rgb(51, 91, 117), 13)
            elevation = dp(2).toFloat()
            setOnClickListener { confirmNewChat() }
        }
        header.addView(newChatButton, LinearLayout.LayoutParams(dp(43), dp(42)).apply {
            rightMargin = dp(6)
        })

        chatsButton = Button(this).apply {
            text = "Чаты"
            textSize = 9f
            setAllCaps(false)
            setTextColor(Color.rgb(183, 205, 225))
            background = panel(Color.rgb(17, 31, 48), Color.rgb(43, 64, 87), 12)
            setPadding(dp(9), 0, dp(9), 0)
            setOnClickListener { showChatHistory() }
        }
        header.addView(chatsButton, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, dp(42)
        ))
        root.addView(header)

        status = TextView(this).apply {
            text = "●   Локальная история защищена"
            textSize = 10f
            letterSpacing = 0.01f
            setTextColor(Color.rgb(149, 182, 203))
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12), 0, dp(12), 0)
            background = panel(Color.rgb(13, 28, 44), Color.rgb(34, 59, 78), 11)
        }
        root.addView(status, LinearLayout.LayoutParams(-1, dp(38)).apply {
            bottomMargin = dp(8)
        })
        status.setOnClickListener { checkBrainHealth() }

        memoryButton = Button(this).apply {
            text = "✧    АВТОМАТИЧЕСКАЯ ПАМЯТЬ"
            textSize = 9f
            letterSpacing = 0.06f
            setAllCaps(false)
            setTextColor(Color.rgb(185, 237, 241))
            background = GradientDrawable(
                GradientDrawable.Orientation.LEFT_RIGHT,
                intArrayOf(Color.rgb(18, 48, 65), Color.rgb(19, 37, 59))
            ).apply {
                cornerRadius = dp(12).toFloat()
                setStroke(dp(1), Color.rgb(45, 93, 113))
            }
            elevation = dp(2).toFloat()
            setOnClickListener { showMemory() }
        }
        root.addView(memoryButton, LinearLayout.LayoutParams(-1, dp(42)).apply {
            bottomMargin = dp(9)
        })

        messages = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(2), dp(8), dp(2), dp(12))
        }

        scrollView = ScrollView(this).apply {
            isFillViewport = true
            clipToPadding = false
            overScrollMode = View.OVER_SCROLL_NEVER
            addView(messages)
        }
        root.addView(scrollView, LinearLayout.LayoutParams(-1, 0, 1f))

        val inputRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(6), dp(6), dp(6), dp(6))
            background = panel(Color.rgb(13, 25, 41), Color.rgb(42, 64, 88), 17)
            elevation = dp(3).toFloat()
        }

        input = EditText(this).apply {
            hint = "Напиши Jarvis…"
            setHintTextColor(Color.rgb(108, 132, 156))
            setTextColor(Color.rgb(235, 245, 255))
            textSize = 13f
            maxLines = 4
            minLines = 1
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12), dp(7), dp(8), dp(7))
            background = panel(Color.rgb(8, 18, 31), Color.rgb(31, 53, 74), 12)
            setSingleLine(false)
        }
        attachButton = Button(this).apply {
            text = "Файл"
            minWidth = 0
            minHeight = dp(44)
            textSize = 8f
            setAllCaps(false)
            setTextColor(Color.rgb(173, 218, 234))
            background = panel(Color.rgb(20, 43, 61), Color.rgb(43, 76, 100), 11)
            setOnClickListener { openDocumentPicker() }
        }
        inputRow.addView(attachButton, LinearLayout.LayoutParams(dp(43), dp(48)).apply {
            rightMargin = dp(5)
        })

        voiceButton = Button(this).apply {
            text = "Голос"
            minWidth = 0
            minHeight = dp(44)
            textSize = 8f
            setAllCaps(false)
            setTextColor(Color.rgb(174, 231, 210))
            background = panel(Color.rgb(19, 47, 43), Color.rgb(43, 88, 75), 11)
            setOnClickListener { startVoiceInput() }
        }
        inputRow.addView(voiceButton, LinearLayout.LayoutParams(dp(47), dp(48)).apply {
            rightMargin = dp(6)
        })
        inputRow.addView(input, LinearLayout.LayoutParams(0, dp(48), 1f))

        sendButton = Button(this).apply {
            text = "↑"
            minWidth = 0
            minHeight = dp(44)
            textSize = 20f
            setAllCaps(false)
            setTextColor(Color.WHITE)
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(Color.rgb(75, 156, 190), Color.rgb(71, 105, 190))
            ).apply {
                cornerRadius = dp(13).toFloat()
                setStroke(dp(1), Color.rgb(116, 179, 218))
            }
            elevation = dp(3).toFloat()
            setOnClickListener { sendMessage() }
        }
        inputRow.addView(sendButton, LinearLayout.LayoutParams(dp(48), dp(48)).apply {
            leftMargin = dp(7)
        })
        root.addView(inputRow, LinearLayout.LayoutParams(-1, LinearLayout.LayoutParams.WRAP_CONTENT))

        settingsButton = Button(this).apply {
            text = "⚙   Настройки подключения модели"
            textSize = 9f
            setAllCaps(false)
            setTextColor(Color.rgb(143, 166, 188))
            background = panel(Color.rgb(12, 24, 39), Color.rgb(34, 51, 71), 12)
            setOnClickListener { showSettings() }
        }
        root.addView(settingsButton, LinearLayout.LayoutParams(-1, dp(40)).apply {
            topMargin = dp(8)
        })

        setContentView(root)
    }

    private fun restoreConversation() {
        messages.removeAllViews()
        try {
            val saved = conversationMemory.load(activeChatId)
            saved.forEach { addMessage(it.role, it.content) }

            if (saved.isEmpty()) {
                addMessage(
                    "assistant",
                    "Я готов. История диалога хранится на устройстве в зашифрованном виде. " +
                        "Подключение к ядру Jarvis настраивается отдельно."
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
            conversationMemory.append(activeChatId, ChatMessage("user", prompt))
            addMessage("user", prompt)
            input.text.clear()
        } catch (error: Exception) {
            status.text = "Не удалось сохранить сообщение"
            addMessage("assistant", error.message ?: "Ошибка защищённого хранилища.")
            return
        }

        val endpoint = preferences.getString("endpoint", DEFAULT_JARVIS_ENDPOINT).orEmpty().trim()
        val apiKey = try {
            secureStore.get(API_KEY_NAME).orEmpty()
        } catch (error: Exception) {
            status.text = "Ошибка защищённого хранилища"
            addMessage("assistant", error.message ?: "Не удалось прочитать ключ.")
            return
        }

        if (endpoint.isBlank() || apiKey.isBlank()) {
            status.text = "Ядро не подключено"
            val notice = "Сообщение сохранено. Введи личный код доступа к собственному серверу Jarvis. " +
                "Ответ будет принят только от движка jarvis-transformer с его собственным checkpoint."
            conversationMemory.append(activeChatId, ChatMessage("assistant", notice))
            addMessage("assistant", notice)
            return
        }

        requestInProgress = true
        setControlsEnabled(false)
        status.text = "Jarvis обрабатывает диалог…"

        executor.execute {
            val result = try {
                val conversation = conversationMemory.load(activeChatId)
                val recalledContext = conversationMemory.recallContext(prompt, activeChatId)
                val requestConversation = buildList {
                    add(ChatMessage("system", responseLanguageInstruction()))
                    if (recalledContext.isNotBlank()) add(ChatMessage("system", recalledContext))
                    addAll(conversation)
                }
                JarvisOwnBrainEngine(endpoint, apiKey).respond(requestConversation)
            } catch (error: Exception) {
                EngineResult.Failure(error.message ?: "Не удалось загрузить историю диалога.")
            }

            runOnUiThread {
                when (result) {
                    is EngineResult.Success -> {
                        try {
                            conversationMemory.append(activeChatId, ChatMessage("assistant", result.text))
                            addMessage("assistant", result.text)
                            status.text = result.modelInfo?.let { "Jarvis готов · $it" }
                                ?: "Готов • диалог сохранён"
                            if (speakNextResponse) {
                                textToSpeech?.setLanguage(resolveSpeechLocale(result.text))
                                textToSpeech?.speak(result.text, TextToSpeech.QUEUE_FLUSH, null, "jarvis-answer")
                                speakNextResponse = false
                            }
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
                        val failureText = "Не удалось получить ответ: ${result.message}"
                        try { conversationMemory.append(activeChatId, ChatMessage("assistant", failureText)) } catch (_: Exception) {}
                        addMessage("assistant", failureText)
                        status.text = "Ошибка запроса"
                        if (speakNextResponse) {
                            textToSpeech?.speak(result.message, TextToSpeech.QUEUE_FLUSH, null, "jarvis-error")
                            speakNextResponse = false
                        }
                    }
                }

                requestInProgress = false
                setControlsEnabled(true)
                scrollToBottom()
            }
        }
    }


    private fun preferredResponseLanguage(): String {
        return preferences.getString("response_language", "auto")
            ?.takeIf { it in setOf("auto", "ru", "en", "fr", "tr") }
            ?: "auto"
    }

    private fun localeForLanguage(language: String): Locale = when (language) {
        "ru" -> Locale("ru", "RU")
        "en" -> Locale("en", "US")
        "fr" -> Locale("fr", "FR")
        "tr" -> Locale("tr", "TR")
        else -> {
            val device = Locale.getDefault()
            if (device.language in setOf("ru", "en", "fr", "tr")) device else Locale("ru", "RU")
        }
    }

    private fun resolveSpeechLocale(text: String? = null): Locale {
        val selected = preferredResponseLanguage()
        if (selected != "auto") return localeForLanguage(selected)
        val value = text.orEmpty()
        val inferred = when {
            Regex("[А-Яа-яЁё]").containsMatchIn(value) -> "ru"
            Regex("[çğıöşü]", RegexOption.IGNORE_CASE).containsMatchIn(value) ||
                Regex("\\b(merhaba|evet|hayır|için|değil|lütfen|teşekkürler)\\b", RegexOption.IGNORE_CASE).containsMatchIn(value) -> "tr"
            Regex("[àâçéèêëîïôùûüÿœæ]", RegexOption.IGNORE_CASE).containsMatchIn(value) ||
                Regex("\\b(bonjour|merci|avec|pour|vous|nous)\\b", RegexOption.IGNORE_CASE).containsMatchIn(value) -> "fr"
            value.isNotBlank() -> "en"
            else -> "auto"
        }
        return localeForLanguage(inferred)
    }

    private fun responseLanguageInstruction(): String = when (preferredResponseLanguage()) {
        "ru" -> "Отвечай на русском языке. Пиши естественно, грамотно и идиоматично."
        "en" -> "Answer in natural, grammatically correct English. Prefer idiomatic phrasing."
        "fr" -> "Réponds en français naturel et correct, avec des tournures idiomatiques."
        "tr" -> "Doğal, dilbilgisi doğru ve akıcı Türkçe kullanarak cevap ver."
        else -> "Определи язык последнего сообщения пользователя и отвечай на нём. Поддерживай русский, английский, французский и турецкий, не смешивай их без просьбы."
    }

    private fun checkForAppUpdate() {
        Thread {
            val update = try {
                val versionUrl = URL(DEFAULT_JARVIS_ENDPOINT.substringBeforeLast("/") + "/version")
                val connection = versionUrl.openConnection() as HttpURLConnection
                connection.requestMethod = "GET"
                connection.connectTimeout = 5_000
                connection.readTimeout = 5_000
                connection.setRequestProperty("Accept", "application/json")
                try {
                    if (connection.responseCode !in 200..299) null
                    else {
                        val payload = connection.inputStream.bufferedReader(StandardCharsets.UTF_8).use { it.readText() }
                        val manifest = JSONObject(payload)
                        val androidClient = manifest.optJSONObject("clients")?.optJSONObject("android")
                        val latestCode = androidClient?.optInt("versionCode", BuildConfig.VERSION_CODE)
                            ?: BuildConfig.VERSION_CODE
                        val latestName = androidClient?.optString("versionName", BuildConfig.VERSION_NAME)
                            ?: BuildConfig.VERSION_NAME
                        if (latestCode > BuildConfig.VERSION_CODE) latestName else null
                    }
                } finally {
                    connection.disconnect()
                }
            } catch (_: Exception) {
                null
            }

            if (!update.isNullOrBlank()) {
                runOnUiThread {
                    if (isFinishing || isDestroyed || updateDialogShown) return@runOnUiThread
                    updateDialogShown = true
                    AlertDialog.Builder(this)
                        .setTitle("Доступна новая версия Jarvis")
                        .setMessage("Установлена версия " + BuildConfig.VERSION_NAME + ". Доступна версия " + update + ". APK скачивается с сайта Jarvis; установку подтвердит Android.")
                        .setPositiveButton("Скачать APK") { _, _ ->
                            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(DEFAULT_JARVIS_SITE + "/downloads/android")))
                        }
                        .setNegativeButton("Позже", null)
                        .show()
                }
            }
        }.start()
    }

    private fun showSettings() {
        val form = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 8, 24, 4)
        }

        val endpointInput = EditText(this).apply {
            hint = "Адрес сервера Jarvis"
            setSingleLine(true)
            setText(preferences.getString("endpoint", DEFAULT_JARVIS_ENDPOINT))
        }
        val keyInput = EditText(this).apply {
            hint = "Личный код доступа Jarvis (не ключ модели)"
            setSingleLine(true)
            inputType = 0x00000081
        }
        val languageLabel = TextView(this).apply {
            text = "Язык ответов и распознавания речи"
            textSize = 13f
            setTextColor(Color.rgb(205, 222, 237))
            setPadding(0, dp(12), 0, dp(5))
        }
        val languageCodes = listOf("auto", "ru", "en", "fr", "tr")
        val languageOptions = listOf(
            "Автоматически",
            "Русский",
            "English",
            "Français",
            "Türkçe"
        )
        val languageSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_item,
                languageOptions
            ).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
            setSelection(languageCodes.indexOf(preferredResponseLanguage()).coerceAtLeast(0))
        }

        form.addView(endpointInput)
        form.addView(keyInput)
        form.addView(languageLabel)
        form.addView(languageSpinner)

        val dialog = AlertDialog.Builder(this)
            .setTitle("Подключение к ядру Jarvis")
            .setMessage(
                "Здесь нужен личный код доступа к собственному ядру Jarvis. Отдельный ключ ИИ-провайдера не используется. " +
                    "Код на телефоне сохраняется в Android Keystore."
            )
            .setView(form)
            .setPositiveButton("Сохранить", null)
            .setNeutralButton("Удалить ключ", null)
            .setNegativeButton("Отмена", null)
            .create()

        dialog.setOnShowListener {
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val endpoint = endpointInput.text.toString().trim()
                val newKey = keyInput.text.toString()

                try {
                    JarvisOwnBrainEngine.validateEndpoint(endpoint)
                    require(newKey.isNotBlank() || !secureStore.get(API_KEY_NAME).isNullOrBlank()) {
                        "Введи личный код доступа Jarvis. Это не API-ключ модели."
                    }
                    if (newKey.isNotBlank()) secureStore.put(API_KEY_NAME, newKey)

                    val selectedLanguage = languageCodes[languageSpinner.selectedItemPosition.coerceIn(languageCodes.indices)]
                    preferences.edit()
                        .putString("endpoint", endpoint)
                        .putString("response_language", selectedLanguage)
                        .remove("model")
                        .apply()
                    textToSpeech?.setLanguage(resolveSpeechLocale())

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

    private fun showChatHistory() {
        val chats = conversationMemory.listChats()
        if (chats.isEmpty()) {
            status.text = "История пока пуста"
            return
        }
        val labels = listOf("⌕  Поиск по содержимому всех диалогов") + chats.map { chat ->
            val date = java.text.SimpleDateFormat("dd.MM HH:mm", Locale.getDefault())
                .format(java.util.Date(chat.updatedAt))
            "${chat.title}  ·  $date"
        }
        AlertDialog.Builder(this)
            .setTitle("История диалогов")
            .setItems(labels.toTypedArray()) { _, which ->
                if (which == 0) {
                    showHistorySearch()
                } else {
                    activeChatId = chats[which - 1].id
                    preferences.edit().putString("active_chat_id", activeChatId).apply()
                    restoreConversation()
                    status.text = "Открыт диалог: ${chats[which - 1].title}"
                }
            }
            .setNeutralButton("Удалить текущий") { _, _ -> confirmDeleteCurrentChat() }
            .setNegativeButton("Закрыть", null)
            .show()
    }

    private fun showMemory() {
        val facts = conversationMemory.memoryFacts()
        val text = if (facts.isEmpty()) {
            "Автопамять пока формируется. Jarvis будет сохранять устойчивые предпочтения, решения и детали проектов из следующих диалогов.\n\nЛичная история остаётся на устройстве в зашифрованном виде."
        } else {
            facts.take(18).joinToString("\n\n") { fact ->
                val kind = when (fact.category) {
                    "preference" -> "ПРЕДПОЧТЕНИЕ"
                    "workflow" -> "РЕШЕНИЕ / ПРОЦЕСС"
                    else -> "ПРОЕКТ"
                }
                "[$kind] ${fact.text}" +
                    if (fact.occurrences > 1) "\nПовторялось: ${fact.occurrences}" else ""
            } + "\n\nВсего фактов: ${facts.size}. Хранение зашифровано на этом устройстве."
        }
        AlertDialog.Builder(this)
            .setTitle("Автоматическая память Jarvis")
            .setMessage(text)
            .setPositiveButton("Найти прошлый чат") { _, _ -> showHistorySearch() }
            .setNeutralButton("Управление фактами") { _, _ -> showMemoryFactList() }
            .setNegativeButton("Закрыть", null)
            .show()
    }

    private fun showMemoryFactList() {
        val facts = conversationMemory.memoryFacts()
        if (facts.isEmpty()) {
            showMemory()
            return
        }
        val labels = facts.map { fact ->
            val category = when (fact.category) {
                "preference" -> "Предпочтение"
                "workflow" -> "Решение"
                else -> "Проект"
            }
            "$category · ${fact.text.take(72)}"
        }.toTypedArray()
        AlertDialog.Builder(this)
            .setTitle("Факты автопамяти · выбери для удаления")
            .setItems(labels) { _, which ->
                val selected = facts[which]
                AlertDialog.Builder(this)
                    .setTitle("Удалить факт?")
                    .setMessage(selected.text)
                    .setNegativeButton("Оставить", null)
                    .setPositiveButton("Удалить") { _, _ ->
                        conversationMemory.removeMemoryFact(selected.id)
                        status.text = "Факт удалён из автопамяти"
                        showMemory()
                    }
                    .show()
            }
            .setNeutralButton("Очистить всё") { _, _ ->
                AlertDialog.Builder(this)
                    .setTitle("Очистить автопамять?")
                    .setMessage("Сохранённые диалоги останутся нетронутыми.")
                    .setNegativeButton("Отмена", null)
                    .setPositiveButton("Очистить") { _, _ ->
                        conversationMemory.clearMemory()
                        status.text = "Автоматическая память очищена"
                    }
                    .show()
            }
            .setNegativeButton("Закрыть", null)
            .show()
    }

    private fun showHistorySearch() {
        val searchInput = EditText(this).apply {
            hint = "Проект, тема или фраза из переписки"
            setSingleLine(true)
            setPadding(20, 14, 20, 14)
            setTextColor(Color.WHITE)
            setHintTextColor(Color.rgb(123, 140, 160))
            background = rounded(Color.rgb(24, 35, 51), 14)
        }
        AlertDialog.Builder(this)
            .setTitle("Вспомнить прошлый разговор")
            .setMessage("Поиск выполняется по названиям и содержимому сохранённых чатов.")
            .setView(searchInput)
            .setNegativeButton("Отмена", null)
            .setPositiveButton("Найти", null)
            .create().also { dialog ->
                dialog.setOnShowListener {
                    dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                        val query = searchInput.text.toString().trim()
                        if (query.length < 2) {
                            searchInput.error = "Введи хотя бы два символа."
                            return@setOnClickListener
                        }
                        val matches = conversationMemory.searchChats(query)
                        dialog.dismiss()
                        if (matches.isEmpty()) {
                            status.text = "Подходящих прошлых диалогов не найдено"
                            return@setOnClickListener
                        }
                        val labels = matches.map { chat ->
                            val date = java.text.SimpleDateFormat("dd.MM HH:mm", Locale.getDefault())
                                .format(java.util.Date(chat.updatedAt))
                            "${chat.title} · $date"
                        }.toTypedArray()
                        AlertDialog.Builder(this)
                            .setTitle("Найдено: ${matches.size}")
                            .setItems(labels) { _, index ->
                                activeChatId = matches[index].id
                                preferences.edit().putString("active_chat_id", activeChatId).apply()
                                restoreConversation()
                                status.text = "Вспомнили диалог: ${matches[index].title}"
                            }
                            .setNegativeButton("Закрыть", null)
                            .show()
                    }
                }
            }.show()
    }

    private fun confirmDeleteCurrentChat() {
        AlertDialog.Builder(this)
            .setTitle("Удалить текущий диалог?")
            .setMessage("Этот диалог будет удалён с устройства. Остальные чаты останутся.")
            .setNegativeButton("Отмена", null)
            .setPositiveButton("Удалить") { _, _ ->
                try {
                    conversationMemory.deleteChat(activeChatId)
                    activeChatId = conversationMemory.listChats().firstOrNull()?.id
                        ?: conversationMemory.createChat()
                    preferences.edit().putString("active_chat_id", activeChatId).apply()
                    restoreConversation()
                    status.text = "Диалог удалён"
                } catch (error: Exception) {
                    status.text = "Не удалось удалить диалог"
                    addMessage("assistant", error.message ?: "Ошибка удаления истории.")
                }
            }
            .show()
    }

    private fun confirmNewChat() {
        if (requestInProgress) return
        AlertDialog.Builder(this)
            .setTitle("Создать новый диалог?")
            .setMessage("Текущая переписка останется в истории и её можно будет открыть позже.")
            .setNegativeButton("Отмена", null)
            .setPositiveButton("Создать") { _, _ ->
                try {
                    activeChatId = conversationMemory.createChat()
                    preferences.edit().putString("active_chat_id", activeChatId).apply()
                    messages.removeAllViews()
                    addMessage("assistant", "Новый диалог начат. Предыдущие чаты сохранены в истории.")
                    status.text = "Новый диалог"
                } catch (error: Exception) {
                    status.text = "Не удалось создать диалог"
                    addMessage("assistant", error.message ?: "Ошибка создания диалога.")
                }
            }
            .show()
    }

    private fun openDocumentPicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        try {
            startActivityForResult(intent, REQUEST_DOCUMENT)
        } catch (_: Exception) {
            status.text = "Не удалось открыть выбор файлов"
        }
    }

    private fun startVoiceInput() {
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, resolveSpeechLocale().toLanguageTag())
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, resolveSpeechLocale().toLanguageTag())
            putExtra(RecognizerIntent.EXTRA_PROMPT, "Говори с Jarvis")
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
        }
        try {
            startActivityForResult(intent, REQUEST_VOICE)
        } catch (_: Exception) {
            status.text = "Голосовой ввод недоступен на этом устройстве"
        }
    }

    private fun readLimited(uri: android.net.Uri, maxBytes: Int): ByteArray {
        val output = ByteArrayOutputStream()
        contentResolver.openInputStream(uri).use { inputStream ->
            requireNotNull(inputStream) { "Не удалось открыть файл." }
            val buffer = ByteArray(8192)
            var total = 0
            while (true) {
                val count = inputStream.read(buffer)
                if (count < 0) break
                total += count
                require(total <= maxBytes) { "Файл больше 500 КБ. Добавь меньший текстовый файл." }
                output.write(buffer, 0, count)
            }
        }
        return output.toByteArray()
    }

    private fun displayName(uri: android.net.Uri): String {
        var result = "document.txt"
        val cursor: Cursor? = contentResolver.query(
            uri,
            arrayOf(OpenableColumns.DISPLAY_NAME),
            null,
            null,
            null
        )
        cursor?.use {
            if (it.moveToFirst()) {
                val index = it.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (index >= 0) result = it.getString(index) ?: result
            }
        }
        return result
    }

    @Deprecated("Retained for API 26 compatibility with the system document and speech pickers.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK || data == null) return

        when (requestCode) {
            REQUEST_DOCUMENT -> {
                val uri = data.data ?: return
                try {
                    val name = displayName(uri)
                    val mime = contentResolver.getType(uri).orEmpty()
                    require(mime.startsWith("text/") ||
                        mime in setOf("application/json", "application/xml", "application/javascript")) {
                        "Пока поддерживаются текстовые файлы, JSON и XML. Для PDF/DOCX нужен отдельный обработчик."
                    }
                    val content = String(readLimited(uri, MAX_ATTACHMENT_BYTES), StandardCharsets.UTF_8)
                    require(!content.contains('\u0000')) { "Файл не является обычным текстом." }
                    input.setText("Проанализируй прикреплённый файл: $name\n\n$content")
                    input.setSelection(input.text.length)
                    status.text = "Файл добавлен: $name"
                } catch (error: Exception) {
                    status.text = error.message ?: "Не удалось прочитать файл."
                }
            }
            REQUEST_VOICE -> {
                val spoken = data.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)
                    ?.firstOrNull()
                    ?.trim()
                    .orEmpty()
                if (spoken.isNotBlank()) {
                    input.setText(spoken)
                    input.setSelection(input.text.length)
                    speakNextResponse = true
                    sendMessage()
                } else {
                    status.text = "Не удалось распознать речь"
                }
            }
        }
    }

    private fun addMessage(role: String, text: String) {
        val isUser = role == "user"
        val messageColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = if (isUser) Gravity.END else Gravity.START
            setPadding(0, dp(1), 0, dp(1))
        }

        val sender = TextView(this).apply {
            this.text = if (isUser) "ВЫ" else "✦  JARVIS.PRO  ·  V65.2"
            textSize = 9f
            letterSpacing = 0.10f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(if (isUser) Color.rgb(132, 170, 219) else Color.rgb(129, 218, 225))
            setPadding(dp(5), 0, dp(5), dp(5))
            gravity = if (isUser) Gravity.END else Gravity.START
        }
        messageColumn.addView(sender, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        val bubble = TextView(this).apply {
            this.text = text
            textSize = 13.5f
            setTextColor(if (isUser) Color.rgb(237, 245, 255) else Color.rgb(222, 237, 249))
            setPadding(dp(15), dp(13), dp(15), dp(13))
            background = GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                if (isUser) intArrayOf(Color.rgb(29, 61, 105), Color.rgb(20, 42, 75))
                else intArrayOf(Color.rgb(18, 38, 57), Color.rgb(12, 27, 43))
            ).apply {
                cornerRadius = dp(17).toFloat()
                setStroke(
                    dp(1),
                    if (isUser) Color.rgb(65, 103, 153) else Color.rgb(46, 83, 106)
                )
            }
            setLineSpacing(dp(3).toFloat(), 1.04f)
            setTextIsSelectable(true)
            gravity = Gravity.START
        }
        val screenWidth = resources.displayMetrics.widthPixels
        val horizontalPadding = dp(44)
        val bubbleWidth = if (isUser) {
            (screenWidth * 0.84f).toInt().coerceAtMost(screenWidth - horizontalPadding)
        } else {
            LinearLayout.LayoutParams.MATCH_PARENT
        }
        messageColumn.addView(bubble, LinearLayout.LayoutParams(
            bubbleWidth,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        val params = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            bottomMargin = dp(11)
            leftMargin = dp(2)
            rightMargin = dp(2)
        }
        messages.addView(messageColumn, params)
        messageColumn.alpha = 0f
        messageColumn.translationY = dp(4).toFloat()
        messageColumn.animate().alpha(1f).translationY(0f).setDuration(180L).start()
        scrollToBottom()
    }

    private fun setControlsEnabled(enabled: Boolean) {
        input.isEnabled = enabled
        sendButton.isEnabled = enabled
        attachButton.isEnabled = enabled
        voiceButton.isEnabled = enabled
        chatsButton.isEnabled = enabled
        memoryButton.isEnabled = enabled
        settingsButton.isEnabled = enabled
        newChatButton.isEnabled = enabled
        sendButton.alpha = if (enabled) 1f else 0.55f
    }

    private fun scrollToBottom() {
        if (::scrollView.isInitialized) {
            scrollView.post { scrollView.fullScroll(View.FOCUS_DOWN) }
        }
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density + 0.5f).toInt()

    private fun panel(color: Int, borderColor: Int, radiusDp: Int): GradientDrawable {
        return GradientDrawable().apply {
            setColor(color)
            cornerRadius = dp(radiusDp).toFloat()
            setStroke(dp(1), borderColor)
        }
    }

    private fun rounded(color: Int, radiusDp: Int): GradientDrawable {
        return GradientDrawable().apply {
            setColor(color)
            cornerRadius = dp(radiusDp).toFloat()
        }
    }

    override fun onDestroy() {
        if (::networkButton.isInitialized) networkButton.animate().cancel()
        executor.shutdownNow()
        textToSpeech?.stop()
        textToSpeech?.shutdown()
        super.onDestroy()
    }

    private companion object {
        const val API_KEY_NAME = "jarvis.access_code.v1"
        const val LEGACY_PROVIDER_KEY_NAME = "provider.api_key.v1"
        const val DEFAULT_JARVIS_ENDPOINT = "https://jarvis-web-uc99.onrender.com/api/chat"
        const val DEFAULT_JARVIS_SITE = "https://jarvis-web-uc99.onrender.com"
        const val REQUEST_DOCUMENT = 7101
        const val REQUEST_VOICE = 7102
        const val MAX_ATTACHMENT_BYTES = 500 * 1024
    }
}
