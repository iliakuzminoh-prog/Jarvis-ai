package com.pruffyfy.jarvis

import java.util.Locale

/**
 * Small deterministic helpers shared by Android speech output and JVM tests.
 */
internal object SpeechText {
    fun languageTagFor(text: String, fallbackTag: String = Locale.getDefault().toLanguageTag()): String {
        var cyrillicLetters = 0
        var latinLetters = 0

        text.codePoints().forEach { codePoint ->
            if (!Character.isLetter(codePoint)) return@forEach
            when (Character.UnicodeScript.of(codePoint)) {
                Character.UnicodeScript.CYRILLIC -> cyrillicLetters++
                Character.UnicodeScript.LATIN -> latinLetters++
                else -> Unit
            }
        }

        return when {
            cyrillicLetters > 0 && cyrillicLetters >= latinLetters -> "ru-RU"
            latinLetters > 0 -> "en-US"
            fallbackTag.isNotBlank() -> fallbackTag
            else -> "en-US"
        }
    }

    /**
     * Splits long text into speakable pieces without dropping words or cutting surrogate pairs.
     */
    fun splitForSpeech(text: String, maxChars: Int = DEFAULT_MAX_CHARS): List<String> {
        require(maxChars >= MIN_CHUNK_CHARS) {
            "maxChars must be at least $MIN_CHUNK_CHARS"
        }

        val source = text.trim()
        if (source.isEmpty()) return emptyList()
        if (source.length <= maxChars) return listOf(source)

        val result = ArrayList<String>()
        var start = 0

        while (start < source.length) {
            while (start < source.length && source[start].isWhitespace()) start++
            if (start >= source.length) break

            var end = (start + maxChars).coerceAtMost(source.length)
            if (end < source.length) {
                val whitespace = source.lastIndexOf(' ', end)
                val newline = source.lastIndexOf('\n', end)
                val boundary = maxOf(whitespace, newline)
                if (boundary > start) end = boundary
            }

            // Do not split a UTF-16 surrogate pair between its two code units.
            if (end < source.length && end > start &&
                Character.isHighSurrogate(source[end - 1]) &&
                Character.isLowSurrogate(source[end])
            ) {
                end--
            }

            if (end <= start) end = (start + maxChars).coerceAtMost(source.length)

            val chunk = source.substring(start, end).trim()
            if (chunk.isNotEmpty()) result.add(chunk)
            start = end
        }

        return result
    }

    private const val DEFAULT_MAX_CHARS = 3_000
    private const val MIN_CHUNK_CHARS = 32
}
