package com.pruffyfy.jarvis

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SpeechTextTest {

    @Test
    fun detectsRussianAndEnglishText() {
        assertEquals("ru-RU", SpeechText.languageTagFor("Привет, Jarvis!"))
        assertEquals("en-US", SpeechText.languageTagFor("Hello, Jarvis!"))
        assertEquals("de-DE", SpeechText.languageTagFor("12345", "de-DE"))
    }

    @Test
    fun keepsShortTextAsOneUtterance() {
        assertEquals(
            listOf("Jarvis готов ответить."),
            SpeechText.splitForSpeech("  Jarvis готов ответить.  ")
        )
    }

    @Test
    fun splitsLongTextAtWordBoundariesWithoutLosingContent() {
        val source = ("слово ".repeat(80)).trim()
        val chunks = SpeechText.splitForSpeech(source, maxChars = 64)

        assertTrue(chunks.size > 1)
        assertTrue(chunks.all { it.length <= 64 })
        assertEquals(source.replace(Regex("\\s+"), " "), chunks.joinToString(" "))
    }

    @Test
    fun doesNotSplitEmojiSurrogatePairs() {
        val emoji = "😀"
        val source = ("слово ".repeat(10) + emoji + " " + "текст ".repeat(10)).trim()
        val chunks = SpeechText.splitForSpeech(source, maxChars = 40)

        assertTrue(chunks.all { chunk ->
            chunk.none { Character.isHighSurrogate(it) } ||
                chunk.count { Character.isHighSurrogate(it) } ==
                chunk.count { Character.isLowSurrogate(it) }
        })
        assertEquals(
            source.replace(Regex("\\s+"), " "),
            chunks.joinToString(" ")
        )
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsUnreasonablySmallChunkLimit() {
        SpeechText.splitForSpeech("some text", maxChars = 8)
    }
}
