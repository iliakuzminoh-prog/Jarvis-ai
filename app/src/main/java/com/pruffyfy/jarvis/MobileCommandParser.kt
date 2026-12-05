package com.pruffyfy.jarvis

/**
 * Deterministic Android commands that can be handled on the phone without a model connection.
 *
 * The parser deliberately recognizes a small, explicit command vocabulary. Unknown requests
 * continue through the normal assistant path instead of being guessed as phone actions.
 */
internal enum class DeviceNavigationAction(val minimumApi: Int) {
    HOME(16),
    BACK(16),
    RECENTS(16),
    NOTIFICATIONS(16),
    QUICK_SETTINGS(17),
    POWER_DIALOG(21),
    SPLIT_SCREEN(30),
    LOCK_SCREEN(28),
    TAKE_SCREENSHOT(28)
}

internal enum class DeviceSettingsPage {
    WIFI,
    BLUETOOTH,
    LOCATION,
    DISPLAY,
    SOUND,
    NOTIFICATIONS,
    BATTERY
}

internal sealed class MobileCommand {
    data class NavigateSystem(val action: DeviceNavigationAction) : MobileCommand()
    data class OpenSystemSettings(val page: DeviceSettingsPage) : MobileCommand()
    data class SetTimer(val seconds: Int) : MobileCommand()
    data class SetAlarm(val hour: Int, val minute: Int) : MobileCommand()
    data class DialNumber(val number: String) : MobileCommand()
    data class SearchWeb(val query: String) : MobileCommand()
    data class OpenWebsite(val address: String) : MobileCommand()
    data class OpenApplication(val name: String) : MobileCommand()
    object BatteryStatus : MobileCommand()
}

internal object MobileCommandParser {
    private val russianTimer = Regex(
        "^(?:поставь\\s+)?таймер\\s+(?:на|через)\\s+(\\d{1,4})\\s*" +
            "(секунд(?:у|ы)?|сек|минут(?:у|ы)?|мин|час(?:а|ов)?|ч)$",
        RegexOption.IGNORE_CASE
    )
    private val englishTimer = Regex(
        "^set\\s+(?:a\\s+)?timer\\s+(?:for|in)\\s+(\\d{1,4})\\s*" +
            "(seconds?|secs?|minutes?|mins?|hours?|hrs?)$",
        RegexOption.IGNORE_CASE
    )
    private val russianAlarm = Regex(
        "^(?:(?:поставь|установи)\\s+)?будильник\\s+(?:на|в)\\s+" +
            "(\\d{1,2})(?::(\\d{2}))?\\s*(утра|вечера)?$",
        RegexOption.IGNORE_CASE
    )
    private val englishAlarm = Regex(
        "^(?:set\\s+)?alarm\\s+(?:for|at)\\s+" +
            "(\\d{1,2})(?::(\\d{2}))?\\s*(am|pm)?$",
        RegexOption.IGNORE_CASE
    )
    private val dialNumber = Regex(
        "^(?:позвони|набери|call|dial)\\s+([0-9+().,\\-\\s]{3,30})$",
        RegexOption.IGNORE_CASE
    )
    private val russianSearch = Regex(
        "^(?:найди(?:\\s+в\\s+интернете)?|поищи(?:\\s+в\\s+интернете)?|" +
            "поиск(?:\\s+в\\s+интернете)?)\\s+(.+)$",
        RegexOption.IGNORE_CASE
    )
    private val englishSearch = Regex(
        "^search(?:\\s+the\\s+web)?\\s+for\\s+(.+)$",
        RegexOption.IGNORE_CASE
    )
    private val openCommand = Regex(
        "^(?:открой(?:\\s+(?:приложение|сайт))?|запусти(?:\\s+приложение)?|" +
            "open(?:\\s+(?:app|website))?)\\s+(.+)$",
        RegexOption.IGNORE_CASE
    )
    private val batteryCommand = Regex(
        "^(?:(?:покажи|проверь|посмотри|check|show)\\s+)?(?:заряд(?:\\s+батареи)?|" +
            "уровень\\s+батареи|сколько\\s+заряда|battery(?:\\s+status|\\s+level)?)$",
        RegexOption.IGNORE_CASE
    )
    private val navigationCommands = mapOf(
        "домой" to DeviceNavigationAction.HOME,
        "на главный экран" to DeviceNavigationAction.HOME,
        "перейди на главный экран" to DeviceNavigationAction.HOME,
        "go home" to DeviceNavigationAction.HOME,
        "home" to DeviceNavigationAction.HOME,
        "назад" to DeviceNavigationAction.BACK,
        "вернись назад" to DeviceNavigationAction.BACK,
        "go back" to DeviceNavigationAction.BACK,
        "back" to DeviceNavigationAction.BACK,
        "последние приложения" to DeviceNavigationAction.RECENTS,
        "открой последние приложения" to DeviceNavigationAction.RECENTS,
        "покажи последние приложения" to DeviceNavigationAction.RECENTS,
        "recent apps" to DeviceNavigationAction.RECENTS,
        "show recents" to DeviceNavigationAction.RECENTS,
        "уведомления" to DeviceNavigationAction.NOTIFICATIONS,
        "открой уведомления" to DeviceNavigationAction.NOTIFICATIONS,
        "покажи уведомления" to DeviceNavigationAction.NOTIFICATIONS,
        "notifications" to DeviceNavigationAction.NOTIFICATIONS,
        "open notifications" to DeviceNavigationAction.NOTIFICATIONS,
        "быстрые настройки" to DeviceNavigationAction.QUICK_SETTINGS,
        "открой быстрые настройки" to DeviceNavigationAction.QUICK_SETTINGS,
        "шторка быстрых настроек" to DeviceNavigationAction.QUICK_SETTINGS,
        "quick settings" to DeviceNavigationAction.QUICK_SETTINGS,
        "open quick settings" to DeviceNavigationAction.QUICK_SETTINGS,
        "заблокируй экран" to DeviceNavigationAction.LOCK_SCREEN,
        "заблокируй телефон" to DeviceNavigationAction.LOCK_SCREEN,
        "заблокируй устройство" to DeviceNavigationAction.LOCK_SCREEN,
        "lock screen" to DeviceNavigationAction.LOCK_SCREEN,
        "lock phone" to DeviceNavigationAction.LOCK_SCREEN,
        "открой меню питания" to DeviceNavigationAction.POWER_DIALOG,
        "покажи меню питания" to DeviceNavigationAction.POWER_DIALOG,
        "открой меню выключения" to DeviceNavigationAction.POWER_DIALOG,
        "power menu" to DeviceNavigationAction.POWER_DIALOG,
        "open power menu" to DeviceNavigationAction.POWER_DIALOG,
        "сделай скриншот" to DeviceNavigationAction.TAKE_SCREENSHOT,
        "сделай снимок экрана" to DeviceNavigationAction.TAKE_SCREENSHOT,
        "сними экран" to DeviceNavigationAction.TAKE_SCREENSHOT,
        "take screenshot" to DeviceNavigationAction.TAKE_SCREENSHOT,
        "take a screenshot" to DeviceNavigationAction.TAKE_SCREENSHOT,
        "screenshot" to DeviceNavigationAction.TAKE_SCREENSHOT,
        "включи разделенный экран" to DeviceNavigationAction.SPLIT_SCREEN,
        "открой разделенный экран" to DeviceNavigationAction.SPLIT_SCREEN,
        "разделенный экран" to DeviceNavigationAction.SPLIT_SCREEN,
        "split screen" to DeviceNavigationAction.SPLIT_SCREEN,
        "enable split screen" to DeviceNavigationAction.SPLIT_SCREEN
    )

    private val settingsCommands = mapOf(
        "открой настройки wifi" to DeviceSettingsPage.WIFI,
        "открой настройки wi-fi" to DeviceSettingsPage.WIFI,
        "настройки wifi" to DeviceSettingsPage.WIFI,
        "wifi settings" to DeviceSettingsPage.WIFI,
        "open wifi settings" to DeviceSettingsPage.WIFI,
        "открой настройки bluetooth" to DeviceSettingsPage.BLUETOOTH,
        "открой настройки блютуз" to DeviceSettingsPage.BLUETOOTH,
        "настройки bluetooth" to DeviceSettingsPage.BLUETOOTH,
        "bluetooth settings" to DeviceSettingsPage.BLUETOOTH,
        "open bluetooth settings" to DeviceSettingsPage.BLUETOOTH,
        "открой настройки геолокации" to DeviceSettingsPage.LOCATION,
        "открой настройки местоположения" to DeviceSettingsPage.LOCATION,
        "настройки геолокации" to DeviceSettingsPage.LOCATION,
        "location settings" to DeviceSettingsPage.LOCATION,
        "open location settings" to DeviceSettingsPage.LOCATION,
        "открой настройки экрана" to DeviceSettingsPage.DISPLAY,
        "открой настройки дисплея" to DeviceSettingsPage.DISPLAY,
        "настройки дисплея" to DeviceSettingsPage.DISPLAY,
        "display settings" to DeviceSettingsPage.DISPLAY,
        "open display settings" to DeviceSettingsPage.DISPLAY,
        "открой настройки звука" to DeviceSettingsPage.SOUND,
        "настройки звука" to DeviceSettingsPage.SOUND,
        "sound settings" to DeviceSettingsPage.SOUND,
        "open sound settings" to DeviceSettingsPage.SOUND,
        "открой настройки уведомлений" to DeviceSettingsPage.NOTIFICATIONS,
        "настройки уведомлений" to DeviceSettingsPage.NOTIFICATIONS,
        "notification settings" to DeviceSettingsPage.NOTIFICATIONS,
        "open notification settings" to DeviceSettingsPage.NOTIFICATIONS,
        "открой настройки энергосбережения" to DeviceSettingsPage.BATTERY,
        "настройки энергосбережения" to DeviceSettingsPage.BATTERY,
        "battery saver settings" to DeviceSettingsPage.BATTERY
    )

    private val domainLike = Regex(
        "^(?:https?://)?(?:www\\.)?[a-z0-9-]+(?:\\.[a-z0-9-]+)+" +
            "(?::[0-9]{1,5})?(?:/[^\\s]*)?$",
        RegexOption.IGNORE_CASE
    )

    fun parse(input: String): MobileCommand? {
        val text = input.trim()
            .replace(Regex("\\s+"), " ")
            .trimEnd('.', '!', '?', ' ')
        if (text.isBlank()) return null

        navigationCommands[text.lowercase()]?.let {
            return MobileCommand.NavigateSystem(it)
        }
        settingsCommands[text.lowercase()]?.let {
            return MobileCommand.OpenSystemSettings(it)
        }

        russianTimer.matchEntire(text)?.let { return parseTimer(it.groupValues[1], it.groupValues[2]) }
        englishTimer.matchEntire(text)?.let { return parseTimer(it.groupValues[1], it.groupValues[2]) }

        russianAlarm.matchEntire(text)?.let {
            return parseAlarm(it.groupValues[1], it.groupValues[2], it.groupValues[3])
        }
        englishAlarm.matchEntire(text)?.let {
            return parseAlarm(it.groupValues[1], it.groupValues[2], it.groupValues[3])
        }

        dialNumber.matchEntire(text)?.let { match ->
            val raw = match.groupValues[1].trim()
            val compact = raw.filter { it.isDigit() || it == '+' }
            val digitCount = compact.count(Char::isDigit)
            val plusIsValid = compact.count { it == '+' } <= 1 &&
                (!compact.contains('+') || compact.startsWith('+'))
            if (digitCount in 3..20 && plusIsValid) {
                return MobileCommand.DialNumber(compact)
            }
        }

        russianSearch.matchEntire(text)?.let {
            return safeSearch(it.groupValues[1])
        }
        englishSearch.matchEntire(text)?.let {
            return safeSearch(it.groupValues[1])
        }

        openCommand.matchEntire(text)?.let { match ->
            val target = match.groupValues[1].trim().trimEnd('.', ',', ';')
            if (target.isBlank()) return null
            if (domainLike.matches(target)) return MobileCommand.OpenWebsite(target)
            if (target.length <= MAX_APP_QUERY_LENGTH) {
                return MobileCommand.OpenApplication(target)
            }
            return null
        }

        if (batteryCommand.matches(text)) return MobileCommand.BatteryStatus
        return null
    }

    private fun parseTimer(amountText: String, unitText: String): MobileCommand? {
        val amount = amountText.toIntOrNull() ?: return null
        val unit = unitText.lowercase()
        val multiplier = when {
            unit.startsWith("сек") || unit.startsWith("sec") -> 1
            unit.startsWith("мин") || unit.startsWith("min") -> 60
            unit.startsWith("ч") || unit.startsWith("hour") || unit.startsWith("hr") -> 3_600
            else -> return null
        }
        val seconds = amount.toLong() * multiplier
        if (seconds !in 1L..MAX_TIMER_SECONDS) return null
        return MobileCommand.SetTimer(seconds.toInt())
    }

    private fun parseAlarm(
        hourText: String,
        minuteText: String,
        periodText: String
    ): MobileCommand? {
        var hour = hourText.toIntOrNull() ?: return null
        val minute = minuteText.ifBlank { "0" }.toIntOrNull() ?: return null
        if (minute !in 0..59) return null

        when (periodText.lowercase()) {
            "вечера", "pm" -> {
                if (hour !in 1..12) return null
                if (hour < 12) hour += 12
            }
            "утра", "am" -> {
                if (hour !in 1..12) return null
                if (hour == 12) hour = 0
            }
            else -> if (hour !in 0..23) return null
        }

        return MobileCommand.SetAlarm(hour, minute)
    }

    private fun safeSearch(rawQuery: String): MobileCommand? {
        val query = rawQuery.trim()
        if (query.isBlank() || query.length > MAX_SEARCH_LENGTH) return null
        return MobileCommand.SearchWeb(query)
    }

    private const val MAX_TIMER_SECONDS = 86_400L
    private const val MAX_APP_QUERY_LENGTH = 80
    private const val MAX_SEARCH_LENGTH = 500
}
