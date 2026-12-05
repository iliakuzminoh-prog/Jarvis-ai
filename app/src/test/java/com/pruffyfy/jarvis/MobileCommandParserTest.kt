package com.pruffyfy.jarvis

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class MobileCommandParserTest {

    @Test
    fun parsesExplicitAndroidGlobalNavigationCommandsInRussian() {
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.HOME),
            MobileCommandParser.parse("домой")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.BACK),
            MobileCommandParser.parse("назад")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.RECENTS),
            MobileCommandParser.parse("открой последние приложения")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.NOTIFICATIONS),
            MobileCommandParser.parse("покажи уведомления")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.QUICK_SETTINGS),
            MobileCommandParser.parse("открой быстрые настройки")
        )
    }

    @Test
    fun parsesExplicitAndroidGlobalNavigationCommandsInEnglish() {
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.HOME),
            MobileCommandParser.parse("go home")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.BACK),
            MobileCommandParser.parse("go back")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.RECENTS),
            MobileCommandParser.parse("show recents")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.NOTIFICATIONS),
            MobileCommandParser.parse("open notifications")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.QUICK_SETTINGS),
            MobileCommandParser.parse("open quick settings")
        )
    }

    @Test
    fun parsesExplicitScreenLockAndPowerMenuCommands() {
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.LOCK_SCREEN),
            MobileCommandParser.parse("заблокируй экран")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.LOCK_SCREEN),
            MobileCommandParser.parse("lock phone")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.POWER_DIALOG),
            MobileCommandParser.parse("открой меню питания")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.POWER_DIALOG),
            MobileCommandParser.parse("open power menu")
        )
    }

    @Test
    fun parsesDirectScreenshotAndSplitScreenCommands() {
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.TAKE_SCREENSHOT),
            MobileCommandParser.parse("сделай скриншот")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.TAKE_SCREENSHOT),
            MobileCommandParser.parse("take a screenshot")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.SPLIT_SCREEN),
            MobileCommandParser.parse("включи разделенный экран")
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.SPLIT_SCREEN),
            MobileCommandParser.parse("enable split screen")
        )
    }

    @Test
    fun newSystemCommandsRequireDirectImperativeWording() {
        assertNull(MobileCommandParser.parse("как сделать скриншот на Android"))
        assertNull(MobileCommandParser.parse("что такое разделённый экран"))
        assertNull(MobileCommandParser.parse("как заблокировать телефон"))
        assertNull(MobileCommandParser.parse("выключи телефон"))
    }

    @Test
    fun globalActionsExposeTheirMinimumAndroidApiRequirement() {
        assertEquals(21, DeviceNavigationAction.POWER_DIALOG.minimumApi)
        assertEquals(28, DeviceNavigationAction.LOCK_SCREEN.minimumApi)
        assertEquals(28, DeviceNavigationAction.TAKE_SCREENSHOT.minimumApi)
        assertEquals(30, DeviceNavigationAction.SPLIT_SCREEN.minimumApi)
    }

    @Test
    fun navigationCommandsMustBeExplicitAndDoNotCaptureGeneralQuestions() {
        assertNull(MobileCommandParser.parse("расскажи про быстрые настройки Android"))
        assertNull(MobileCommandParser.parse("как вернуться на главный экран"))
        assertNull(MobileCommandParser.parse("уведомления Android"))
    }

    @Test
    fun parsesRussianSystemSettingsShortcuts() {
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.WIFI),
            MobileCommandParser.parse("открой настройки Wi-Fi")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.BLUETOOTH),
            MobileCommandParser.parse("открой настройки Bluetooth")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.LOCATION),
            MobileCommandParser.parse("открой настройки геолокации")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.DISPLAY),
            MobileCommandParser.parse("открой настройки дисплея")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.SOUND),
            MobileCommandParser.parse("открой настройки звука")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.NOTIFICATIONS),
            MobileCommandParser.parse("открой настройки уведомлений")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.BATTERY),
            MobileCommandParser.parse("открой настройки энергосбережения")
        )
    }

    @Test
    fun parsesEnglishSystemSettingsShortcuts() {
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.WIFI),
            MobileCommandParser.parse("open wifi settings")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.BLUETOOTH),
            MobileCommandParser.parse("open bluetooth settings")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.LOCATION),
            MobileCommandParser.parse("open location settings")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.DISPLAY),
            MobileCommandParser.parse("open display settings")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.SOUND),
            MobileCommandParser.parse("open sound settings")
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.NOTIFICATIONS),
            MobileCommandParser.parse("open notification settings")
        )
    }

    @Test
    fun generalQuestionsAreNotMistakenForSystemSettingsActions() {
        assertNull(MobileCommandParser.parse("как работает Wi-Fi"))
        assertNull(MobileCommandParser.parse("расскажи про Bluetooth"))
        assertNull(MobileCommandParser.parse("почему быстро садится батарея"))
    }

    @Test
    fun parsesRussianTimersIntoSeconds() {
        assertEquals(MobileCommand.SetTimer(300), MobileCommandParser.parse("поставь таймер на 5 минут"))
        assertEquals(MobileCommand.SetTimer(45), MobileCommandParser.parse("таймер на 45 секунд"))
        assertEquals(MobileCommand.SetTimer(7_200), MobileCommandParser.parse("таймер на 2 часа"))
    }

    @Test
    fun parsesEnglishTimers() {
        assertEquals(MobileCommand.SetTimer(90), MobileCommandParser.parse("set a timer for 90 seconds"))
        assertEquals(MobileCommand.SetTimer(600), MobileCommandParser.parse("set timer in 10 minutes"))
    }

    @Test
    fun rejectsInvalidTimerDurations() {
        assertNull(MobileCommandParser.parse("таймер на 0 минут"))
        assertNull(MobileCommandParser.parse("таймер на 25 часов"))
        assertNull(MobileCommandParser.parse("таймер на 10 дней"))
    }

    @Test
    fun parsesRussianAndEnglishAlarmTimes() {
        assertEquals(MobileCommand.SetAlarm(7, 30), MobileCommandParser.parse("поставь будильник на 7:30"))
        assertEquals(MobileCommand.SetAlarm(19, 5), MobileCommandParser.parse("будильник на 7:05 вечера"))
        assertEquals(MobileCommand.SetAlarm(0, 0), MobileCommandParser.parse("set alarm for 12:00 am"))
        assertEquals(MobileCommand.SetAlarm(13, 15), MobileCommandParser.parse("set alarm at 1:15 pm"))
    }

    @Test
    fun rejectsInvalidAlarmTimes() {
        assertNull(MobileCommandParser.parse("будильник на 25:00"))
        assertNull(MobileCommandParser.parse("будильник на 7:75"))
        assertNull(MobileCommandParser.parse("будильник на 13 утра"))
    }

    @Test
    fun dialCommandOnlyAcceptsPhoneNumbers() {
        assertEquals(
            MobileCommand.DialNumber("+49123456789"),
            MobileCommandParser.parse("позвони +49 (123) 456-789")
        )
        assertNull(MobileCommandParser.parse("позвони маме"))
        assertNull(MobileCommandParser.parse("позвони ++491234"))
    }

    @Test
    fun parsesWebSearchWithoutLosingTheQuery() {
        assertEquals(
            MobileCommand.SearchWeb("погода во Франкфурте"),
            MobileCommandParser.parse("найди в интернете погода во Франкфурте")
        )
        assertEquals(
            MobileCommand.SearchWeb("android accessibility"),
            MobileCommandParser.parse("search the web for android accessibility")
        )
    }

    @Test
    fun recognizesHttpsSitesAndApplicationNamesSeparately() {
        assertEquals(
            MobileCommand.OpenWebsite("https://example.com/help"),
            MobileCommandParser.parse("открой https://example.com/help")
        )
        assertEquals(
            MobileCommand.OpenWebsite("www.example.com"),
            MobileCommandParser.parse("открой сайт www.example.com")
        )
        assertEquals(
            MobileCommand.OpenApplication("WhatsApp"),
            MobileCommandParser.parse("открой приложение WhatsApp")
        )
    }

    @Test
    fun parsesBatteryStatusAndLeavesGeneralQuestionsAlone() {
        assertEquals(MobileCommand.BatteryStatus, MobileCommandParser.parse("сколько заряда?"))
        assertEquals(MobileCommand.BatteryStatus, MobileCommandParser.parse("battery status"))
        assertNull(MobileCommandParser.parse("объясни, как работает Android"))
        assertNull(MobileCommandParser.parse(""))
    }

    @Test
    fun rejectsOverlongSearchAndApplicationRequests() {
        assertNull(MobileCommandParser.parse("найди в интернете " + "x".repeat(501)))
        assertNull(MobileCommandParser.parse("открой приложение " + "x".repeat(81)))
    }
}
