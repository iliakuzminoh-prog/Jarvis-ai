package com.pruffyfy.jarvis

import android.app.Activity
import android.app.AlertDialog
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.IntentFilter
import android.net.Uri
import android.os.BatteryManager
import android.provider.AlarmClock
import android.provider.Settings
import android.content.pm.PackageManager
import java.util.Locale

/**
 * Executes only explicit, bounded Android intents.
 *
 * It never places calls, sends messages, changes system settings, or performs purchases directly.
 * Dialling opens the system dialler; timers and alarms are handed to the Clock app for review.
 */
internal data class PhoneActionResult(
    val succeeded: Boolean,
    val message: String
)

internal object PhoneActionExecutor {

    private fun success(message: String) = PhoneActionResult(true, message)
    private fun failure(message: String) = PhoneActionResult(false, message)

    fun execute(activity: Activity, command: MobileCommand): PhoneActionResult {
        return when (command) {
            is MobileCommand.NavigateSystem -> navigateSystem(activity, command.action)
            is MobileCommand.OpenSystemSettings -> openSystemSettings(activity, command.page)
            is MobileCommand.SetTimer -> setTimer(activity, command.seconds)
            is MobileCommand.SetAlarm -> setAlarm(activity, command.hour, command.minute)
            is MobileCommand.DialNumber -> openDialler(activity, command.number)
            is MobileCommand.SearchWeb -> searchWeb(activity, command.query)
            is MobileCommand.OpenWebsite -> openWebsite(activity, command.address)
            is MobileCommand.OpenApplication -> openApplication(activity, command.name)
            MobileCommand.BatteryStatus -> readBatteryStatus(activity)
        }
    }

    private fun openSystemSettings(
        activity: Activity,
        page: DeviceSettingsPage
    ): PhoneActionResult {
        val intent = when (page) {
            DeviceSettingsPage.WIFI -> Intent(Settings.ACTION_WIFI_SETTINGS)
            DeviceSettingsPage.BLUETOOTH -> Intent(Settings.ACTION_BLUETOOTH_SETTINGS)
            DeviceSettingsPage.LOCATION -> Intent(Settings.ACTION_LOCATION_SOURCE_SETTINGS)
            DeviceSettingsPage.DISPLAY -> Intent(Settings.ACTION_DISPLAY_SETTINGS)
            DeviceSettingsPage.SOUND -> Intent(Settings.ACTION_SOUND_SETTINGS)
            DeviceSettingsPage.NOTIFICATIONS -> Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS)
                .putExtra(Settings.EXTRA_APP_PACKAGE, activity.packageName)
            DeviceSettingsPage.BATTERY -> Intent(Settings.ACTION_BATTERY_SAVER_SETTINGS)
        }
        val label = when (page) {
            DeviceSettingsPage.WIFI -> "Wi-Fi"
            DeviceSettingsPage.BLUETOOTH -> "Bluetooth"
            DeviceSettingsPage.LOCATION -> "геолокации"
            DeviceSettingsPage.DISPLAY -> "экрана"
            DeviceSettingsPage.SOUND -> "звука"
            DeviceSettingsPage.NOTIFICATIONS -> "уведомлений Jarvis"
            DeviceSettingsPage.BATTERY -> "энергосбережения"
        }
        return launch(
            activity,
            intent,
            "Открыл настройки $label. Переключатель остаётся под твоим управлением.",
            "На этом устройстве Android не предоставил страницу настроек $label."
        )
    }

    private fun navigateSystem(
        activity: Activity,
        action: DeviceNavigationAction
    ): PhoneActionResult {
        return when (JarvisAccessibilityService.performAction(action)) {
            DeviceActionStatus.PERFORMED -> success(navigationSuccessMessage(action))
            DeviceActionStatus.SERVICE_DISABLED -> {
                showAccessibilityServiceDisclosure(activity)
                failure(
                    "Команда не выполнена: службу Jarvis ещё нужно отдельно включить в настройках Android. " +
                        "После включения повтори команду."
                )
            }
            DeviceActionStatus.UNSUPPORTED -> failure(navigationUnsupportedMessage(action))
            DeviceActionStatus.FAILED -> failure(
                "Android не выполнил системную команду «${navigationActionLabel(action)}». " +
                    "Возможно, действие недоступно на текущем экране или ограничено производителем."
            )
        }
    }

    private fun navigationSuccessMessage(action: DeviceNavigationAction): String = when (action) {
        DeviceNavigationAction.HOME -> "Открыл главный экран Android."
        DeviceNavigationAction.BACK -> "Выполнил системную команду «Назад»."
        DeviceNavigationAction.RECENTS -> "Открыл список последних приложений."
        DeviceNavigationAction.NOTIFICATIONS -> "Открыл панель уведомлений."
        DeviceNavigationAction.QUICK_SETTINGS -> "Открыл быстрые настройки Android."
        DeviceNavigationAction.LOCK_SCREEN -> "Android заблокировал экран."
        DeviceNavigationAction.POWER_DIALOG ->
            "Открыл системное меню питания. Выключение или перезагрузка требуют твоего подтверждения в Android."
        DeviceNavigationAction.TAKE_SCREENSHOT ->
            "Передал Android команду сделать снимок экрана. Jarvis не читает и не отправляет изображение."
        DeviceNavigationAction.SPLIT_SCREEN ->
            "Передал Android команду включить разделённый экран."
    }

    private fun navigationActionLabel(action: DeviceNavigationAction): String = when (action) {
        DeviceNavigationAction.HOME -> "Домой"
        DeviceNavigationAction.BACK -> "Назад"
        DeviceNavigationAction.RECENTS -> "Последние приложения"
        DeviceNavigationAction.NOTIFICATIONS -> "Уведомления"
        DeviceNavigationAction.QUICK_SETTINGS -> "Быстрые настройки"
        DeviceNavigationAction.LOCK_SCREEN -> "Блокировка экрана"
        DeviceNavigationAction.POWER_DIALOG -> "Меню питания"
        DeviceNavigationAction.TAKE_SCREENSHOT -> "Снимок экрана"
        DeviceNavigationAction.SPLIT_SCREEN -> "Разделённый экран"
    }

    private fun navigationUnsupportedMessage(action: DeviceNavigationAction): String = when (action) {
        DeviceNavigationAction.LOCK_SCREEN ->
            "Блокировка через эту системную команду требует Android 9 или новее."
        DeviceNavigationAction.TAKE_SCREENSHOT ->
            "Системный снимок экрана через эту команду требует Android 9 или новее."
        DeviceNavigationAction.SPLIT_SCREEN ->
            "Разделённый экран недоступен на этом устройстве или сейчас не поддерживается системной оболочкой."
        else ->
            "Системная команда «${navigationActionLabel(action)}» не поддерживается этой версией Android."
    }

    private fun showAccessibilityServiceDisclosure(activity: Activity) {
        val preferences = activity.getSharedPreferences("jarvis", Activity.MODE_PRIVATE)
        val disclosureAccepted = preferences.getBoolean(ACCESSIBILITY_DISCLOSURE_KEY, false)

        val message = if (disclosureAccepted) {
            "Чтобы использовать системные команды, включи службу Jarvis в настройках специальных возможностей Android. " +
                "После включения вернись в Jarvis и повтори команду. Службу можно выключить там же в любой момент."
        } else {
            "Для системных команд Android предлагает включить службу Jarvis в настройках специальных возможностей. " +
                "Перед согласием ознакомься с тем, что именно делает служба.\n\n" +
                "• Android передаёт службе только события о смене активного окна. Jarvis не читает их содержимое и не сохраняет эти события.\n" +
                "• Служба не читает текст на экране, поля ввода, переписку, уведомления, пароли или платёжные данные.\n" +
                "• Она не нажимает произвольные кнопки, не выполняет жесты и не снимает экран автоматически.\n" +
                "• Снимок экрана создаётся только по твоей отдельной прямой команде штатной функцией Android. Jarvis не получает пиксели изображения и не отправляет снимок.\n" +
                "• Доступные команды: Домой, Назад, последние приложения, уведомления, быстрые настройки, блокировка экрана, системное меню питания, снимок экрана и разделённый экран, когда Android их поддерживает.\n" +
                "• Меню питания остаётся под твоим контролем: выключение и перезагрузка требуют отдельного выбора в Android. Покупки, вызовы и сообщения служба не выполняет.\n\n" +
                "Служба не является средством обхода защиты Android. Её можно отключить в системных настройках."
        }

        AlertDialog.Builder(activity)
            .setTitle(
                if (disclosureAccepted) "Включение системных команд"
                else "Отдельное согласие на системное управление"
            )
            .setMessage(message)
            .setNegativeButton("Не сейчас", null)
            .setPositiveButton(
                if (disclosureAccepted) "Открыть настройки"
                else "Согласиться и открыть настройки"
            ) { _, _ ->
                if (!disclosureAccepted) {
                    preferences.edit()
                        .putBoolean(ACCESSIBILITY_DISCLOSURE_KEY, true)
                        .apply()
                }
                try {
                    activity.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                } catch (_: ActivityNotFoundException) {
                    android.widget.Toast.makeText(
                        activity,
                        "Настройки специальных возможностей недоступны на этом устройстве.",
                        android.widget.Toast.LENGTH_LONG
                    ).show()
                } catch (_: SecurityException) {
                    android.widget.Toast.makeText(
                        activity,
                        "Android не разрешил открыть настройки специальных возможностей.",
                        android.widget.Toast.LENGTH_LONG
                    ).show()
                }
            }
            .show()
    }

    private fun setTimer(activity: Activity, seconds: Int): PhoneActionResult {
        if (seconds !in 1..MAX_TIMER_SECONDS) {
            return failure("Для таймера допустимо от 1 секунды до 24 часов.")
        }

        val intent = Intent(AlarmClock.ACTION_SET_TIMER)
            .putExtra(AlarmClock.EXTRA_LENGTH, seconds)
            .putExtra(AlarmClock.EXTRA_MESSAGE, "Jarvis")
            .putExtra(AlarmClock.EXTRA_SKIP_UI, false)

        return launch(
            activity,
            intent,
            "Открыл системные Часы и передал таймер на ${formatDuration(seconds)}. " +
                "Проверь параметры и подтверди запуск в приложении Часы.",
            "На телефоне не найдено приложение Часы, которое умеет принимать таймеры."
        )
    }

    private fun setAlarm(activity: Activity, hour: Int, minute: Int): PhoneActionResult {
        if (hour !in 0..23 || minute !in 0..59) {
            return failure("Время будильника должно быть в диапазоне 00:00–23:59.")
        }

        val intent = Intent(AlarmClock.ACTION_SET_ALARM)
            .putExtra(AlarmClock.EXTRA_HOUR, hour)
            .putExtra(AlarmClock.EXTRA_MINUTES, minute)
            .putExtra(AlarmClock.EXTRA_MESSAGE, "Jarvis")
            .putExtra(AlarmClock.EXTRA_SKIP_UI, false)

        return launch(
            activity,
            intent,
            "Открыл системные Часы и передал время ${"%02d".format(hour)}:" +
                "${"%02d".format(minute)}. Проверь и подтверди будильник в приложении Часы.",
            "На телефоне не найдено приложение Часы, которое умеет создавать будильники."
        )
    }

    private fun openDialler(activity: Activity, number: String): PhoneActionResult {
        val safeNumber = number.filter { it.isDigit() || it == '+' }
        val digitCount = safeNumber.count(Char::isDigit)
        if (digitCount !in 3..20 ||
            safeNumber.count { it == '+' } > 1 ||
            (safeNumber.contains('+') && !safeNumber.startsWith('+'))
        ) {
            return failure("Номер выглядит некорректно. Я не стал открывать набор.")
        }

        val intent = Intent(Intent.ACTION_DIAL, Uri.fromParts("tel", safeNumber, null))
        return launch(
            activity,
            intent,
            "Открыл системный экран набора номера ${safeNumber}. Вызов не начат: нажми кнопку вызова сам.",
            "На телефоне не найдено приложение для набора номера."
        )
    }

    private fun searchWeb(activity: Activity, query: String): PhoneActionResult {
        val safeQuery = query.trim()
        if (safeQuery.isBlank() || safeQuery.length > MAX_SEARCH_LENGTH) {
            return failure("Поисковый запрос пустой или слишком длинный.")
        }

        val uri = Uri.parse("https://www.google.com/search")
            .buildUpon()
            .appendQueryParameter("q", safeQuery)
            .build()
        return launch(
            activity,
            Intent(Intent.ACTION_VIEW, uri),
            "Открыл поиск в браузере по запросу: «$safeQuery».",
            "Не найден браузер, способный открыть страницу поиска."
        )
    }

    private fun openWebsite(activity: Activity, address: String): PhoneActionResult {
        val rawAddress = address.trim()
        val normalized = when {
            rawAddress.startsWith("https://", ignoreCase = true) -> rawAddress
            rawAddress.startsWith("http://", ignoreCase = true) ->
                return failure("Для безопасности открываю сайты только по HTTPS. Укажи HTTPS-адрес.")
            else -> "https://$rawAddress"
        }

        val uri = try {
            Uri.parse(normalized)
        } catch (_: Exception) {
            return failure("Адрес сайта некорректен.")
        }
        if (uri.scheme != "https" || uri.host.isNullOrBlank() || uri.userInfo != null) {
            return failure("Адрес сайта некорректен. Нужен обычный HTTPS-адрес.")
        }

        return launch(
            activity,
            Intent(Intent.ACTION_VIEW, uri),
            "Передал Android запрос на открытие сайта ${uri.host}.",
            "Не найден браузер, способный открыть этот сайт."
        )
    }

    private fun openApplication(activity: Activity, requestedName: String): PhoneActionResult {
        val query = normalize(requestedName)
        if (query.isBlank() || query.length > MAX_APP_QUERY_LENGTH) {
            return failure("Название приложения пустое или слишком длинное.")
        }

        val launcherIntent = Intent(Intent.ACTION_MAIN)
            .addCategory(Intent.CATEGORY_LAUNCHER)

        val installedApps = try {
            activity.packageManager
                .queryIntentActivities(launcherIntent, PackageManager.MATCH_ALL)
                .mapNotNull { info ->
                    val appInfo = info.activityInfo ?: return@mapNotNull null
                    val label = info.loadLabel(activity.packageManager)?.toString()?.trim()
                        .orEmpty()
                    if (label.isBlank()) null else AppCandidate(
                        label = label,
                        packageName = appInfo.packageName
                    )
                }
                .distinctBy { it.packageName }
        } catch (error: Exception) {
            return failure(
                "Android не разрешил получить список приложений: " +
                    (error.message ?: "неизвестная ошибка")
            )
        }

        val exactMatches = installedApps.filter { normalize(it.label) == query }
        val candidates = when {
            exactMatches.isNotEmpty() -> exactMatches
            else -> installedApps.filter {
                val label = normalize(it.label)
                label.startsWith(query) || label.contains(query)
            }
        }

        if (candidates.isEmpty()) {
            return failure(
                "Не нашёл установленное приложение «$requestedName». " +
                    "Проверь название в меню приложений."
            )
        }
        if (candidates.size > 1) {
            val names = candidates.take(MAX_SUGGESTIONS).joinToString("、") { it.label }
            return failure("Нашёл несколько приложений: $names. Уточни точное название.")
        }

        val selected = candidates.single()
        if (selected.packageName == activity.packageName) {
            return success("Jarvis уже открыт.")
        }

        val launchIntent = try {
            activity.packageManager.getLaunchIntentForPackage(selected.packageName)
        } catch (_: Exception) {
            null
        } ?: return failure("Android не предоставил экран запуска для «${selected.label}».")

        return launch(
            activity,
            launchIntent,
            "Android принял запрос на открытие приложения «${selected.label}».",
            "Не удалось открыть приложение «${selected.label}»."
        )
    }

    private fun readBatteryStatus(activity: Activity): PhoneActionResult {
        val battery = try {
            activity.registerReceiver(
                null,
                IntentFilter(Intent.ACTION_BATTERY_CHANGED)
            )
        } catch (error: Exception) {
            return failure(
                "Не удалось прочитать состояние батареи: " +
                    (error.message ?: "неизвестная ошибка")
            )
        } ?: return failure("Android не предоставил данные о батарее.")

        val level = battery.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
        val scale = battery.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
        if (level < 0 || scale <= 0) return failure("Android вернул некорректные данные о заряде.")

        val percent = (level * 100f / scale).toInt().coerceIn(0, 100)
        val state = when (battery.getIntExtra(BatteryManager.EXTRA_STATUS, -1)) {
            BatteryManager.BATTERY_STATUS_CHARGING -> "идёт зарядка"
            BatteryManager.BATTERY_STATUS_FULL -> "полностью заряжена"
            BatteryManager.BATTERY_STATUS_DISCHARGING -> "не заряжается"
            BatteryManager.BATTERY_STATUS_NOT_CHARGING -> "зарядка не идёт"
            else -> "статус зарядки неизвестен"
        }
        return success("Заряд батареи: $percent%. Состояние: $state.")
    }

    private fun launch(
        activity: Activity,
        intent: Intent,
        successMessage: String,
        unavailableMessage: String
    ): PhoneActionResult {
        return try {
            activity.startActivity(intent)
            success(successMessage)
        } catch (_: ActivityNotFoundException) {
            failure(unavailableMessage)
        } catch (error: SecurityException) {
            failure("Android заблокировал это действие: ${error.message ?: "нет разрешения"}")
        } catch (error: Exception) {
            failure("Не удалось передать действие Android: ${error.message ?: "неизвестная ошибка"}")
        }
    }

    private fun formatDuration(totalSeconds: Int): String {
        val hours = totalSeconds / 3_600
        val minutes = (totalSeconds % 3_600) / 60
        val seconds = totalSeconds % 60
        return when {
            hours > 0 && minutes > 0 -> "$hours ч $minutes мин"
            hours > 0 -> "$hours ч"
            minutes > 0 && seconds > 0 -> "$minutes мин $seconds сек"
            minutes > 0 -> "$minutes мин"
            else -> "$seconds сек"
        }
    }

    private fun normalize(value: String): String =
        value.trim().lowercase(Locale.ROOT).replace(Regex("\\s+"), " ")

    private data class AppCandidate(
        val label: String,
        val packageName: String
    )

    private const val ACCESSIBILITY_DISCLOSURE_KEY = "accessibility_disclosure_accepted.v1"
    private const val MAX_TIMER_SECONDS = 86_400
    private const val MAX_SEARCH_LENGTH = 500
    private const val MAX_APP_QUERY_LENGTH = 80
    private const val MAX_SUGGESTIONS = 5
}
