package com.pruffyfy.jarvis

/**
 * A bounded native task planner for explicit Android commands.
 *
 * The planner converts a single user request into a fully validated sequence before
 * executing anything. It never executes a partial plan when one segment is ambiguous.
 * Commands that leave Jarvis or transfer control to another app may appear only as
 * the final step, because Android does not guarantee that the calling Activity can
 * safely continue a multi-screen workflow after handing control away.
 */
internal enum class AgentStepKind {
    LOCAL_READ,
    EXTERNAL_HANDOFF
}

internal data class AgentTaskStep(
    val index: Int,
    val command: MobileCommand,
    val description: String,
    val kind: AgentStepKind
)

internal data class AgentTaskPlan(
    val originalRequest: String,
    val steps: List<AgentTaskStep>,
    val requiresUserReview: Boolean
)

internal data class AgentActionOutcome(
    val succeeded: Boolean,
    val message: String
)

internal data class AgentTaskEvent(
    val stepIndex: Int,
    val description: String,
    val succeeded: Boolean,
    val message: String
)

internal data class AgentTaskResult(
    val succeeded: Boolean,
    val stoppedEarly: Boolean,
    val plannedSteps: Int,
    val events: List<AgentTaskEvent>
) {
    val completedSteps: Int
        get() = events.count { it.succeeded }

    val attemptedSteps: Int
        get() = events.size

    val totalSteps: Int
        get() = plannedSteps
}

/**
 * Converts direct, explicit user instructions into a bounded action plan and executes
 * that plan through a host-supplied command runner.
 */
internal class AndroidTaskAgent(
    private val maxSteps: Int = DEFAULT_MAX_STEPS
) {
    init {
        require(maxSteps in 1..MAX_ALLOWED_STEPS) {
            "maxSteps must be between 1 and $MAX_ALLOWED_STEPS"
        }
    }

    fun plan(request: String): AgentTaskPlan? {
        val normalizedRequest = request.trim()
        if (normalizedRequest.isBlank() || normalizedRequest.length > MAX_REQUEST_LENGTH) {
            return null
        }

        val segments = splitSequence(normalizedRequest)
        if (segments.isEmpty() || segments.size > maxSteps) return null

        val steps = ArrayList<AgentTaskStep>(segments.size)
        for ((index, segment) in segments.withIndex()) {
            val command = MobileCommandParser.parse(segment) ?: return null
            val kind = kindOf(command)

            // An external activity hand-off must be the last step. Otherwise a command
            // could open an app and immediately cover it with another app/settings panel.
            if (kind == AgentStepKind.EXTERNAL_HANDOFF && index != segments.lastIndex) {
                return null
            }

            steps += AgentTaskStep(
                index = index + 1,
                command = command,
                description = describe(command),
                kind = kind
            )
        }

        return AgentTaskPlan(
            originalRequest = normalizedRequest,
            steps = steps,
            requiresUserReview = steps.size > 1
        )
    }

    fun execute(
        plan: AgentTaskPlan,
        runner: (MobileCommand) -> AgentActionOutcome
    ): AgentTaskResult {
        require(plan.steps.isNotEmpty()) { "An agent plan must contain at least one step" }
        require(plan.steps.size <= maxSteps) { "The plan exceeds the configured step limit" }
        require(plan.steps.map { it.index } == (1..plan.steps.size).toList()) {
            "Agent step indexes must be contiguous and start at one"
        }
        require(plan.steps.dropLast(1).none { it.kind == AgentStepKind.EXTERNAL_HANDOFF }) {
            "An external activity hand-off must be the final plan step"
        }

        val events = ArrayList<AgentTaskEvent>(plan.steps.size)
        for (step in plan.steps) {
            val outcome = try {
                runner(step.command)
            } catch (error: Exception) {
                AgentActionOutcome(
                    succeeded = false,
                    message = error.message?.take(MAX_RESULT_CHARS)
                        ?.takeIf { it.isNotBlank() }
                        ?: error.javaClass.simpleName
                )
            }

            val safeMessage = outcome.message.trim().take(MAX_RESULT_CHARS)
                .ifBlank { "Инструмент не вернул результат." }
            events += AgentTaskEvent(
                stepIndex = step.index,
                description = step.description,
                succeeded = outcome.succeeded,
                message = safeMessage
            )

            // Stop at the first failed action. Later steps may depend on its result.
            if (!outcome.succeeded) {
                return AgentTaskResult(
                    succeeded = false,
                    stoppedEarly = step.index < plan.steps.size,
                    plannedSteps = plan.steps.size,
                    events = events.toList()
                )
            }
        }

        return AgentTaskResult(
            succeeded = true,
            stoppedEarly = false,
            plannedSteps = plan.steps.size,
            events = events.toList()
        )
    }

    private fun splitSequence(request: String): List<String> {
        val segments = SEQUENCE_SEPARATOR.split(request)
            .map { it.trim().trim(',', ';', '.', '!', '?', ' ') }
            .filter { it.isNotBlank() }

        return if (segments.isEmpty()) emptyList() else segments
    }

    private fun kindOf(command: MobileCommand): AgentStepKind = when (command) {
        MobileCommand.BatteryStatus -> AgentStepKind.LOCAL_READ
        else -> AgentStepKind.EXTERNAL_HANDOFF
    }

    private fun describe(command: MobileCommand): String = when (command) {
        is MobileCommand.NavigateSystem -> when (command.action) {
            DeviceNavigationAction.HOME -> "Перейти на главный экран"
            DeviceNavigationAction.BACK -> "Выполнить системную команду «Назад»"
            DeviceNavigationAction.RECENTS -> "Открыть последние приложения"
            DeviceNavigationAction.NOTIFICATIONS -> "Открыть уведомления"
            DeviceNavigationAction.QUICK_SETTINGS -> "Открыть быстрые настройки"
            DeviceNavigationAction.LOCK_SCREEN -> "Заблокировать экран"
            DeviceNavigationAction.POWER_DIALOG -> "Открыть системное меню питания"
            DeviceNavigationAction.TAKE_SCREENSHOT -> "Создать снимок экрана средствами Android"
            DeviceNavigationAction.SPLIT_SCREEN -> "Включить разделённый экран, если он поддерживается"
        }
        is MobileCommand.OpenSystemSettings -> when (command.page) {
            DeviceSettingsPage.WIFI -> "Открыть настройки Wi-Fi"
            DeviceSettingsPage.BLUETOOTH -> "Открыть настройки Bluetooth"
            DeviceSettingsPage.LOCATION -> "Открыть настройки геолокации"
            DeviceSettingsPage.DISPLAY -> "Открыть настройки экрана"
            DeviceSettingsPage.SOUND -> "Открыть настройки звука"
            DeviceSettingsPage.NOTIFICATIONS -> "Открыть настройки уведомлений Jarvis"
            DeviceSettingsPage.BATTERY -> "Открыть настройки энергосбережения"
        }
        is MobileCommand.SetTimer -> "Открыть Часы с таймером на ${command.seconds} сек."
        is MobileCommand.SetAlarm ->
            "Открыть Часы с будильником на %02d:%02d".format(command.hour, command.minute)
        is MobileCommand.DialNumber -> "Открыть набор номера ${command.number}"
        is MobileCommand.SearchWeb -> "Открыть поиск: «${command.query}»"
        is MobileCommand.OpenWebsite -> "Открыть сайт ${command.address}"
        is MobileCommand.OpenApplication -> "Открыть приложение «${command.name}»"
        MobileCommand.BatteryStatus -> "Проверить состояние батареи"
    }

    private companion object {
        const val DEFAULT_MAX_STEPS = 6
        const val MAX_ALLOWED_STEPS = 12
        const val MAX_REQUEST_LENGTH = 2_000
        const val MAX_RESULT_CHARS = 2_000

        val SEQUENCE_SEPARATOR = Regex(
            """(?iu)\s*(?:;|\n|\b(?:и\s+)?(?:затем|потом)\b|\b(?:and\s+then|then|after\s+that)\b)\s*"""
        )
    }
}
