package com.pruffyfy.jarvis

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AndroidTaskAgentTest {

    private val agent = AndroidTaskAgent()

    @Test
    fun plansSingleExplicitPhoneCommand() {
        val plan = agent.plan("открой приложение Календарь")

        assertEquals(1, plan?.steps?.size)
        assertFalse(plan?.requiresUserReview ?: true)
        assertEquals(
            MobileCommand.OpenApplication("Календарь"),
            plan?.steps?.single()?.command
        )
    }

    @Test
    fun plansRussianReadThenOpenSettingsSequence() {
        val plan = agent.plan(
            "проверь заряд батареи, затем открой настройки энергосбережения"
        )

        assertEquals(2, plan?.steps?.size)
        assertTrue(plan?.requiresUserReview == true)
        assertEquals(
            MobileCommand.BatteryStatus,
            plan?.steps?.get(0)?.command
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.BATTERY),
            plan?.steps?.get(1)?.command
        )
    }

    @Test
    fun plansEnglishSequenceSeparatedBySemicolon() {
        val plan = agent.plan("check battery status; open location settings")

        assertEquals(2, plan?.steps?.size)
        assertEquals(
            MobileCommand.BatteryStatus,
            plan?.steps?.get(0)?.command
        )
        assertEquals(
            MobileCommand.OpenSystemSettings(DeviceSettingsPage.LOCATION),
            plan?.steps?.get(1)?.command
        )
    }

    @Test
    fun plansBatteryCheckThenExplicitScreenshotAsFinalSystemAction() {
        val plan = agent.plan("проверь заряд батареи, затем сделай скриншот")

        assertEquals(2, plan?.steps?.size)
        assertTrue(plan?.requiresUserReview == true)
        assertEquals(
            MobileCommand.BatteryStatus,
            plan?.steps?.first()?.command
        )
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.TAKE_SCREENSHOT),
            plan?.steps?.last()?.command
        )
    }

    @Test
    fun plansPowerMenuAsAnExplicitSingleSystemAction() {
        val plan = agent.plan("открой меню питания")

        assertEquals(1, plan?.steps?.size)
        assertEquals(
            MobileCommand.NavigateSystem(DeviceNavigationAction.POWER_DIALOG),
            plan?.steps?.single()?.command
        )
    }

    @Test
    fun rejectsScreenshotBeforeAnotherExternalAction() {
        assertNull(
            agent.plan("сделай скриншот, затем открой настройки Wi-Fi")
        )
    }

    @Test
    fun rejectsWholePlanWhenAnyStepIsUnknown() {
        assertNull(
            agent.plan("проверь заряд батареи, затем купи мне билет")
        )
    }

    @Test
    fun rejectsPlanThatWouldLeaveJarvisBeforeLaterSteps() {
        assertNull(
            agent.plan(
                "открой приложение Яндекс Go, затем открой настройки геолокации"
            )
        )
    }

    @Test
    fun rejectsPlansAboveConfiguredStepLimit() {
        val request = List(7) { "проверь заряд батареи" }.joinToString(" затем ")
        assertNull(agent.plan(request))
    }

    @Test
    fun executesStepsInOrderAndReturnsEveryVerifiedResult() {
        val plan = agent.plan(
            "проверь заряд батареи, затем открой настройки энергосбережения"
        ) ?: error("Expected a valid plan")
        val executed = mutableListOf<MobileCommand>()

        val result = agent.execute(plan) { command ->
            executed += command
            AgentActionOutcome(true, "Выполнено: ${executed.size}")
        }

        assertTrue(result.succeeded)
        assertFalse(result.stoppedEarly)
        assertEquals(2, result.completedSteps)
        assertEquals(2, result.totalSteps)
        assertEquals(plan.steps.map { it.command }, executed)
        assertEquals(listOf(true, true), result.events.map { it.succeeded })
    }

    @Test
    fun stopsImmediatelyAfterFirstFailedAction() {
        val plan = agent.plan(
            "проверь заряд батареи, затем открой настройки энергосбережения"
        ) ?: error("Expected a valid plan")
        val executed = mutableListOf<MobileCommand>()

        val result = agent.execute(plan) { command ->
            executed += command
            AgentActionOutcome(false, "Android запретил действие.")
        }

        assertFalse(result.succeeded)
        assertTrue(result.stoppedEarly)
        assertEquals(1, result.events.size)
        assertEquals(1, result.attemptedSteps)
        assertEquals(2, result.totalSteps)
        assertEquals(0, result.completedSteps)
        assertEquals(listOf(plan.steps.first().command), executed)
    }

    @Test
    fun convertsThrownToolErrorsIntoFailedEvents() {
        val plan = agent.plan("проверь заряд батареи") ?: error("Expected a valid plan")

        val result = agent.execute(plan) {
            throw IllegalStateException("Battery service unavailable")
        }

        assertFalse(result.succeeded)
        assertFalse(result.stoppedEarly)
        assertEquals(1, result.events.size)
        assertFalse(result.events.single().succeeded)
        assertEquals("Battery service unavailable", result.events.single().message)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsInvalidMaxStepConfiguration() {
        AndroidTaskAgent(maxSteps = 0)
    }
}
