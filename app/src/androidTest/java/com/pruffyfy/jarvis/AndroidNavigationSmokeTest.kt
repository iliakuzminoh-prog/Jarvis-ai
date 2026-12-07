package com.pruffyfy.jarvis

import androidx.test.espresso.Espresso.onView
import androidx.test.espresso.action.ViewActions.click
import androidx.test.espresso.action.ViewActions.scrollTo
import androidx.test.espresso.assertion.ViewAssertions.matches
import androidx.test.espresso.matcher.ViewMatchers.isDisplayed
import androidx.test.espresso.matcher.ViewMatchers.withContentDescription
import androidx.test.espresso.matcher.ViewMatchers.withText
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.ext.junit.rules.ActivityScenarioRule
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class AndroidNavigationSmokeTest {
    @get:Rule
    val activityRule = ActivityScenarioRule(MainActivity::class.java)

    @Test
    fun mainScreenOpensBrowserAndWorkspaceActivities() {
        onView(withText("JARVIS")).check(matches(isDisplayed()))
        onView(withContentDescription("Продиктовать сообщение"))
            .check(matches(isDisplayed()))
        onView(withContentDescription("Озвучить последний ответ Jarvis"))
            .check(matches(isDisplayed()))

        onView(withText("Открыть браузер Jarvis")).perform(click())
        onView(withText("JARVIS  /  BROWSER"))
            .check(matches(isDisplayed()))

        onView(withText("‹ Назад")).perform(click())
        onView(withText("Память, документы и проекты")).perform(click())
        onView(withText("JARVIS  /  WORKSPACE"))
            .check(matches(isDisplayed()))

        onView(withText("Возможности Jarvis"))
            .check(matches(isDisplayed()))
        onView(withText("Долговременная память"))
            .perform(scrollTo())
            .check(matches(isDisplayed()))
        onView(withText("Локальная библиотека документов"))
            .perform(scrollTo())
            .check(matches(isDisplayed()))
        onView(withText("Coding Agent"))
            .perform(scrollTo())
            .check(matches(isDisplayed()))
        onView(withText("Мои команды"))
            .perform(scrollTo())
            .check(matches(isDisplayed()))
        onView(withText("Предпросмотр изменений"))
            .perform(scrollTo())
            .check(matches(isDisplayed()))
    }
}
