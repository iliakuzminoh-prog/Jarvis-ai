package com.pruffyfy.jarvis

import android.accessibilityservice.AccessibilityService
import android.content.Intent
import android.view.accessibility.AccessibilityEvent
import java.lang.ref.WeakReference

/**
 * A deliberately narrow Android accessibility bridge.
 *
 * It exposes only five explicit global navigation actions. It does not retrieve the
 * active window tree, inspect text, capture screenshots, observe typed input or dispatch
 * arbitrary gestures. Each operation is initiated by a direct user command.
 */
class JarvisAccessibilityService : AccessibilityService() {

    override fun onServiceConnected() {
        super.onServiceConnected()
        activeService = WeakReference(this)
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Window-change notifications are not read or persisted.
    }

    override fun onInterrupt() = Unit

    override fun onUnbind(intent: Intent?): Boolean {
        clearIfCurrent()
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        clearIfCurrent()
        super.onDestroy()
    }

    private fun clearIfCurrent() {
        if (activeService?.get() === this) {
            activeService = null
        }
    }

    companion object {
        @Volatile
        private var activeService: WeakReference<JarvisAccessibilityService>? = null

        internal fun performAction(action: DeviceNavigationAction): Boolean {
            val service = activeService?.get() ?: return false
            return try {
                service.performGlobalAction(action.toAndroidAction())
            } catch (_: RuntimeException) {
                false
            }
        }

        private fun DeviceNavigationAction.toAndroidAction(): Int = when (this) {
            DeviceNavigationAction.HOME -> AccessibilityService.GLOBAL_ACTION_HOME
            DeviceNavigationAction.BACK -> AccessibilityService.GLOBAL_ACTION_BACK
            DeviceNavigationAction.RECENTS -> AccessibilityService.GLOBAL_ACTION_RECENTS
            DeviceNavigationAction.NOTIFICATIONS -> AccessibilityService.GLOBAL_ACTION_NOTIFICATIONS
            DeviceNavigationAction.QUICK_SETTINGS -> AccessibilityService.GLOBAL_ACTION_QUICK_SETTINGS
        }
    }
}
