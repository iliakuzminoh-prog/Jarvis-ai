package com.pruffyfy.jarvis

import android.accessibilityservice.AccessibilityService
import android.content.Intent
import android.os.Build
import android.view.accessibility.AccessibilityEvent
import java.lang.ref.WeakReference

internal enum class DeviceActionStatus {
    PERFORMED,
    SERVICE_DISABLED,
    UNSUPPORTED,
    FAILED
}

/**
 * A deliberately narrow Android accessibility bridge.
 *
 * It exposes only explicit global system actions. It does not retrieve the active
 * window tree, inspect text, read screenshot pixels, observe typed input, or dispatch
 * arbitrary gestures. A screenshot command asks Android to create its normal local
 * screenshot; Jarvis does not receive or transmit the image. Each operation is initiated
 * by a direct user command.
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

        internal fun performAction(action: DeviceNavigationAction): DeviceActionStatus {
            if (Build.VERSION.SDK_INT < action.minimumApi) {
                return DeviceActionStatus.UNSUPPORTED
            }
            val service = activeService?.get() ?: return DeviceActionStatus.SERVICE_DISABLED

            return try {
                if (action == DeviceNavigationAction.SPLIT_SCREEN) {
                    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
                        return DeviceActionStatus.UNSUPPORTED
                    }
                    val available = service.systemActions.any {
                        it.id == AccessibilityService.GLOBAL_ACTION_TOGGLE_SPLIT_SCREEN
                    }
                    if (!available) return DeviceActionStatus.UNSUPPORTED
                }

                if (service.performGlobalAction(action.toAndroidAction())) {
                    DeviceActionStatus.PERFORMED
                } else {
                    DeviceActionStatus.FAILED
                }
            } catch (_: RuntimeException) {
                DeviceActionStatus.FAILED
            }
        }

        private fun DeviceNavigationAction.toAndroidAction(): Int = when (this) {
            DeviceNavigationAction.HOME -> AccessibilityService.GLOBAL_ACTION_HOME
            DeviceNavigationAction.BACK -> AccessibilityService.GLOBAL_ACTION_BACK
            DeviceNavigationAction.RECENTS -> AccessibilityService.GLOBAL_ACTION_RECENTS
            DeviceNavigationAction.NOTIFICATIONS -> AccessibilityService.GLOBAL_ACTION_NOTIFICATIONS
            DeviceNavigationAction.QUICK_SETTINGS -> AccessibilityService.GLOBAL_ACTION_QUICK_SETTINGS
            DeviceNavigationAction.LOCK_SCREEN -> AccessibilityService.GLOBAL_ACTION_LOCK_SCREEN
            DeviceNavigationAction.POWER_DIALOG -> AccessibilityService.GLOBAL_ACTION_POWER_DIALOG
            DeviceNavigationAction.TAKE_SCREENSHOT -> AccessibilityService.GLOBAL_ACTION_TAKE_SCREENSHOT
            DeviceNavigationAction.SPLIT_SCREEN -> AccessibilityService.GLOBAL_ACTION_TOGGLE_SPLIT_SCREEN
        }
    }
}
