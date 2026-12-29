import { useEffect, useRef } from "react";

type FocusSignalType = "tab_hidden" | "window_blur" | "fullscreen_exit";

interface UseFocusMonitorOptions {
  enabled: boolean;
  /** Suppress warnings briefly while browser permission prompts (mic/cam) are open. */
  suppressed?: boolean;
  onFocusInterruption: (type: FocusSignalType) => void;
}

/**
 * Distraction-aware browser focus monitor implementing false-positive controls:
 * - 2s deduplication window merges blur + visibilitychange from one Alt+Tab into 1 event.
 * - 2s grace timer ignores brief micro-glitches (e.g., OS toast or accidental click).
 * - 5s cooldown after firing prevents double-counting when dismissing warning banners.
 *
 * Important limitation: never inspects tab titles, URLs, clipboard, or other apps.
 */
export function useFocusMonitor({
  enabled,
  suppressed = false,
  onFocusInterruption,
}: UseFocusMonitorOptions): void {
  const callbackRef = useRef(onFocusInterruption);
  const suppressedRef = useRef(suppressed);
  const graceTimerRef = useRef<number | null>(null);
  const lastEventAtRef = useRef<number>(0);
  const lastTriggerAtRef = useRef<number>(0);

  callbackRef.current = onFocusInterruption;
  suppressedRef.current = suppressed;

  useEffect(() => {
    if (!enabled) return;

    const clearGrace = () => {
      if (graceTimerRef.current !== null) {
        window.clearTimeout(graceTimerRef.current);
        graceTimerRef.current = null;
      }
    };

    const scheduleWarning = (type: FocusSignalType) => {
      if (suppressedRef.current) return;
      const now = Date.now();
      // Cooldown (5s) & deduplication window (2s)
      if (now - lastTriggerAtRef.current < 5000) return;
      if (now - lastEventAtRef.current < 2000 && graceTimerRef.current !== null) return;

      lastEventAtRef.current = now;
      clearGrace();
      // Grace period (2s) ensures brief accidental flickers never burn a warning strike
      graceTimerRef.current = window.setTimeout(() => {
        graceTimerRef.current = null;
        if (suppressedRef.current) return;
        const stillAway = document.hidden || !document.hasFocus();
        if (stillAway || type === "fullscreen_exit") {
          lastTriggerAtRef.current = Date.now();
          callbackRef.current(type);
        }
      }, 2000);
    };

    const handleVisibility = () => {
      if (document.hidden) {
        scheduleWarning("tab_hidden");
      } else {
        clearGrace();
      }
    };

    const handleBlur = () => {
      scheduleWarning("window_blur");
    };

    const handleFocus = () => {
      clearGrace();
    };

    const handleBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };

    document.addEventListener("visibilitychange", handleVisibility);
    window.addEventListener("blur", handleBlur);
    window.addEventListener("focus", handleFocus);
    window.addEventListener("beforeunload", handleBeforeUnload);

    return () => {
      clearGrace();
      document.removeEventListener("visibilitychange", handleVisibility);
      window.removeEventListener("blur", handleBlur);
      window.removeEventListener("focus", handleFocus);
      window.removeEventListener("beforeunload", handleBeforeUnload);
    };
  }, [enabled]);
}
