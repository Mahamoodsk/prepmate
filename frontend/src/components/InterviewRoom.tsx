import { useCallback, useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { api } from "../api/client";
import type {
  FocusEventResponse,
  PracticeFeedbackOut,
  SessionCreatedResponse,
  SessionReportOut,
  UserOut,
} from "../api/client";
import { useFocusMonitor } from "../hooks/useFocusMonitor";
import { useInterviewerSpeech, useVoiceCapture } from "../hooks/useVoice";

interface InterviewRoomProps {
  token: string;
  user: UserOut;
  created: SessionCreatedResponse;
  onFinished: (report: SessionReportOut) => void;
}

function formatTimer(seconds: number): string {
  const safe = Math.max(0, seconds);
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function InterviewRoom({ token, user, created, onFinished }: InterviewRoomProps) {
  const { session } = created;
  const [prompt, setPrompt] = useState(created.opening_question);
  const [greetingNote, setGreetingNote] = useState<string | null>(created.greeting);
  const [answerText, setAnswerText] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [ending, setEnding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [answeredCount, setAnsweredCount] = useState(session.questions_answered);
  const [secondsLeft, setSecondsLeft] = useState(session.duration_minutes * 60);
  const [practiceFeedback, setPracticeFeedback] = useState<PracticeFeedbackOut | null>(null);
  const [adaptiveNote, setAdaptiveNote] = useState<string | null>(null);
  const [whisperAvailable, setWhisperAvailable] = useState(false);

  // Focus policy state
  const [warningCount, setWarningCount] = useState(session.warning_count);
  const [activeAlert, setActiveAlert] = useState<FocusEventResponse | null>(null);
  const [modalOpen, setModalOpen] = useState(false);
  const [permissionPromptOpen, setPermissionPromptOpen] = useState(false);

  // Local-only media preview controls (never uploaded!)
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [micMuted, setMicMuted] = useState(false);
  const [audioDevices, setAudioDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedMicId, setSelectedMicId] = useState<string>("");

  const tts = useInterviewerSpeech();
  const handleTranscriptAppend = useCallback((chunk: string) => {
    setAnswerText((prev) => (prev ? `${prev.trim()} ${chunk}` : chunk));
  }, []);
  const voice = useVoiceCapture({
    token,
    whisperAvailable,
    onTranscriptAppend: handleTranscriptAppend,
    onError: setError,
  });

  useEffect(() => {
    api
      .voiceStatus()
      .then((s) => setWhisperAvailable(s.transient_whisper_available))
      .catch(() => setWhisperAvailable(false));
  }, []);

  useEffect(() => {
    if (tts.enabled) {
      tts.speak(greetingNote ? `${greetingNote} ${prompt}` : prompt);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prompt, tts.enabled]);

  const initials = user.name
    .split(" ")
    .map((p) => p[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();

  // Countdown timer
  useEffect(() => {
    const id = window.setInterval(() => {
      setSecondsLeft((prev) => (prev > 0 ? prev - 1 : 0));
    }, 1000);
    return () => window.clearInterval(id);
  }, []);

  // Stop local media tracks cleanly when leaving the room
  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    };
  }, []);

  const handleFinishSession = useCallback(async () => {
    if (ending) return;
    setEnding(true);
    tts.stop();
    voice.stopCapture();
    try {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      const report = await api.endSession(token, session.session_id);
      onFinished(report);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not finalize interview.");
      setEnding(false);
    }
  }, [ending, onFinished, session.session_id, token, tts, voice]);

  const handleFocusInterruption = useCallback(
    async (type: "tab_hidden" | "window_blur" | "fullscreen_exit") => {
      try {
        const res = await api.postFocusEvent(token, session.session_id, type);
        setWarningCount(res.warning_count);
        setActiveAlert(res);
        if (res.severity === "orange" || res.severity === "red") {
          setModalOpen(true);
        }
        if (res.policy_action === "pause_limit" || res.policy_action === "end_limit") {
          streamRef.current?.getTracks().forEach((t) => t.stop());
          const report = await api.getReport(token, session.session_id);
          onFinished(report);
        }
      } catch {
        // Do not block interview UI if focus telemetry fails transiently
      }
    },
    [onFinished, session.session_id, token],
  );

  useFocusMonitor({
    enabled: !ending,
    suppressed: permissionPromptOpen || modalOpen,
    onFocusInterruption: handleFocusInterruption,
  });

  const toggleCamera = async () => {
    if (cameraOn && streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      if (videoRef.current) videoRef.current.srcObject = null;
      setCameraOn(false);
      return;
    }
    setPermissionPromptOpen(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: selectedMicId ? { deviceId: { exact: selectedMicId } } : false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setCameraOn(true);
      const devices = await navigator.mediaDevices.enumerateDevices();
      setAudioDevices(devices.filter((d) => d.kind === "audioinput"));
    } catch {
      setError("Camera permission unavailable — continuing cleanly in audio/text mode.");
    } finally {
      window.setTimeout(() => setPermissionPromptOpen(false), 600);
    }
  };

  const handleSubmit = async () => {
    const cleaned = answerText.trim();
    if (!cleaned || submitting) return;
    if (voice.recording) voice.stopCapture();
    setError(null);
    setSubmitting(true);
    try {
      const res = await api.submitAnswer(token, session.session_id, cleaned, voice.getMetrics());
      voice.resetMetrics();
      setAnswerText("");
      setGreetingNote(null);
      setAnsweredCount(res.questions_answered);
      setPrompt(res.interviewer_utterance);
      setPracticeFeedback(res.practice_feedback);
      setAdaptiveNote(res.adaptive_note ?? null);

      if (res.session_completed) {
        streamRef.current?.getTracks().forEach((t) => t.stop());
        const report = await api.getReport(token, session.session_id);
        onFinished(report);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not submit answer.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      void handleSubmit();
    }
  };

  const warningClass =
    warningCount >= 4 ? "warn-high" : warningCount >= 2 ? "warn-active" : "";

  return (
    <div className="room-shell">
      <header className="room-topbar">
        <div className="room-meta-group">
          <span className="room-title">
            PrepMate · {session.role.replace("_", " ").replace(/\b\w/g, (c) => c.toUpperCase())}
          </span>
          <span className="room-chip" id="room-timer" aria-label="Time remaining">
            {formatTimer(secondsLeft)}
          </span>
          <span className={`room-chip ${warningClass}`} id="room-warning-count">
            Focus warnings: {warningCount}/{session.max_warnings}
          </span>
          <span className="room-chip">
            Progress: {answeredCount}/{session.questions_planned}
          </span>
        </div>

        <button
          id="btn-end-interview"
          type="button"
          className="btn btn-danger-outline"
          style={{ color: "#fecaca", borderColor: "rgba(248,113,113,0.4)" }}
          disabled={ending}
          onClick={() => void handleFinishSession()}
        >
          {ending ? "Finishing..." : "End interview"}
        </button>
      </header>

      {activeAlert && !modalOpen && (
        <div
          className={`focus-banner ${
            activeAlert.severity === "amber"
              ? "amber"
              : activeAlert.severity === "neutral"
                ? "neutral"
                : "info"
          }`}
          role="status"
          id="focus-banner"
        >
          <span>{activeAlert.message}</span>
          <button
            type="button"
            className="room-btn"
            style={{ padding: "4px 10px", fontSize: 12 }}
            onClick={() => setActiveAlert(null)}
          >
            Dismiss
          </button>
        </div>
      )}

      <main className="room-stage">
        <section className="media-pane" aria-label="AI Interviewer">
          <div className="interviewer-stage">
            <img src="/maya-avatar.jpg" alt="Maya, AI Technical Interviewer" />
            <div className="media-overlay-label">
              <span className={`status-dot ${submitting || tts.speaking ? "busy" : ""}`} />
              <span>
                {created.interviewer_name} ·{" "}
                {submitting ? "Evaluating response..." : tts.speaking ? "Speaking" : "Listening"}
              </span>
            </div>
          </div>

          <div className="question-caption">
            {greetingNote && <p className="question-greeting">{greetingNote}</p>}
            <h1 className="question-active" id="active-question-text">
              {prompt}
            </h1>
          </div>
        </section>

        <section className="media-pane" aria-label="Candidate panel">
          <div className="candidate-stage">
            {cameraOn ? (
              <video ref={videoRef} autoPlay playsInline muted />
            ) : (
              <div className="camera-placeholder">
                <div className="candidate-avatar">{initials}</div>
                <span>Camera preview is off (local only — never uploaded)</span>
              </div>
            )}
            <div className="media-overlay-label">
              <span>{user.name} (You)</span>
            </div>
          </div>

          <div className="candidate-info">
            <div className="control-strip">
              <button
                id="btn-toggle-camera"
                type="button"
                className={`room-btn ${!cameraOn ? "off" : ""}`}
                onClick={() => void toggleCamera()}
              >
                {cameraOn ? "Turn camera off" : "Enable local camera"}
              </button>
              <button
                id="btn-toggle-mic"
                type="button"
                className={`room-btn ${micMuted ? "off" : ""}`}
                onClick={() => setMicMuted((prev) => !prev)}
              >
                {micMuted ? "Mic muted" : "Mic ready"}
              </button>
              {tts.supported && (
                <button
                  id="btn-toggle-tts"
                  type="button"
                  className="room-btn"
                  onClick={() => {
                    if (tts.enabled) {
                      tts.stop();
                      tts.setEnabled(false);
                    } else {
                      tts.setEnabled(true);
                    }
                  }}
                >
                  {tts.enabled ? "Voice: ON" : "Speak questions"}
                </button>
              )}
            </div>

            {audioDevices.length > 0 && (
              <select
                id="select-audio-device"
                className="room-select"
                aria-label="Audio input device"
                value={selectedMicId}
                onChange={(e) => setSelectedMicId(e.target.value)}
              >
                {audioDevices.map((d, i) => (
                  <option key={d.deviceId || i} value={d.deviceId}>
                    {d.label || `Microphone ${i + 1}`}
                  </option>
                ))}
              </select>
            )}

            {practiceFeedback && (
              <div className="practice-feedback-card" id="practice-feedback-card">
                <strong>
                  Practice turn check: {practiceFeedback.quality_score}/100 (
                  {practiceFeedback.relevance_label})
                </strong>
                <span>Coverage: {Math.round(practiceFeedback.coverage_ratio * 100)}%</span>
                {practiceFeedback.contradicted_concepts.length > 0 && (
                  <span>Check misconception: {practiceFeedback.contradicted_concepts[0]}</span>
                )}
                {adaptiveNote && <span>{adaptiveNote}</span>}
              </div>
            )}
          </div>
        </section>
      </main>

      <section className="room-composer" aria-label="Answer input">
        {error && (
          <div className="alert-error" role="alert">
            {error}
          </div>
        )}
        <div className="composer-box">
          <textarea
            id="answer-input"
            placeholder="Type your answer or click Voice Answer to dictate..."
            value={answerText}
            onChange={(e) => setAnswerText(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={submitting || ending || voice.transcribing}
          />
          <div className="composer-footer">
            <span className="composer-hint">
              {voice.recording
                ? "Listening… speak naturally, then click Stop & review before submitting."
                : voice.transcribing
                  ? "Transcribing transiently in RAM (audio discarded immediately)…"
                  : voice.usesBrowserVendorStt
                    ? "Voice dictation uses your browser's speech service (may leave device). Raw audio is never saved by PrepMate."
                    : session.mode === "live_mock"
                      ? "Live mock mode: scores are withheld until the interview ends. Ctrl+Enter to submit."
                      : "Practice mode: brief coaching signal appears after each turn. Ctrl+Enter to submit."}
            </span>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              {voice.supported && (
                <button
                  id="btn-voice-answer"
                  type="button"
                  className={`room-btn ${voice.recording ? "off" : ""}`}
                  disabled={micMuted || submitting || ending || voice.transcribing}
                  onClick={() => {
                    if (voice.recording) voice.stopCapture();
                    else void voice.startCapture();
                  }}
                >
                  {voice.recording
                    ? "Stop voice"
                    : voice.transcribing
                      ? "Transcribing…"
                      : "Voice answer"}
                </button>
              )}
              <button
                id="btn-submit-answer"
                type="button"
                className="btn btn-primary"
                disabled={!answerText.trim() || submitting || ending || voice.transcribing}
                onClick={() => void handleSubmit()}
              >
                {submitting ? "Evaluating..." : "Submit answer"}
              </button>
            </div>
          </div>
        </div>
      </section>

      {modalOpen && activeAlert && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" id="focus-modal">
          <div className={`modal-card ${activeAlert.severity === "red" ? "red" : "orange"}`}>
            <h2>
              {activeAlert.severity === "red"
                ? `Final Focus Warning (${warningCount}/${session.max_warnings})`
                : `Focus Warning (${warningCount}/${session.max_warnings})`}
            </h2>
            <p style={{ fontSize: 14, color: "var(--ink-secondary)" }}>{activeAlert.message}</p>
            <button
              id="btn-resume-interview"
              type="button"
              className="btn btn-primary"
              onClick={() => {
                setModalOpen(false);
                setActiveAlert(null);
              }}
            >
              {activeAlert.severity === "red" ? "I Understand, Resume" : "Resume Interview"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
