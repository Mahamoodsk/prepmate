import { useState } from "react";
import { formatRoleName } from "../api/client";
import type { RoleOut, SessionStateOut, TopicPerformanceOut, UserOut } from "../api/client";

interface SetupViewProps {
  user: UserOut;
  roles: RoleOut[];
  sessions: SessionStateOut[];
  topicPerformance: TopicPerformanceOut[];
  busy: boolean;
  error: string | null;
  onStart: (config: {
    role: string;
    difficulty: string;
    duration_minutes: number;
    mode: "live_mock" | "practice";
    focus_policy: "five_warning_pause" | "five_warning_strict" | "warn_only";
    consent_acknowledged: boolean;
    consent_save_transcript: boolean;
  }) => void;
  onOpenReport: (sessionId: string) => void;
  onClearTranscripts: () => void;
  onDeleteAccount: () => void;
  onLogout: () => void;
}

export function SetupView({
  user,
  roles,
  sessions,
  topicPerformance,
  busy,
  error,
  onStart,
  onOpenReport,
  onClearTranscripts,
  onDeleteAccount,
  onLogout,
}: SetupViewProps) {
  const [role, setRole] = useState("data_scientist");
  const [difficulty, setDifficulty] = useState("medium");
  const [duration, setDuration] = useState(15);
  const [mode, setMode] = useState<"live_mock" | "practice">("live_mock");
  const [focusPolicy, setFocusPolicy] = useState<
    "five_warning_pause" | "five_warning_strict" | "warn_only"
  >("five_warning_pause");
  const [consentAck, setConsentAck] = useState(false);
  const [saveTranscript, setSaveTranscript] = useState(false);

  const handleLaunch = () => {
    onStart({
      role,
      difficulty,
      duration_minutes: duration,
      mode,
      focus_policy: mode === "practice" ? "warn_only" : focusPolicy,
      consent_acknowledged: consentAck,
      consent_save_transcript: saveTranscript,
    });
  };

  return (
    <div className="page-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">PM</span>
          <span>PrepMate</span>
        </div>
        <div className="topbar-right">
          <span className="user-chip">{user.name}</span>
          <button id="btn-logout" type="button" className="btn btn-ghost" onClick={onLogout}>
            Sign out
          </button>
        </div>
      </header>

      <main className="container">
        <div className="setup-header">
          <h1>Configure your mock interview</h1>
          <p>
            Choose your role, session length, and interview mode. Review the privacy notice and
            distraction-aware focus policy before entering the interview room.
          </p>
        </div>

        <div className="setup-grid">
          <section className="surface-card" aria-label="Interview configuration">
            <div className="section-label">1. Target Role</div>
            <div className="role-grid">
              {roles.map((r) => {
                const available = r.question_count > 0;
                const selected = role === r.role_name;
                return (
                  <button
                    key={r.role_id}
                    id={`role-btn-${r.role_name}`}
                    type="button"
                    disabled={!available}
                    className={`role-option ${selected ? "selected" : ""}`}
                    onClick={() => setRole(r.role_name)}
                  >
                    <span className="role-option-title">{r.display_name}</span>
                    <span className="role-option-meta">
                      {available ? `${r.question_count} questions ready` : "Coming soon"}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="section-label">2. Session Settings</div>
            <div className="config-row">
              <div className="field">
                <label htmlFor="setup-difficulty">Difficulty</label>
                <select
                  id="setup-difficulty"
                  value={difficulty}
                  onChange={(e) => setDifficulty(e.target.value)}
                >
                  <option value="easy">Easy (foundations)</option>
                  <option value="medium">Medium (placement)</option>
                  <option value="hard">Hard (deep dives)</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="setup-duration">Duration</label>
                <select
                  id="setup-duration"
                  value={duration}
                  onChange={(e) => setDuration(Number(e.target.value))}
                >
                  <option value={15}>15 min (4 questions)</option>
                  <option value={30}>30 min (6 questions)</option>
                  <option value={45}>45 min (8 questions)</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="setup-mode">Mode</label>
                <select
                  id="setup-mode"
                  value={mode}
                  onChange={(e) => setMode(e.target.value as "live_mock" | "practice")}
                >
                  <option value="live_mock">Live Mock (realistic)</option>
                  <option value="practice">Practice (turn hints)</option>
                </select>
              </div>
            </div>

            {mode === "live_mock" && (
              <div className="field" style={{ maxWidth: 320 }}>
                <label htmlFor="setup-focus-policy">5-Warning Focus Policy</label>
                <select
                  id="setup-focus-policy"
                  value={focusPolicy}
                  onChange={(e) =>
                    setFocusPolicy(
                      e.target.value as "five_warning_pause" | "five_warning_strict" | "warn_only",
                    )
                  }
                >
                  <option value="five_warning_pause">Pause at 5/5 &amp; keep partial report</option>
                  <option value="five_warning_strict">End strictly at 5/5</option>
                  <option value="warn_only">Warn only (never pause)</option>
                </select>
              </div>
            )}

            <div className="policy-box">
              <h3>Focus Mode &amp; Privacy Boundaries</h3>
              <ul className="policy-list">
                <li>
                  Tracks only browser tab visibility and window blur events (debounced so one
                  Alt+Tab counts once). Cannot lock your OS or see other tabs/apps.
                </li>
                <li>
                  Warnings escalate from 1/5 to 5/5. Background noise and mic disconnects show
                  neutral alerts and <strong>never</strong> count as warnings.
                </li>
                <li>
                  Camera preview stays strictly local in your browser. Zero raw audio or video is
                  ever uploaded or stored.
                </li>
              </ul>
            </div>

            <label className="check-row" htmlFor="consent-ack">
              <input
                id="consent-ack"
                type="checkbox"
                checked={consentAck}
                onChange={(e) => setConsentAck(e.target.checked)}
              />
              <span>
                I understand the distraction-aware 5-warning focus policy and privacy boundaries.
              </span>
            </label>

            <label className="check-row" htmlFor="consent-transcript">
              <input
                id="consent-transcript"
                type="checkbox"
                checked={saveTranscript}
                onChange={(e) => setSaveTranscript(e.target.checked)}
              />
              <span>
                Optional: save my answer text for review in the post-interview report. Leave
                unchecked to keep only numeric scores.
              </span>
            </label>

            {error && (
              <div className="alert-error" role="alert">
                {error}
              </div>
            )}

            <button
              id="btn-start-interview"
              type="button"
              className="btn btn-primary btn-lg"
              style={{ width: "100%", marginTop: 8 }}
              disabled={!consentAck || busy}
              onClick={handleLaunch}
            >
              {busy ? "Preparing interview room..." : "Enter Live Interview Room"}
            </button>
          </section>

          <aside className="surface-card" aria-label="Session history and privacy controls">
            {topicPerformance.some((t) => t.average_score < 75) && (
              <div className="policy-box" style={{ marginBottom: 20 }}>
                <h3>Personalised Focus Plan</h3>
                <p style={{ fontSize: 13, color: "var(--ink-secondary)" }}>
                  Your next interview will prioritize weaker topics first:{" "}
                  <strong>
                    {topicPerformance
                      .filter((t) => t.average_score < 75)
                      .slice(0, 3)
                      .map((t) => `${t.topic.replaceAll("_", " ")} (${t.average_score.toFixed(0)})`)
                      .join(", ")}
                  </strong>
                  .
                </p>
              </div>
            )}

            <div className="section-label">Recent Sessions</div>
            {sessions.length === 0 ? (
              <p style={{ fontSize: 13, color: "var(--ink-muted)", marginTop: 8 }}>
                No mock interviews yet. Complete your first session to unlock topic-wise mastery
                and personalised recommendations.
              </p>
            ) : (
              <div className="history-list">
                {sessions.slice(0, 6).map((s) => (
                  <div key={s.session_id} className="history-item">
                    <div>
                      <div className="history-title">
                        {formatRoleName(s.role)} · {s.difficulty}
                      </div>
                      <div className="history-meta">
                        {s.session_status.replaceAll("_", " ")} · {s.questions_answered}/
                        {s.questions_planned} turns · {s.warning_count}/5 warnings
                      </div>
                    </div>
                    {s.session_status !== "in_progress" && (
                      <button
                        type="button"
                        className="btn btn-secondary"
                        style={{ padding: "6px 12px", fontSize: 12 }}
                        onClick={() => onOpenReport(s.session_id)}
                      >
                        Report
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}

            <div className="privacy-actions">
              <button
                id="btn-clear-transcripts"
                type="button"
                className="btn btn-secondary"
                style={{ fontSize: 12, padding: "8px 12px" }}
                onClick={onClearTranscripts}
              >
                Clear saved transcripts
              </button>
              <button
                id="btn-delete-account"
                type="button"
                className="btn btn-danger-outline"
                style={{ fontSize: 12, padding: "8px 12px" }}
                onClick={onDeleteAccount}
              >
                Delete account &amp; data
              </button>
            </div>
          </aside>
        </div>
      </main>
    </div>
  );
}
