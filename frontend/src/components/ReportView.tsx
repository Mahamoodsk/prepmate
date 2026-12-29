import type { SessionReportOut } from "../api/client";

interface ReportViewProps {
  report: SessionReportOut;
  onBackToSetup: () => void;
  onClearTranscripts: () => void;
}

function pct(val: number): number {
  return Math.max(0, Math.min(100, Math.round(val * 100)));
}

function formatStatus(status: string): string {
  const map: Record<string, string> = {
    completed: "Completed",
    ended_user: "Ended by user",
    ended_focus_limit: "Paused (5/5 focus warnings)",
    in_progress: "In progress",
  };
  return map[status] ?? status.replaceAll("_", " ");
}

export function ReportView({ report, onBackToSetup, onClearTranscripts }: ReportViewProps) {
  const scoreDisplay = report.overall_score !== null ? report.overall_score.toFixed(1) : "—";
  const tech = report.technical_assessment;
  const comm = report.communication_indicators;
  const focus = report.focus_report;

  return (
    <div className="page-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">PM</span>
          <span>PrepMate</span>
        </div>
        <div className="topbar-right">
          <button id="btn-back-setup" type="button" className="btn btn-primary" onClick={onBackToSetup}>
            New interview
          </button>
        </div>
      </header>

      <main className="container">
        <section className="surface-card report-hero" aria-label="Overall assessment">
          <div className="score-tile" id="report-overall-score">
            <span className="score-value">{scoreDisplay}</span>
            <span className="score-denom">out of 100</span>
          </div>

          <div>
            <div className="section-label">Interview Assessment Report</div>
            <h1 style={{ fontSize: 28, marginBottom: 6 }}>
              {report.role.replace("_", " ").replace(/\b\w/g, (c) => c.toUpperCase())} ·{" "}
              {report.difficulty}
            </h1>
            <p style={{ color: "var(--ink-secondary)", fontSize: 14 }}>
              Status: <strong>{formatStatus(report.session_status)}</strong> · Next
              recommended difficulty: <strong>{tech.recommended_next_difficulty}</strong>
            </p>

            <div className="stat-row">
              <div className="stat-block">
                <span className="stat-label">Questions attempted</span>
                <span className="stat-value">
                  {report.questions_attempted}/{report.questions_planned}
                </span>
              </div>
              <div className="stat-block">
                <span className="stat-label">Duration</span>
                <span className="stat-value">
                  {report.duration_seconds !== null
                    ? `${Math.max(1, Math.round(report.duration_seconds / 60))} min`
                    : "—"}
                </span>
              </div>
              <div className="stat-block">
                <span className="stat-label">Focus warnings</span>
                <span className="stat-value">
                  {focus.warning_count}/{focus.max_warnings}
                </span>
              </div>
            </div>
          </div>
        </section>

        <div className="report-grid">
          <section className="surface-card" aria-label="Technical assessment">
            <div className="section-label">Technical Assessment</div>
            <div className="metric-bar-row">
              <div className="metric-bar-head">
                <span>Answer relevance</span>
                <span>{pct(tech.avg_relevance)}%</span>
              </div>
              <div className="metric-bar-track">
                <div className="metric-bar-fill" style={{ width: `${pct(tech.avg_relevance)}%` }} />
              </div>
            </div>
            <div className="metric-bar-row">
              <div className="metric-bar-head">
                <span>Semantic similarity</span>
                <span>{pct(tech.avg_similarity)}%</span>
              </div>
              <div className="metric-bar-track">
                <div className="metric-bar-fill" style={{ width: `${pct(tech.avg_similarity)}%` }} />
              </div>
            </div>
            <div className="metric-bar-row">
              <div className="metric-bar-head">
                <span>Concept coverage</span>
                <span>{pct(tech.avg_concept_coverage)}%</span>
              </div>
              <div className="metric-bar-track">
                <div
                  className="metric-bar-fill"
                  style={{ width: `${pct(tech.avg_concept_coverage)}%` }}
                />
              </div>
            </div>

            {tech.topic_breakdown.length > 0 && (
              <>
                <div className="section-label" style={{ marginTop: 18 }}>
                  Topic Breakdown
                </div>
                {tech.topic_breakdown.map((t) => (
                  <div key={t.topic} className="metric-bar-row">
                    <div className="metric-bar-head">
                      <span style={{ textTransform: "capitalize" }}>
                        {t.topic.replaceAll("_", " ")}
                      </span>
                      <span>{t.average_score}/100</span>
                    </div>
                    <div className="metric-bar-track">
                      <div className="metric-bar-fill" style={{ width: `${t.average_score}%` }} />
                    </div>
                  </div>
                ))}
              </>
            )}
          </section>

          <section className="surface-card" aria-label="Knowledge gaps and focus report">
            <div className="section-label">Concepts to Revisit</div>
            {tech.contradicted_concepts.length === 0 && tech.missed_concepts.length === 0 ? (
              <p style={{ fontSize: 13, color: "var(--ink-secondary)" }}>
                No missed or contradicted concepts flagged across attempted turns.
              </p>
            ) : (
              <div style={{ display: "grid", gap: 8 }}>
                {tech.contradicted_concepts.slice(0, 4).map((c) => (
                  <div key={`con-${c}`} className="concept-item contra">
                    <strong>Possible misconception:</strong> {c}
                  </div>
                ))}
                {tech.missed_concepts.slice(0, 4).map((c) => (
                  <div key={`miss-${c}`} className="concept-item">
                    <strong>Missed / partial:</strong> {c}
                  </div>
                ))}
              </div>
            )}

            <div className="section-label" style={{ marginTop: 22 }}>
              Structure &amp; Delivery Indicators
            </div>
            <div className="stat-row" style={{ marginTop: 6 }}>
              <div className="stat-block">
                <span className="stat-label">Avg words</span>
                <span className="stat-value">{comm.avg_word_count}</span>
              </div>
              <div className="stat-block">
                <span className="stat-label">Example rate</span>
                <span className="stat-value">{pct(comm.example_rate)}%</span>
              </div>
              <div className="stat-block">
                <span className="stat-label">Filler rate</span>
                <span className="stat-value">{pct(comm.avg_filler_rate)}%</span>
              </div>
              {(comm.voice_turn_count ?? 0) > 0 && (
                <>
                  <div className="stat-block">
                    <span className="stat-label">Speaking pace</span>
                    <span className="stat-value">
                      {comm.avg_speaking_pace_wpm !== null &&
                      comm.avg_speaking_pace_wpm !== undefined
                        ? `${comm.avg_speaking_pace_wpm} WPM`
                        : "—"}
                    </span>
                  </div>
                  <div className="stat-block">
                    <span className="stat-label">Pauses (&gt;2s)</span>
                    <span className="stat-value">{comm.total_pauses ?? 0}</span>
                  </div>
                </>
              )}
            </div>
            <p className="disclaimer">{comm.disclaimer}</p>
            <p className="disclaimer">{focus.disclaimer}</p>
          </section>
        </div>

        {report.recommendations.length > 0 && (
          <section className="surface-card" style={{ marginBottom: 20 }}>
            <div className="section-label">Personalised Next Steps</div>
            <div className="turn-list">
              {report.recommendations.map((rec, idx) => (
                <div key={rec.recommendation_id ?? idx} className="turn-card">
                  <div className="turn-head">
                    <strong style={{ textTransform: "capitalize" }}>
                      {rec.recommended_topic.replaceAll("_", " ")}
                    </strong>
                  </div>
                  <p style={{ fontSize: 14 }}>{rec.recommended_question}</p>
                  <p style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                    {rec.recommendation_reason}
                  </p>
                </div>
              ))}
            </div>
          </section>
        )}

        <section className="surface-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div className="section-label" style={{ marginBottom: 0 }}>
              Turn-by-Turn Evaluation
            </div>
            <button
              type="button"
              className="btn btn-secondary"
              style={{ fontSize: 12, padding: "6px 12px" }}
              onClick={onClearTranscripts}
            >
              Clear saved transcripts
            </button>
          </div>
          <div className="turn-list">
            {report.turns.map((turn) => (
              <article key={turn.turn_index} className="turn-card">
                <div className="turn-head">
                  <strong style={{ textTransform: "capitalize", fontSize: 14 }}>
                    Turn {turn.turn_index + 1} · {turn.topic.replaceAll("_", " ")} ({turn.turn_type})
                  </strong>
                  <span className="stat-value">{turn.quality_score.toFixed(1)}/100</span>
                </div>
                <p style={{ fontSize: 13, color: "var(--ink-secondary)" }}>
                  <em>Prompt:</em> {turn.interviewer_prompt}
                </p>
                <p style={{ fontSize: 13 }}>
                  <em>Your answer:</em>{" "}
                  {turn.transcript ?? (
                    <span style={{ color: "var(--ink-muted)" }}>
                      Not stored (privacy opt-out or cleared)
                    </span>
                  )}
                </p>
                <span className="history-meta">model: {turn.model_version}</span>
              </article>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}
