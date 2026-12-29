import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import type {
  AuthResponse,
  RoleOut,
  SessionCreatedResponse,
  SessionReportOut,
  SessionStateOut,
  TopicPerformanceOut,
  UserOut,
} from "./api/client";
import { AuthView } from "./components/AuthView";
import { InterviewRoom } from "./components/InterviewRoom";
import { ReportView } from "./components/ReportView";
import { SetupView } from "./components/SetupView";

type View = "auth" | "setup" | "room" | "report";
const TOKEN_KEY = "prepmate_jwt";

export default function App() {
  const [token, setToken] = useState<string | null>(() => localStorage.getItem(TOKEN_KEY));
  const [user, setUser] = useState<UserOut | null>(null);
  const [view, setView] = useState<View>("auth");
  const [roles, setRoles] = useState<RoleOut[]>([]);
  const [sessions, setSessions] = useState<SessionStateOut[]>([]);
  const [topicPerformance, setTopicPerformance] = useState<TopicPerformanceOut[]>([]);
  const [activeSession, setActiveSession] = useState<SessionCreatedResponse | null>(null);
  const [report, setReport] = useState<SessionReportOut | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadWorkspace = useCallback(async (jwt: string) => {
    const [me, roleList, sessionList, topicPerf] = await Promise.all([
      api.me(jwt),
      api.listRoles(),
      api.listSessions(jwt),
      api.getTopicPerformance(jwt),
    ]);
    setUser(me);
    setRoles(roleList);
    setSessions(sessionList);
    setTopicPerformance(topicPerf);
    setView("setup");
  }, []);

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: "instant" });
  }, [view]);

  useEffect(() => {
    if (!token) return;
    loadWorkspace(token).catch(() => {
      localStorage.removeItem(TOKEN_KEY);
      setToken(null);
      setUser(null);
      setView("auth");
    });
  }, [token, loadWorkspace]);

  const handleAuthenticated = async (auth: AuthResponse) => {
    localStorage.setItem(TOKEN_KEY, auth.access_token);
    setToken(auth.access_token);
    setUser(auth.user);
    await loadWorkspace(auth.access_token);
  };

  const handleLogout = () => {
    localStorage.removeItem(TOKEN_KEY);
    setToken(null);
    setUser(null);
    setActiveSession(null);
    setReport(null);
    setError(null);
    setView("auth");
  };

  const handleStartInterview = async (config: {
    role: string;
    difficulty: string;
    duration_minutes: number;
    mode: "live_mock" | "practice";
    focus_policy: "five_warning_pause" | "five_warning_strict" | "warn_only";
    consent_acknowledged: boolean;
    consent_save_transcript: boolean;
  }) => {
    if (!token) return;
    setError(null);
    setBusy(true);
    try {
      const created = await api.createSession(token, config);
      setActiveSession(created);
      setView("room");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start session.");
    } finally {
      setBusy(false);
    }
  };

  const handleFinished = (rep: SessionReportOut) => {
    setReport(rep);
    setActiveSession(null);
    setView("report");
  };

  const handleOpenReport = async (sessionId: string) => {
    if (!token) return;
    try {
      const rep = await api.getReport(token, sessionId);
      setReport(rep);
      setView("report");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load report.");
    }
  };

  const handleClearTranscripts = async () => {
    if (!token) return;
    const res = await api.clearTranscripts(token);
    if (report) {
      setReport(await api.getReport(token, report.session_id));
    }
    window.alert(`Cleared ${res.transcripts_cleared} saved transcript(s). Numeric scores kept.`);
  };

  const handleDeleteAccount = async () => {
    if (!token) return;
    const confirmed = window.confirm(
      "Permanently delete your account and ALL interview history? This cannot be undone.",
    );
    if (!confirmed) return;
    await api.deleteAccount(token);
    handleLogout();
  };

  if (view === "room" && token && user && activeSession) {
    return (
      <InterviewRoom
        token={token}
        user={user}
        created={activeSession}
        onFinished={handleFinished}
      />
    );
  }

  if (view === "report" && report) {
    return (
      <ReportView
        report={report}
        onBackToSetup={() => {
          if (token) void loadWorkspace(token);
          else setView("setup");
        }}
        onClearTranscripts={() => void handleClearTranscripts()}
      />
    );
  }

  if (view === "setup" && user) {
    return (
      <SetupView
        user={user}
        roles={roles}
        sessions={sessions}
        topicPerformance={topicPerformance}
        busy={busy}
        error={error}
        onStart={(cfg) => void handleStartInterview(cfg)}
        onOpenReport={(sid) => void handleOpenReport(sid)}
        onClearTranscripts={() => void handleClearTranscripts()}
        onDeleteAccount={() => void handleDeleteAccount()}
        onLogout={handleLogout}
      />
    );
  }

  return <AuthView onAuthenticated={(a) => void handleAuthenticated(a)} />;
}
