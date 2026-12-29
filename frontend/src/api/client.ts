/**
 * Strongly typed REST client for the PrepMate FastAPI backend.
 * Uses `/api` by default so Vite's dev proxy handles localhost:8000 cleanly.
 */

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined) || "/api";

export interface UserOut {
  user_id: string;
  name: string;
  email: string;
  created_at: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  expires_in_minutes: number;
  user: UserOut;
}

export interface RoleOut {
  role_id: string;
  role_name: "data_scientist" | "sde" | "ai_engineer" | "ml_engineer";
  display_name: string;
  question_count: number;
}

const ROLE_LABELS: Record<string, string> = {
  data_scientist: "Data Scientist",
  sde: "SDE",
  ai_engineer: "AI Engineer",
  ml_engineer: "ML Engineer",
};

export function formatRoleName(role: string): string {
  return (
    ROLE_LABELS[role] ??
    role.replaceAll("_", " ").replace(/\b\w/g, (ch) => ch.toUpperCase())
  );
}

export interface SessionStateOut {
  session_id: string;
  role: string;
  difficulty: string;
  duration_minutes: number;
  mode: "live_mock" | "practice";
  focus_policy: string;
  consent_save_transcript: boolean;
  session_status: string;
  warning_count: number;
  max_warnings: number;
  questions_planned: number;
  questions_answered: number;
  current_question_index: number;
  current_question_id: string | null;
  last_interviewer_prompt: string | null;
  start_time: string;
  end_time: string | null;
}

export interface SessionCreatedResponse {
  session: SessionStateOut;
  greeting: string;
  opening_question: string;
  interviewer_name: string;
}

export interface PracticeFeedbackOut {
  relevance_label: string;
  coverage_ratio: number;
  quality_score: number;
  missing_concepts: string[];
  contradicted_concepts: string[];
}

export interface VoiceMetricsInput {
  input_mode: "text" | "voice_browser_stt" | "voice_whisper_transient";
  duration_seconds?: number;
  pause_count?: number;
  longest_pause_seconds?: number;
}

export interface TopicPerformanceOut {
  topic: string;
  average_score: number;
  questions_attempted: number;
}

export interface SubmitAnswerResponse {
  session_id: string;
  turn_index: number;
  session_status: string;
  interviewer_utterance: string;
  interviewer_intent: string;
  questions_answered: number;
  questions_planned: number;
  current_question_id: string | null;
  active_difficulty?: string | null;
  practice_feedback: PracticeFeedbackOut | null;
  adaptive_note?: string | null;
  session_completed: boolean;
}

export interface FocusEventResponse {
  session_id: string;
  event_type: string;
  counted_as_warning: boolean;
  warning_count: number;
  max_warnings: number;
  severity: "info" | "amber" | "orange" | "red" | "limit_reached" | "neutral";
  policy_action: "none" | "warn" | "warn_only" | "pause_limit" | "end_limit";
  message: string;
  session_status: string;
}

export interface RecommendationOut {
  recommendation_id?: string | null;
  recommended_topic: string;
  recommended_question: string;
  recommendation_reason: string;
}

export interface TurnReportOut {
  turn_index: number;
  question_id: string;
  topic: string;
  turn_type: string;
  interviewer_prompt: string;
  transcript: string | null;
  relevance_score: number;
  similarity_score: number;
  concept_coverage: number;
  quality_score: number;
  model_version: string;
  missed_concepts: string[];
  contradicted_concepts: string[];
}

export interface SessionReportOut {
  session_id: string;
  role: string;
  difficulty: string;
  mode: string;
  session_status: string;
  start_time: string;
  end_time: string | null;
  duration_seconds: number | null;
  overall_score: number | null;
  questions_planned: number;
  questions_attempted: number;
  technical_assessment: {
    avg_relevance: number;
    avg_similarity: number;
    avg_concept_coverage: number;
    topic_breakdown: TopicPerformanceOut[];
    missed_concepts: string[];
    contradicted_concepts: string[];
    recommended_next_difficulty: string;
  };
  communication_indicators: {
    avg_word_count: number;
    example_rate: number;
    avg_repetition_ratio: number;
    avg_filler_rate: number;
    voice_turn_count?: number;
    avg_speaking_pace_wpm?: number | null;
    avg_response_duration_sec?: number | null;
    total_pauses?: number;
    disclaimer: string;
  };
  focus_report: {
    warning_count: number;
    max_warnings: number;
    session_status: string;
    events: { event_type: string; warning_number: number; event_timestamp: string }[];
    disclaimer: string;
  };
  recommendations: RecommendationOut[];
  turns: TurnReportOut[];
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  token?: string | null,
): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...((options.headers as Record<string, string> | undefined) ?? {}),
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  const resp = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const rawText = await resp.text();
      if (rawText) {
        try {
          const body = JSON.parse(rawText) as { detail?: string };
          if (body.detail) detail = body.detail;
        } catch {
          detail = `${detail}: ${rawText.slice(0, 140)}`;
        }
      }
    } catch {
      // ignore body read error
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export const api = {
  register(name: string, email: string, password: string) {
    return request<AuthResponse>("/auth/register", {
      method: "POST",
      body: JSON.stringify({ name, email, password }),
    });
  },
  login(email: string, password: string) {
    return request<AuthResponse>("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    });
  },
  me(token: string) {
    return request<UserOut>("/auth/me", {}, token);
  },
  listRoles() {
    return request<RoleOut[]>("/roles");
  },
  listSessions(token: string) {
    return request<SessionStateOut[]>("/sessions", {}, token);
  },
  createSession(
    token: string,
    body: {
      role: string;
      difficulty: string;
      duration_minutes: number;
      mode: "live_mock" | "practice";
      focus_policy: "five_warning_pause" | "five_warning_strict" | "warn_only";
      consent_acknowledged: boolean;
      consent_save_transcript: boolean;
    },
  ) {
    return request<SessionCreatedResponse>(
      "/sessions",
      { method: "POST", body: JSON.stringify(body) },
      token,
    );
  },
  submitAnswer(
    token: string,
    sessionId: string,
    answerText: string,
    voiceMetrics?: VoiceMetricsInput,
  ) {
    return request<SubmitAnswerResponse>(
      `/sessions/${sessionId}/answers`,
      {
        method: "POST",
        body: JSON.stringify({
          answer_text: answerText,
          voice_metrics: voiceMetrics ?? null,
        }),
      },
      token,
    );
  },
  getTopicPerformance(token: string) {
    return request<TopicPerformanceOut[]>("/performance/topics", {}, token);
  },
  voiceStatus() {
    return request<{
      transient_whisper_available: boolean;
      provider: string;
      raw_audio_retained: boolean;
    }>("/voice/status");
  },
  async transcribeAudio(token: string, audioBlob: Blob) {
    const form = new FormData();
    form.append("audio", audioBlob, "answer.webm");
    const resp = await fetch(`${API_BASE}/voice/transcribe`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
      body: form,
    });
    if (!resp.ok) {
      let detail = `Transcription failed (${resp.status})`;
      try {
        const body = (await resp.json()) as { detail?: string };
        if (body.detail) detail = body.detail;
      } catch {
        // ignore parse error
      }
      throw new Error(detail);
    }
    return (await resp.json()) as {
      transcript: string;
      provider: string;
      retained: boolean;
      privacy_note: string;
    };
  },
  postFocusEvent(
    token: string,
    sessionId: string,
    eventType:
      | "tab_hidden"
      | "window_blur"
      | "fullscreen_exit"
      | "mic_disconnected"
      | "background_noise",
  ) {
    return request<FocusEventResponse>(
      `/sessions/${sessionId}/focus-events`,
      { method: "POST", body: JSON.stringify({ event_type: eventType }) },
      token,
    );
  },
  endSession(token: string, sessionId: string) {
    return request<SessionReportOut>(`/sessions/${sessionId}/end`, { method: "POST" }, token);
  },
  getReport(token: string, sessionId: string) {
    return request<SessionReportOut>(`/sessions/${sessionId}/report`, {}, token);
  },
  clearTranscripts(token: string) {
    return request<{ status: string; transcripts_cleared: number }>(
      "/account/transcripts",
      { method: "DELETE" },
      token,
    );
  },
  deleteAccount(token: string) {
    return request<{ status: string; user_deleted: boolean }>(
      "/account/data",
      { method: "DELETE" },
      token,
    );
  },
};
