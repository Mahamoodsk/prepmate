import { useState } from "react";
import type { FormEvent } from "react";
import { api } from "../api/client";
import type { AuthResponse } from "../api/client";

interface AuthViewProps {
  onAuthenticated: (auth: AuthResponse) => void;
}

export function AuthView({ onAuthenticated }: AuthViewProps) {
  const [mode, setMode] = useState<"login" | "register">("register");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const auth =
        mode === "register"
          ? await api.register(name.trim(), email.trim(), password)
          : await api.login(email.trim(), password);
      onAuthenticated(auth);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="auth-page">
      <section className="auth-hero" aria-label="About PrepMate">
        <div className="brand">
          <span className="brand-mark">PM</span>
          <span>PrepMate</span>
        </div>

        <div className="hero-copy">
          <h1>Practice technical interviews that feel like the real room.</h1>
          <p>
            Meet Maya, your one-on-one mock interviewer. Every response is assessed by a
            separate ML and NLI evaluation pipeline for relevance, concept coverage, and
            factual contradictions—never by an ungrounded chatbot score.
          </p>

          <div className="hero-pillars">
            <div className="pillar-row">
              <span className="pillar-key">ML EVAL</span>
              <span>Separate deterministic NLP scorer with concept-level diagnostics</span>
            </div>
            <div className="pillar-row">
              <span className="pillar-key">FOCUS</span>
              <span>Transparent 5-warning distraction-aware session discipline</span>
            </div>
            <div className="pillar-row">
              <span className="pillar-key">PRIVACY</span>
              <span>Zero raw audio or video stored; opt-in transcripts &amp; instant wipe</span>
            </div>
          </div>
        </div>

        <p className="auth-footnote">
          Stage 2 preview · Data Scientist role seeded (56 questions across 11 topics)
        </p>
      </section>

      <main className="auth-form-panel">
        <div className="surface-card auth-card">
          <h2>{mode === "register" ? "Create your account" : "Welcome back"}</h2>
          <p className="auth-subtitle">
            {mode === "register"
              ? "Start your first distraction-aware mock interview."
              : "Sign in to resume prep and review past assessments."}
          </p>

          <div className="segmented" role="tablist" aria-label="Authentication mode">
            <button
              id="auth-tab-register"
              type="button"
              role="tab"
              aria-selected={mode === "register"}
              className={mode === "register" ? "active" : ""}
              onClick={() => {
                setMode("register");
                setError(null);
              }}
            >
              Sign up
            </button>
            <button
              id="auth-tab-login"
              type="button"
              role="tab"
              aria-selected={mode === "login"}
              className={mode === "login" ? "active" : ""}
              onClick={() => {
                setMode("login");
                setError(null);
              }}
            >
              Sign in
            </button>
          </div>

          {error && (
            <div className="alert-error" role="alert" id="auth-error">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit}>
            {mode === "register" && (
              <div className="field">
                <label htmlFor="auth-name">Full name</label>
                <input
                  id="auth-name"
                  type="text"
                  required
                  minLength={2}
                  autoComplete="name"
                  placeholder="Asha Verma"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
              </div>
            )}

            <div className="field">
              <label htmlFor="auth-email">Email</label>
              <input
                id="auth-email"
                type="email"
                required
                autoComplete="email"
                placeholder="you@university.edu"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>

            <div className="field">
              <label htmlFor="auth-password">Password</label>
              <input
                id="auth-password"
                type="password"
                required
                minLength={mode === "register" ? 8 : 1}
                autoComplete={mode === "register" ? "new-password" : "current-password"}
                placeholder={mode === "register" ? "At least 8 characters" : "Enter password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            </div>

            <button
              id="auth-submit"
              type="submit"
              className="btn btn-primary btn-lg"
              style={{ width: "100%", marginTop: 6 }}
              disabled={busy}
            >
              {busy
                ? "Please wait..."
                : mode === "register"
                  ? "Create account & continue"
                  : "Sign in"}
            </button>
          </form>
        </div>
      </main>
    </div>
  );
}
