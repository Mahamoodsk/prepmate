import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { VoiceMetricsInput } from "../api/client";

/**
 * Speaks Maya's questions aloud using the browser's built-in SpeechSynthesis API.
 * Runs fully locally with zero API keys or audio transmission.
 */
export function useInterviewerSpeech() {
  const supported = typeof window !== "undefined" && "speechSynthesis" in window;
  const [enabled, setEnabled] = useState(false);
  const [speaking, setSpeaking] = useState(false);

  const stop = useCallback(() => {
    if (!supported) return;
    window.speechSynthesis.cancel();
    setSpeaking(false);
  }, [supported]);

  const speak = useCallback(
    (text: string) => {
      if (!supported || !enabled || !text.trim()) return;
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 0.98;
      utter.pitch = 1.0;
      const voices = window.speechSynthesis.getVoices();
      const preferred =
        voices.find((v) => /en[-_](IN|GB|US)/i.test(v.lang) && /female|samantha|aria|zira/i.test(v.name)) ||
        voices.find((v) => /^en/i.test(v.lang));
      if (preferred) utter.voice = preferred;
      utter.onstart = () => setSpeaking(true);
      utter.onend = () => setSpeaking(false);
      utter.onerror = () => setSpeaking(false);
      window.speechSynthesis.speak(utter);
    },
    [enabled, supported],
  );

  useEffect(() => stop, [stop]);

  return { supported, enabled, speaking, setEnabled, speak, stop };
}

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type SpeechCtor = new () => SpeechRecognitionLike;

function getSpeechRecognitionCtor(): SpeechCtor | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as {
    SpeechRecognition?: SpeechCtor;
    webkitSpeechRecognition?: SpeechCtor;
  };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

interface UseVoiceCaptureOptions {
  token: string;
  whisperAvailable: boolean;
  onTranscriptAppend: (text: string) => void;
  onError: (msg: string) => void;
}

/**
 * Manages transient voice answers:
 * 1. If server `faster-whisper` is available, records RAM-only Blob -> POST /voice/transcribe.
 * 2. Otherwise falls back to browser SpeechRecognition (with explicit vendor disclosure).
 * Tracks objective timing metadata (duration, pauses > 2s) locally.
 */
export function useVoiceCapture({
  token,
  whisperAvailable,
  onTranscriptAppend,
  onError,
}: UseVoiceCaptureOptions) {
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [modeUsed, setModeUsed] = useState<"text" | "voice_browser_stt" | "voice_whisper_transient">(
    "text",
  );
  const startedAtRef = useRef<number | null>(null);
  const lastChunkAtRef = useRef<number | null>(null);
  const pauseCountRef = useRef<number>(0);
  const longestPauseRef = useRef<number>(0);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const browserSttSupported = getSpeechRecognitionCtor() !== null;
  const canRecordWhisper =
    whisperAvailable && typeof window !== "undefined" && typeof MediaRecorder !== "undefined";

  const resetMetrics = useCallback(() => {
    startedAtRef.current = null;
    lastChunkAtRef.current = null;
    pauseCountRef.current = 0;
    longestPauseRef.current = 0;
    setModeUsed("text");
  }, []);

  const getMetrics = useCallback((): VoiceMetricsInput | undefined => {
    if (modeUsed === "text" || startedAtRef.current === null) return undefined;
    const durationSec = Math.max(0, (Date.now() - startedAtRef.current) / 1000);
    return {
      input_mode: modeUsed,
      duration_seconds: Number(durationSec.toFixed(1)),
      pause_count: pauseCountRef.current,
      longest_pause_seconds: Number(longestPauseRef.current.toFixed(1)),
    };
  }, [modeUsed]);

  const recordTimingTick = () => {
    const now = Date.now();
    if (lastChunkAtRef.current !== null) {
      const gapSec = (now - lastChunkAtRef.current) / 1000;
      if (gapSec >= 2.0) {
        pauseCountRef.current += 1;
        if (gapSec > longestPauseRef.current) longestPauseRef.current = gapSec;
      }
    }
    lastChunkAtRef.current = now;
  };

  const stopCapture = useCallback(() => {
    recognitionRef.current?.stop();
    recognitionRef.current = null;
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
    setRecording(false);
  }, []);

  const startCapture = useCallback(async () => {
    startedAtRef.current = Date.now();
    lastChunkAtRef.current = Date.now();
    pauseCountRef.current = 0;
    longestPauseRef.current = 0;

    if (canRecordWhisper) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        chunksRef.current = [];
        const recorder = new MediaRecorder(stream);
        recorderRef.current = recorder;
        setModeUsed("voice_whisper_transient");

        recorder.ondataavailable = (ev) => {
          if (ev.data.size > 0) chunksRef.current.push(ev.data);
        };
        recorder.onstop = async () => {
          stream.getTracks().forEach((t) => t.stop());
          const blob = new Blob(chunksRef.current, { type: "audio/webm" });
          chunksRef.current = [];
          if (blob.size === 0) return;
          setTranscribing(true);
          try {
            const res = await api.transcribeAudio(token, blob);
            if (res.transcript) onTranscriptAppend(res.transcript);
          } catch (err) {
            onError(err instanceof Error ? err.message : "Transient transcription failed.");
          } finally {
            setTranscribing(false);
          }
        };
        recorder.start();
        setRecording(true);
        return;
      } catch {
        onError("Microphone permission denied — continuing in text mode.");
        resetMetrics();
        return;
      }
    }

    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      onError("Voice dictation is not supported in this browser; please type your answer.");
      resetMetrics();
      return;
    }

    const rec = new Ctor();
    rec.continuous = true;
    rec.interimResults = false;
    rec.lang = "en-US";
    setModeUsed("voice_browser_stt");

    rec.onresult = (ev) => {
      recordTimingTick();
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        if (ev.results[i].isFinal) {
          const text = ev.results[i][0].transcript.trim();
          if (text) onTranscriptAppend(text);
        }
      }
    };
    rec.onerror = () => {
      setRecording(false);
      onError("Voice recognition paused — check mic permission or type your answer.");
    };
    rec.onend = () => setRecording(false);

    recognitionRef.current = rec;
    rec.start();
    setRecording(true);
  }, [canRecordWhisper, onError, onTranscriptAppend, resetMetrics, token]);

  useEffect(() => stopCapture, [stopCapture]);

  return {
    recording,
    transcribing,
    modeUsed,
    supported: canRecordWhisper || browserSttSupported,
    usesBrowserVendorStt: !canRecordWhisper && browserSttSupported,
    startCapture,
    stopCapture,
    getMetrics,
    resetMetrics,
  };
}
