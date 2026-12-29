"""Decoupled conversational AI Interview Engine (Phase 2.1).

Strict architectural boundary:
- Consumes READ-ONLY `EvaluationSignal` outputs from `ml_eval`.
- NEVER computes scores or overrides ML grades.
- Hard-caps follow-ups at `max_follow_ups` (default 2) per parent question.
- In `live_mock` mode, blocks revealing reference answers, expected concepts verbatim,
  or numeric scores during the interview.
- Falls back cleanly to deterministic interviewer prompts whenever no LLM API key is
  configured, the LLM times out, returns malformed JSON, or trips a guardrail check.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

import httpx

from ml_eval.schemas import EvaluationSignal, Question

InterviewMode = Literal["live_mock", "practice"]
TurnIntent = Literal[
    "greeting",
    "ask_main",
    "follow_up_clarify",
    "follow_up_deepen",
    "follow_up_scaffold",
    "wrap_up",
]

SCORE_LEAK_PATTERN = re.compile(r"\b(\d{1,3}\s*/\s*100|\d{1,3}\s+out\s+of\s+100)\b", re.IGNORECASE)
ROLE_DISPLAY_NAMES: dict[str, str] = {
    "data_scientist": "Data Scientist",
    "sde": "Software Development Engineer (SDE)",
    "ai_engineer": "AI Engineer",
    "ml_engineer": "Machine Learning Engineer",
}


@dataclass
class InterviewState:
    role: str
    difficulty: str
    mode: InterviewMode = "live_mock"
    interviewer_name: str = "Maya"
    max_follow_ups: int = 2
    follow_ups_asked: int = 0
    main_questions_asked: int = 0
    turn_history: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class InterviewTurn:
    utterance: str
    intent: TurnIntent
    target_question_id: str | None
    references_concept_id: str | None
    used_fallback: bool


class LLMProvider(Protocol):
    """Minimal pluggable interface so any LLM vendor can be swapped cleanly."""

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]: ...


class OpenAICompatibleLLMProvider:
    """Calls any OpenAI-compatible `/chat/completions` API with strict timeout."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_sec: float = 12.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "temperature": 0.4,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = httpx.post(url, headers=headers, json=body, timeout=self.timeout_sec)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        if not isinstance(parsed, dict) or not parsed.get("utterance"):
            raise ValueError("LLM did not return a JSON object with non-empty 'utterance'.")
        return {"utterance": str(parsed["utterance"]).strip()}


def _violates_live_mock_guardrails(utterance: str, question: Question) -> bool:
    """Catch accidental score leakage or verbatim reference-answer spoilers."""
    lowered = utterance.lower()
    if SCORE_LEAK_PATTERN.search(lowered):
        return True
    if any(p in lowered for p in ("the correct answer is", "you are wrong", "wrong answer")):
        return True
    # Block long verbatim chunks copied straight from the reference answer
    ref_words = question.reference_answer.lower().split()
    if len(ref_words) >= 8:
        for i in range(len(ref_words) - 7):
            chunk = " ".join(ref_words[i : i + 8])
            if chunk in lowered:
                return True
    return False


class AIInterviewEngine:
    """Stateful conversational orchestrator driven by read-only EvaluationSignals."""

    def __init__(self, llm_provider: LLMProvider | None = None) -> None:
        self.llm = llm_provider

    def build_greeting(self, state: InterviewState) -> InterviewTurn:
        role_label = ROLE_DISPLAY_NAMES.get(state.role, state.role.replace("_", " ").title())
        article = "an" if state.difficulty[:1].lower() in "aeiou" else "a"
        text = (
            f"Hello, I'm {state.interviewer_name}, and I'll be conducting your "
            f"{role_label} mock interview today. We'll go one question at a time at "
            f"{article} {state.difficulty} level. Let's start with a brief introduction—"
            "could you tell me about yourself and your technical background?"
        )
        state.turn_history.append({"speaker": "interviewer", "text": text})
        return InterviewTurn(
            utterance=text,
            intent="greeting",
            target_question_id=None,
            references_concept_id=None,
            used_fallback=False,
        )

    def build_opening_question(self, state: InterviewState, question: Question) -> InterviewTurn:
        text = (
            f"Thank you. Let's move to {question.topic.replace('_', ' ')}. {question.question_text}"
        )
        state.main_questions_asked += 1
        state.follow_ups_asked = 0
        state.turn_history.append({"speaker": "interviewer", "text": text})
        return InterviewTurn(
            utterance=text,
            intent="ask_main",
            target_question_id=question.question_id,
            references_concept_id=None,
            used_fallback=False,
        )

    def _deterministic_utterance(
        self,
        intent: TurnIntent,
        state: InterviewState,
        current_question: Question,
        next_question: Question | None,
        target_concept_id: str | None,
    ) -> str:
        topic_label = current_question.topic.replace("_", " ")
        if intent == "follow_up_scaffold":
            return (
                f"Let's step back to the core {topic_label} question: "
                f"{current_question.question_text} Take your time and share your intuition."
            )
        if intent == "follow_up_clarify":
            if state.mode == "practice" and target_concept_id:
                hint_c = next(
                    (
                        c.text
                        for c in current_question.expected_concepts
                        if c.id == target_concept_id
                    ),
                    None,
                )
                if hint_c:
                    return (
                        f"Good start. For practice, consider touching on this angle: "
                        f"how does '{hint_c}' connect to your answer?"
                    )
            return (
                "Understood—could you clarify how your reasoning handles edge cases or "
                f"walk me through the main mechanism behind {topic_label} here?"
            )
        if intent == "follow_up_deepen":
            context_phrase = (
                "in a real-world production system?"
                if state.role == "sde"
                else "in a real-world system or dataset?"
            )
            return (
                f"Thanks, that's clear. Going a step deeper on {topic_label}: "
                f"what trade-offs or failure modes would you watch for {context_phrase}"
            )
        if next_question is not None:
            next_topic = next_question.topic.replace("_", " ")
            return f"Thank you. Let's move on to {next_topic}. {next_question.question_text}"
        return self.build_wrap_up(state).utterance

    def _build_prompts(
        self,
        intent: TurnIntent,
        state: InterviewState,
        current_question: Question,
        candidate_answer: str,
        next_question: Question | None,
        target_concept_id: str | None,
    ) -> tuple[str, str]:
        mode_rule = (
            "LIVE MOCK MODE: Do NOT reveal the correct answer, do NOT quote numeric scores, "
            "and do NOT tell the candidate they are right or wrong."
            if state.mode == "live_mock"
            else "PRACTICE MODE: Keep tone supportive; you may offer one subtle conceptual nudge "
            "without giving away the full answer."
        )
        role_label = ROLE_DISPLAY_NAMES.get(state.role, state.role.replace("_", " "))
        system_prompt = (
            f"You are {state.interviewer_name}, a professional technical interviewer conducting a "
            f"{role_label} interview ({state.difficulty} level). "
            f"Ask ONE concise question at a time (max 2-3 sentences). {mode_rule} "
            'Respond strictly as JSON: {"utterance": "..."}.'
        )
        target_note = (
            f"Focus probe gently around concept id {target_concept_id}."
            if target_concept_id
            else ""
        )
        if intent == "ask_main" and next_question is not None:
            goal = f"Transition smoothly and ask this next question: {next_question.question_text}"
        elif intent == "wrap_up":
            goal = "Thank the candidate professionally and conclude the interview."
        else:
            goal = (
                f"Intent: {intent}. Current question: {current_question.question_text} "
                f"{target_note}"
            )

        user_prompt = f"Candidate's latest response (anonymized): {candidate_answer}\nTask: {goal}"
        return system_prompt, user_prompt

    def decide_next_turn(
        self,
        state: InterviewState,
        current_question: Question,
        candidate_answer: str,
        signal: EvaluationSignal,
        next_question: Question | None,
    ) -> InterviewTurn:
        """Select the next interviewer turn from a read-only ML EvaluationSignal."""
        state.turn_history.append({"speaker": "candidate", "text": "[response_received]"})

        hint = signal.next_move_hint
        can_follow_up = state.follow_ups_asked < state.max_follow_ups

        if can_follow_up and hint.action == "scaffold":
            intent: TurnIntent = "follow_up_scaffold"
            target_qid: str | None = current_question.question_id
            state.follow_ups_asked += 1
        elif can_follow_up and hint.action == "clarify":
            intent = "follow_up_clarify"
            target_qid = current_question.question_id
            state.follow_ups_asked += 1
        elif can_follow_up and hint.action == "deepen":
            intent = "follow_up_deepen"
            target_qid = current_question.question_id
            state.follow_ups_asked += 1
        elif next_question is not None:
            intent = "ask_main"
            target_qid = next_question.question_id
            state.main_questions_asked += 1
            state.follow_ups_asked = 0
        else:
            return self.build_wrap_up(state)

        used_fallback = True
        utterance = ""
        if self.llm is not None:
            sys_p, usr_p = self._build_prompts(
                intent=intent,
                state=state,
                current_question=current_question,
                candidate_answer=candidate_answer,
                next_question=next_question,
                target_concept_id=hint.target_concept_id,
            )
            try:
                raw = self.llm.generate_json(sys_p, usr_p)
                candidate_text = raw["utterance"].strip()
                if state.mode == "live_mock" and _violates_live_mock_guardrails(
                    candidate_text, current_question
                ):
                    utterance = ""
                else:
                    utterance = candidate_text
                    used_fallback = False
            except Exception:
                utterance = ""

        if not utterance:
            utterance = self._deterministic_utterance(
                intent=intent,
                state=state,
                current_question=current_question,
                next_question=next_question,
                target_concept_id=hint.target_concept_id,
            )

        state.turn_history.append({"speaker": "interviewer", "text": utterance})
        return InterviewTurn(
            utterance=utterance,
            intent=intent,
            target_question_id=target_qid,
            references_concept_id=hint.target_concept_id,
            used_fallback=used_fallback,
        )

    def build_wrap_up(self, state: InterviewState) -> InterviewTurn:
        text = (
            "That wraps up all of our technical questions for today. "
            "Thank you for taking the time to walk through your reasoning—"
            "your personalised evaluation report will be ready shortly."
        )
        state.turn_history.append({"speaker": "interviewer", "text": text})
        return InterviewTurn(
            utterance=text,
            intent="wrap_up",
            target_question_id=None,
            references_concept_id=None,
            used_fallback=False,
        )
