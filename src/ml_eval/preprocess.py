"""Dual-track NLP preprocessing for PrepMate's ML Evaluation Engine.

Why two separate tracks?
1. Lexical track (`lexical_text`, `lexical_tokens`): built for TF-IDF and keyword
   baselines. Normalizes/lemmatizes text, protects key technical tokens (`c++`,
   `o(n log n)`, `p-value`, `roc-auc`), removes low-signal stopwords, and
   *explicitly preserves negation words* (`not`, `no`, `never`, `cannot`, `n't`).
2. Transformer track (`transformer_text`, `sentences`): built for pretrained
   embedding and NLI models (`all-MiniLM-L6-v2`, cross-encoders). Preserves
   punctuation, stopwords, and sentence structure, applying only conservative,
   context-safe speech-to-text (STT) acronym/homophone cleanup.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

# Negation tokens MUST survive lexical stopword removal so inverted answers
# like "cannot be modified" vs "can be modified" do not collapse to identical tokens.
NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "nothing",
        "neither",
        "nor",
        "without",
        "cannot",
        "cant",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "wont",
        "wouldnt",
        "shouldnt",
        "couldnt",
        "hardly",
        "barely",
        "fail",
        "fails",
        "unable",
    }
)

# Domain-important short tokens that naive length filters or stopword lists can break.
PROTECTED_SHORT_TOKENS: frozenset[str] = frozenset(
    {
        "c",
        "r",
        "l1",
        "l2",
        "r2",
        "f1",
        "tp",
        "fp",
        "tn",
        "fn",
        "cv",
        "ml",
        "ai",
        "sql",
        "eda",
        "iqr",
        "vif",
        "pca",
        "svd",
        "sgd",
        "knn",
        "svm",
        "mae",
        "mse",
        "clt",
        "lln",
        "mar",
        "oof",
        "k",
        "n",
        "id",
    }
)

# Conservative STT normalizations (context-safe patterns only — never blind global rewrites).
STT_SAFE_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bin sequel\b", re.IGNORECASE), "in SQL"),
    (
        re.compile(
            r"\bsequel (query|queries|join|joins|table|clause|database)\b",
            re.IGNORECASE,
        ),
        r"SQL \1",
    ),
    # Plural "to pulls" matches STT confusion for "tuples" without corrupting "to pull rows".
    (re.compile(r"\bto pulls\b", re.IGNORECASE), "tuples"),
    (re.compile(r"\bpee[- ]value\b", re.IGNORECASE), "p-value"),
    (re.compile(r"\beye q r\b", re.IGNORECASE), "IQR"),
    (re.compile(r"\brock a u c\b", re.IGNORECASE), "ROC-AUC"),
    (re.compile(r"\bp r a u c\b", re.IGNORECASE), "PR-AUC"),
    (re.compile(r"\bm a e\b", re.IGNORECASE), "MAE"),
    (re.compile(r"\br m s e\b", re.IGNORECASE), "RMSE"),
    (re.compile(r"\bk n n\b", re.IGNORECASE), "k-NN"),
    (re.compile(r"\bs v m\b", re.IGNORECASE), "SVM"),
    (re.compile(r"\bx g boost\b", re.IGNORECASE), "XGBoost"),
    (re.compile(r"\bf p r\b", re.IGNORECASE), "FPR"),
    (re.compile(r"\bt p\b", re.IGNORECASE), "TP"),
    (re.compile(r"\bf p\b", re.IGNORECASE), "FP"),
    (re.compile(r"\bf n\b", re.IGNORECASE), "FN"),
    (re.compile(r"\bt n\b", re.IGNORECASE), "TN"),
    (re.compile(r"\bc v\b", re.IGNORECASE), "CV"),
    (re.compile(r"\bv i f\b", re.IGNORECASE), "VIF"),
    (re.compile(r"\bl l n\b", re.IGNORECASE), "LLN"),
    (re.compile(r"\bc l t\b", re.IGNORECASE), "CLT"),
    (re.compile(r"\bm car\b", re.IGNORECASE), "MCAR"),
    (re.compile(r"\bm nar\b", re.IGNORECASE), "MNAR"),
    (re.compile(r"\bd types\b", re.IGNORECASE), "dtypes"),
    (re.compile(r"\blog one p\b", re.IGNORECASE), "log1p"),
    (re.compile(r"\bone hot\b", re.IGNORECASE), "one-hot"),
    (re.compile(r"\br squared\b", re.IGNORECASE), "R-squared"),
    (re.compile(r"\bt c p\b", re.IGNORECASE), "TCP"),
    (re.compile(r"\bu d p\b", re.IGNORECASE), "UDP"),
    (re.compile(r"\bb f s\b", re.IGNORECASE), "BFS"),
    (re.compile(r"\bd f s\b", re.IGNORECASE), "DFS"),
    (re.compile(r"\bl l m\b", re.IGNORECASE), "LLM"),
    (re.compile(r"\br a g\b", re.IGNORECASE), "RAG"),
    (re.compile(r"\bo o p\b", re.IGNORECASE), "OOP"),
    (re.compile(r"\bd b m s\b", re.IGNORECASE), "DBMS"),
    (re.compile(r"\bc i c d\b", re.IGNORECASE), "CI/CD"),
)

# Multi-word & unambiguous spoken filler cues (bare "like" is intentionally omitted
# because phrases such as "like Random Forest" are valid comparisons, not fillers).
FILLER_PATTERN = re.compile(
    r"\b(um+|uh+|er+|ah+|hmm+|you know|kind of|sort of|basically|literally)\b",
    re.IGNORECASE,
)

SELF_CORRECTION_PATTERN = re.compile(
    r"\b(wait no|no wait|i mean|sorry i meant|actually no|let me rephrase)\b",
    re.IGNORECASE,
)

IDK_PATTERN = re.compile(
    r"\b("
    r"don'?t know|dont know|no idea|no clue|skip|pass|"
    r"forgot|forget|can'?t recall|cant recall|can'?t think|"
    r"not sure|blanking|haven'?t used|never heard|next question"
    r")\b",
    re.IGNORECASE,
)

TECH_SYMBOL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bo\(\s*n\s*log\s*n\s*\)", re.IGNORECASE), " pmtokbigonlogn "),
    (re.compile(r"\bo\(\s*n\^?2\s*\)", re.IGNORECASE), " pmtokbigon2 "),
    (re.compile(r"\bo\(\s*log\s*n\s*\)", re.IGNORECASE), " pmtokbigologn "),
    (re.compile(r"\bo\(\s*n\s*\)", re.IGNORECASE), " pmtokbigon "),
    (re.compile(r"\bo\(\s*1\s*\)", re.IGNORECASE), " pmtokbigo1 "),
    (re.compile(r"\bc\+\+", re.IGNORECASE), " pmtokcpp "),
    (re.compile(r"\bc#", re.IGNORECASE), " pmtokcsharp "),
    (re.compile(r"\bi\s*/\s*o\b", re.IGNORECASE), " pmtokio "),
    (re.compile(r"\bci\s*/\s*cd\b", re.IGNORECASE), " pmtokcicd "),
    (re.compile(r"\bb[-+]trees?\b", re.IGNORECASE), " pmtokbtree "),
    (re.compile(r"\br-squared\b|\br\^2\b", re.IGNORECASE), " pmtokr2 "),
    (re.compile(r"\bp-value\b", re.IGNORECASE), " pmtokpvalue "),
    (re.compile(r"\broc-auc\b", re.IGNORECASE), " pmtokrocauc "),
    (re.compile(r"\bpr-auc\b", re.IGNORECASE), " pmtokprauc "),
    (re.compile(r"\bk-nn\b", re.IGNORECASE), " pmtokknn "),
    (re.compile(r"\bk-means\b", re.IGNORECASE), " pmtokkmeans "),
    (re.compile(r"\bt-test\b", re.IGNORECASE), " pmtokttest "),
    (re.compile(r"\bz-score\b", re.IGNORECASE), " pmtokzscore "),
    (re.compile(r"\bone-hot\b", re.IGNORECASE), " pmtokonehot "),
    (re.compile(r"\bnon-linear\b", re.IGNORECASE), " pmtoknonlinear "),
    (re.compile(r"\bfalse-negative\b", re.IGNORECASE), " pmtokfalsenegative "),
    (re.compile(r"\bfalse-positive\b", re.IGNORECASE), " pmtokfalsepositive "),
)

PLACEHOLDER_MAP: dict[str, str] = {
    "pmtokbigonlogn": "o_nlogn",
    "pmtokbigon2": "o_n2",
    "pmtokbigologn": "o_logn",
    "pmtokbigon": "o_n",
    "pmtokbigo1": "o_1",
    "pmtokcpp": "cpp",
    "pmtokcsharp": "csharp",
    "pmtokio": "io",
    "pmtokcicd": "cicd",
    "pmtokbtree": "btree",
    "pmtokr2": "r2",
    "pmtokpvalue": "pvalue",
    "pmtokrocauc": "roc_auc",
    "pmtokprauc": "pr_auc",
    "pmtokknn": "knn",
    "pmtokkmeans": "kmeans",
    "pmtokttest": "ttest",
    "pmtokzscore": "zscore",
    "pmtokonehot": "onehot",
    "pmtoknonlinear": "nonlinear",
    "pmtokfalsenegative": "false_negative",
    "pmtokfalsepositive": "false_positive",
}

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while",
        "of", "in", "on", "at", "by", "for", "with", "about", "into", "through", "from",
        "is", "am", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had",
        "it", "its", "this", "that", "these", "those",
        "i", "you", "we", "they", "he", "she", "me", "my", "your", "our", "their",
        "as", "so", "than", "too", "very", "just", "also", "more", "most", "can", "could",
        "will", "would", "shall", "should", "may", "might", "must",
        "what", "which", "who", "whom", "where", "why", "how",
        "there", "here", "all", "any", "each", "both", "some", "such", "own", "same",
        "um", "uh", "er", "ah", "hmm", "yeah", "okay", "ok", "cuz",
    }
)


@dataclass(frozen=True)
class PreprocessedText:
    """Output bundle from dual-track NLP preprocessing."""

    raw_text: str
    transformer_text: str
    sentences: list[str]
    lexical_tokens: list[str]
    lexical_text: str
    word_count: int
    negation_count: int
    has_negation: bool
    filler_tokens: list[str]
    filler_rate: float
    self_correction_cues: list[str]
    is_idk_response: bool
    spacy_backend: str


@lru_cache(maxsize=1)
def _load_spacy() -> tuple[Any | None, str]:
    """Lazy-load compact spaCy pipeline (RAM-safe: disables NER and parser)."""
    try:
        import spacy

        try:
            nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
            backend = "en_core_web_sm"
        except OSError:
            nlp = spacy.blank("en")
            backend = "spacy_blank_en"

        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp, backend
    except ImportError:
        return None, "regex_fallback"


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def apply_safe_stt_cleanup(text: str) -> str:
    """Fix only unambiguous, context-safe STT spellings/acronyms."""
    cleaned = text
    for pattern, replacement in STT_SAFE_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    return normalize_whitespace(cleaned)


def _split_sentences(text: str, nlp: Any | None) -> list[str]:
    if not text:
        return []
    if nlp is not None:
        doc = nlp(text)
        sents = [s.text.strip() for s in doc.sents if s.text.strip()]
        return sents if sents else [text]
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _extract_lexical_tokens(text: str, nlp: Any | None) -> list[str]:
    protected = text
    for pattern, token in TECH_SYMBOL_PATTERNS:
        protected = pattern.sub(token, protected)

    # Expand common contracted negations explicitly before tokenization
    protected = re.sub(r"\bcan't\b|\bcant\b", "cannot", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bdon't\b|\bdont\b", "do not", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bdoesn't\b|\bdoesnt\b", "does not", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bdidn't\b|\bdidnt\b", "did not", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bisn't\b|\bisnt\b", "is not", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\baren't\b|\barent\b", "are not", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bwasn't\b|\bwasnt\b", "was not", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bweren't\b|\bwerent\b", "were not", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bwon't\b|\bwont\b", "will not", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bwouldn't\b|\bwouldnt\b", "would not", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bshouldn't\b|\bshouldnt\b", "should not", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bcouldn't\b|\bcouldnt\b", "could not", protected, flags=re.IGNORECASE)

    tokens: list[str] = []
    if nlp is not None:
        doc = nlp(protected)
        raw_items = [
            (tok.text.lower(), (tok.lemma_ or tok.text).lower())
            for tok in doc
            if not tok.is_space and not tok.is_punct
        ]
    else:
        raw_items = [
            (m.group(0).lower(), m.group(0).lower())
            for m in re.finditer(r"__[a-z0-9_]+__|[a-zA-Z0-9_]+", protected)
        ]

    for lower_text, lemma in raw_items:
        if lower_text in PLACEHOLDER_MAP:
            tokens.append(PLACEHOLDER_MAP[lower_text])
            continue
        if lower_text == "n't":
            tokens.append("not")
            continue

        # Clean stray punctuation inside lemmatized tokens
        candidate = re.sub(r"[^a-z0-9_]", "", lemma if lemma != "-pron-" else lower_text)
        if not candidate:
            continue

        # Always keep negations!
        if lower_text in NEGATION_TOKENS or candidate in NEGATION_TOKENS:
            tokens.append(candidate)
            continue

        if candidate in DEFAULT_STOPWORDS:
            continue

        if len(candidate) == 1 and candidate not in PROTECTED_SHORT_TOKENS:
            continue

        tokens.append(candidate)

    return tokens


def preprocess_text(raw_text: str) -> PreprocessedText:
    """Run dual-track preprocessing on a question, reference answer, or candidate answer."""
    nlp, backend = _load_spacy()
    raw = raw_text or ""
    normalized_raw = normalize_whitespace(raw)

    # Track 2: transformer-friendly text (keeps stopwords & punctuation, safe STT cleanup)
    transformer_text = apply_safe_stt_cleanup(normalized_raw)
    sentences = _split_sentences(transformer_text, nlp)

    # Track 1: lexical tokens (lemmatized, tech-safe, negation-preserving)
    lexical_tokens = _extract_lexical_tokens(transformer_text, nlp)
    lexical_text = " ".join(lexical_tokens)

    # Objective text-delivery indicators (filler_rate never penalizes technical score)
    word_count = len(re.findall(r"[A-Za-z0-9_]+", normalized_raw))
    filler_tokens = [m.group(0).lower() for m in FILLER_PATTERN.finditer(normalized_raw)]
    filler_word_units = sum(len(f.split()) for f in filler_tokens)
    filler_rate = round(min(1.0, filler_word_units / max(word_count, 1)), 4)

    self_correction_cues = [
        m.group(0).lower() for m in SELF_CORRECTION_PATTERN.finditer(normalized_raw)
    ]

    negation_count = sum(1 for tok in lexical_tokens if tok in NEGATION_TOKENS)
    is_idk_response = bool(word_count <= 14 and IDK_PATTERN.search(normalized_raw))

    return PreprocessedText(
        raw_text=raw,
        transformer_text=transformer_text,
        sentences=sentences,
        lexical_tokens=lexical_tokens,
        lexical_text=lexical_text,
        word_count=word_count,
        negation_count=negation_count,
        has_negation=negation_count > 0,
        filler_tokens=filler_tokens,
        filler_rate=filler_rate,
        self_correction_cues=self_correction_cues,
        is_idk_response=is_idk_response,
        spacy_backend=backend,
    )
