"""Verified knowledge base loading, indexing, and retrieval ranking."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

KNOWLEDGE_PATH = Path("src/knowledge/knowledge_base.json")

MIN_KNOWLEDGE_SIMILARITY = 0.10
MIN_KEYWORD_MATCH = 0.60
TOP_K_KNOWLEDGE = 3

WORD_PATTERN = re.compile(r"\b[a-z0-9]+\b", re.IGNORECASE)
GENERIC_KEYWORD_TOKENS = {
    "iphone",
    "ipad",
    "ipod",
    "mac",
    "macbook",
    "apple",
    "device",
    "phone",
    "battery",
    "batteries",
    "app",
    "apps",
}

LIGHT_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "my",
    "i",
    "me",
    "to",
    "in",
    "on",
    "at",
    "for",
    "of",
    "and",
    "or",
    "with",
    "it",
    "this",
    "that",
    "from",
    "by",
    "as",
    "so",
    "if",
    "when",
    "why",
    "how",
    "what",
    "do",
    "does",
    "did",
    "can",
    "could",
    "should",
    "would",
    "have",
    "has",
    "had",
    "even",
    "though",
    "just",
    "since",
    "while",
}

CANONICAL_TOKEN_MAP = {
    "charg": "charge",
    "charge": "charge",
    "charges": "charge",
    "charged": "charge",
    "charging": "charge",
    "replac": "replace",
    "replace": "replace",
    "replaces": "replace",
    "replaced": "replace",
    "replacing": "replace",
    "replacement": "replace",
    "recalibrat": "recalibrate",
    "recalibrate": "recalibrate",
    "recalibration": "recalibrate",
    "calibrate": "recalibrate",
    "calibration": "recalibrate",
    "calibrating": "recalibrate",
    "dies": "die",
    "died": "die",
    "dying": "die",
    "shuts": "shut",
    "shutting": "shut",
    "reboots": "restart",
    "rebooted": "restart",
    "rebooting": "restart",
    "reboot": "restart",
    "powered": "powered",
    "overheats": "overheat",
    "overheated": "overheat",
    "overheating": "overheat",
    "overheat": "overheat",
    "swollen": "swell",
    "swelling": "swell",
    "swells": "swell",
    "swell": "swell",
    "bulges": "bulge",
    "bulged": "bulge",
    "bulging": "bulge",
    "bulge": "bulge",
    "pauses": "pause",
    "paused": "pause",
    "pausing": "pause",
    "pause": "pause",
    "hotter": "hot",
    "warmer": "warm",
    "moisture": "liquid",
    "wet": "liquid",
    "water": "liquid",
    "smells": "smell",
    "burning": "burn",
    "burnt": "burn",
    "sparks": "spark",
    "sparking": "spark",
    "leaking": "leak",
    "leaks": "leak",
    "leaked": "leak",
}


def _preprocess_contractions_and_symbols(text: str) -> str:
    """Normalize percent symbols and common negative contractions before tokenization."""
    cleaned = text.lower().replace("%", " percent ")
    cleaned = re.sub(r"\bwon['’]t\b", "not", cleaned)
    cleaned = re.sub(r"\bcan['’]t\b|\bcannot\b", "not", cleaned)
    cleaned = re.sub(r"\b(?:doesn['’]t|didn['’]t|don['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t)\b", "not", cleaned)
    return cleaned


def normalize_word(word: str) -> str:
    """Light inflectional and synonym normalization without discarding domain negations."""
    word = word.lower()
    if word in CANONICAL_TOKEN_MAP:
        return CANONICAL_TOKEN_MAP[word]

    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
        if len(word) > 2 and word[-1] == word[-2]:
            word = word[:-1]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
        if len(word) > 2 and word[-1] == word[-2]:
            word = word[:-1]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]

    return CANONICAL_TOKEN_MAP.get(word, word)


def tokenize_sequence(text: str) -> list[str]:
    """Return ordered list of normalized domain tokens preserving order for n-grams."""
    if not isinstance(text, str) or not text:
        return []
    prepared = _preprocess_contractions_and_symbols(text)
    words = WORD_PATTERN.findall(prepared)
    tokens = []
    for raw in words:
        norm = normalize_word(raw)
        if norm and norm not in LIGHT_STOPWORDS:
            tokens.append(norm)
    return tokens


def tokenize(text: str) -> set[str]:
    """Return normalized token set for keyword/symptom overlap checks."""
    return set(tokenize_sequence(text))


def _document_text_from_normalized(text: str) -> str:
    return " ".join(tokenize_sequence(text))


def calculate_keyword_match(query: str, keywords: list[str]) -> float:
    """
    Measures overlap using meaningful normalized keyword tokens.
    Generic product words cannot establish topic relevance.
    """
    query_tokens = tokenize(query)
    if not query_tokens:
        return 0.0

    best_score = 0.0
    for keyword in keywords:
        if not isinstance(keyword, str):
            continue
        keyword_tokens = tokenize(keyword)
        meaningful_tokens = keyword_tokens - GENERIC_KEYWORD_TOKENS
        if not meaningful_tokens:
            continue

        matched_tokens = query_tokens.intersection(meaningful_tokens)
        score = len(matched_tokens) / len(meaningful_tokens)
        best_score = max(best_score, score)

    return best_score


def _is_valid_verified_entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    if entry.get("verification_status") != "verified":
        return False
    for key in ("id", "product", "intent", "topic", "source"):
        val = entry.get(key)
        if not isinstance(val, str) or not val.strip():
            return False
    guidance = entry.get("guidance")
    if not isinstance(guidance, list) or not any(isinstance(g, str) and g.strip() for g in guidance):
        return False
    return True


def load_knowledge():
    if not KNOWLEDGE_PATH.exists():
        raise FileNotFoundError(f"Knowledge base not found: {KNOWLEDGE_PATH}")

    with open(KNOWLEDGE_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Knowledge base root must be a JSON object.")

    entries = data.get("entries", [])
    if not isinstance(entries, list):
        raise ValueError("Knowledge entries must be a list.")

    verified_entries = []
    for entry in entries:
        if isinstance(entry, dict) and entry.get("verification_status") == "verified":
            if _is_valid_verified_entry(entry):
                verified_entries.append(entry)
            else:
                logger.warning("Skipping malformed verified KB entry during load.")

    if not verified_entries:
        return {
            "entries": [],
            "vectorizer": None,
            "matrix": None,
        }

    # Only index topic/product/device/keywords/symptoms metadata.
    # Do not use troubleshooting guidance to establish relevance.
    documents = []
    for entry in verified_entries:
        keywords = entry.get("keywords", [])
        if not isinstance(keywords, list):
            keywords = []
        symptoms = entry.get("supported_symptoms", [])
        if not isinstance(symptoms, list):
            symptoms = []
        devices = entry.get("device_applicability", [])
        if not isinstance(devices, list):
            devices = []

        raw_parts = [
            str(entry.get("product", "")),
            str(entry.get("topic", "")),
            str(entry.get("title", "")),
            " ".join(str(d) for d in devices if isinstance(d, str)),
            " ".join(k for k in keywords if isinstance(k, str)),
            " ".join(s for s in symptoms if isinstance(s, str)),
        ]
        documents.append(_document_text_from_normalized(" ".join(raw_parts)))

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-z0-9]+\b",
    )
    matrix = vectorizer.fit_transform(documents)

    return {
        "entries": verified_entries,
        "vectorizer": vectorizer,
        "matrix": matrix,
    }


def search_knowledge(query: str, knowledge: dict):
    if not isinstance(query, str) or not query.strip():
        return []

    if not isinstance(knowledge, dict):
        return []

    entries = knowledge.get("entries")
    vectorizer = knowledge.get("vectorizer")
    matrix = knowledge.get("matrix")
    if not isinstance(entries, list) or not entries or vectorizer is None or matrix is None:
        return []

    normalized_query = _document_text_from_normalized(query)
    if not normalized_query:
        return []

    try:
        query_vector = vectorizer.transform([normalized_query])
        similarities = cosine_similarity(query_vector, matrix)[0]
    except Exception as exc:
        logger.warning("KB search failed safely | error_type=%s", type(exc).__name__)
        return []

    candidates = []
    for index, entry in enumerate(entries):
        if not _is_valid_verified_entry(entry):
            continue
        if index >= len(similarities):
            break
        similarity = float(similarities[index])
        if similarity < MIN_KNOWLEDGE_SIMILARITY:
            continue

        keywords = entry.get("keywords", [])
        symptoms = entry.get("supported_symptoms", [])
        match_phrases = []
        if isinstance(keywords, list):
            match_phrases.extend(k for k in keywords if isinstance(k, str))
        if isinstance(symptoms, list):
            match_phrases.extend(s for s in symptoms if isinstance(s, str))

        keyword_match = calculate_keyword_match(query, match_phrases)

        # A generic similarity score is not enough.
        # Require a meaningful match with an approved keyword or symptom descriptor.
        if keyword_match < MIN_KEYWORD_MATCH:
            continue

        combined_score = 0.60 * similarity + 0.40 * keyword_match
        item = {
            "id": entry["id"],
            "product": entry["product"],
            "intent": entry["intent"],
            "topic": entry["topic"],
            "keywords": keywords if isinstance(keywords, list) else [],
            "guidance": entry["guidance"],
            "source": entry["source"],
            "verification_status": entry["verification_status"],
            "similarity": similarity,
            "keyword_match": keyword_match,
            "_rank_score": combined_score,
        }
        for optional_key in (
            "sub_intent",
            "title",
            "device_applicability",
            "supported_symptoms",
            "approved_actions",
            "safety_warnings",
            "escalation_conditions",
            "source_title",
            "source_references",
            "auto_handle_eligible",
        ):
            if optional_key in entry:
                item[optional_key] = entry[optional_key]
        candidates.append(item)

    candidates.sort(
        key=lambda item: (item["_rank_score"], item["similarity"]),
        reverse=True,
    )
    results = []
    for item in candidates[:TOP_K_KNOWLEDGE]:
        item.pop("_rank_score", None)
        results.append(item)
    return results
