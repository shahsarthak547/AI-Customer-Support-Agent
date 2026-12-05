"""Structured grounding and safety validation for generated customer responses."""

from __future__ import annotations

import re
from typing import Any

from src.agent.response_validator import (
    PRICE_PATTERN,
    URL_PATTERN,
    USERNAME_PATTERN,
    VERSION_PATTERN,
    WARRANTY_CLAIM_PATTERN,
)
from src.knowledge.approved_actions import (
    detect_customer_device_families,
    extract_approved_actions,
    filter_kb_by_device_applicability,
)

WORD_PATTERN = re.compile(r"\b[a-z0-9]+\b", re.IGNORECASE)
SENTENCE_PATTERN = re.compile(r"(?<=[.!?:])\s+")
NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")
NEGATIVE_DIRECTIVE_PATTERN = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|stop)\s+([^.;]+)",
    re.IGNORECASE,
)
NEGATION_PREFIX_PATTERN = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|stop|not|cannot|can't|won't|without)\b",
    re.IGNORECASE,
)

# Sentences containing these terms are treated as potentially
# technical and therefore require grounding.
TECHNICAL_TERMS = {
    "settings",
    "battery",
    "iphone",
    "ipad",
    "mac",
    "macbook",
    "ios",
    "ipados",
    "macos",
    "app",
    "apps",
    "background",
    "activity",
    "capacity",
    "maximum",
    "charging",
    "charge",
    "charger",
    "cable",
    "adapter",
    "port",
    "power",
    "mode",
    "cellular",
    "signal",
    "notifications",
    "service",
    "recommendation",
    "refresh",
    "toggle",
    "disable",
    "enable",
    "turn",
    "tap",
    "open",
    "select",
    "review",
    "check",
    "reduce",
    "consumption",
    "usage",
    "restart",
    "update",
    "unplug",
    "disconnect",
    "plug",
    "clean",
    "remove",
    "put",
    "rice",
    "hairdryer",
    "heat",
    "dry",
    "overheating",
    "temperature",
    "shutdown",
    "recalibration",
    "replace",
    "replacement",
    "warranty",
    "reset",
    "clear",
    "cache",
    "storage",
}

# Short acknowledgements and conversational phrases do not
# need to match technical knowledge.
NON_TECHNICAL_STARTS = (
    "i understand",
    "i'm sorry",
    "sorry to hear",
    "thanks for",
    "thank you",
    "i can help",
)

STOPWORDS = {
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
    "your",
    "our",
    "you",
    "i",
    "me",
    "we",
    "they",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "to",
    "in",
    "on",
    "at",
    "for",
    "of",
    "with",
    "from",
    "by",
    "as",
    "or",
    "and",
    "but",
    "if",
    "when",
    "while",
    "then",
    "so",
    "here",
    "steps",
    "step",
    "follow",
    "below",
    "can",
    "could",
    "may",
    "might",
    "should",
    "would",
    "will",
    "please",
    "any",
    "some",
    "more",
    "other",
    "whether",
    "also",
    "just",
    "very",
    "really",
    "about",
    "into",
    "around",
    "showing",
    "based",
    "sure",
    "make",
    "need",
    "try",
    "ensure",
    "see",
    "look",
    "take",
    "keep",
    "cause",
    "causing",
    "issue",
    "issues",
    "problem",
    "problems",
    "concern",
    "hello",
    "hi",
    "thanks",
    "thank",
    "reaching",
    "understand",
    "benefit",
    "further",
    "assistance",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "sounds",
    "sound",
    "like",
    "provided",
    "experiencing",
    "say",
    "says",
    "said",
    "trying",
    "help",
    "troubleshoot",
    "troubleshooting",
    "still",
    "helpful",
    "question",
    "questions",
    "additional",
    "continue",
    "continues",
    "continuing",
    "following",
    "remember",
    "information",
    "provided",
    "seem",
    "seems",
    "youve",
    "ve",
    "re",
    "ll",
    "especially",
    "particularly",
}

GREETING_PREFIX_PATTERN = re.compile(
    r"^(?:(?:hello|hi|hey|sure|certainly|of\s+course)[,!\s]+)*(?:thank\s+you\s+for\s+reaching\s+out[.,!\s]+)*(?:based\s+on\s+the\s+information(?:\s+you['’]?ve)?\s+provided(?:\s+in\s+[^,]+)?[,:\s]+)?",
    re.IGNORECASE,
)

GENERIC_CONTEXT_TOKENS = {
    "iphone",
    "ipad",
    "ipod",
    "mac",
    "macbook",
    "watch",
    "apple",
    "device",
    "phone",
    "app",
    "apps",
    "battery",
    "power",
}

IMPERATIVE_ACTION_VERBS = {
    "adjust",
    "avoid",
    "back",
    "backup",
    "bring",
    "calibrate",
    "charge",
    "check",
    "clean",
    "clear",
    "close",
    "connect",
    "contact",
    "delete",
    "disable",
    "discharge",
    "disconnect",
    "download",
    "drain",
    "dry",
    "enable",
    "erase",
    "force",
    "go",
    "heat",
    "hold",
    "inspect",
    "install",
    "leave",
    "limit",
    "monitor",
    "move",
    "open",
    "place",
    "plug",
    "press",
    "put",
    "reboot",
    "reduce",
    "remove",
    "replace",
    "reset",
    "restart",
    "review",
    "run",
    "scroll",
    "select",
    "stop",
    "store",
    "swap",
    "swipe",
    "tap",
    "toggle",
    "touch",
    "turn",
    "uncheck",
    "unplug",
    "update",
    "use",
    "verify",
    "view",
    "visit",
    "wait",
}

READONLY_INSPECT_VERBS = frozenset({"check", "review", "inspect", "monitor", "view"})

# Strictly non-mutating equivalences for safe paraphrase matching.
# Never equate read-only verbs (review/check) with mutating actions (adjust/disable/reset).
SAFE_TOKEN_EQUIVALENTS: dict[str, set[str]] = {
    "check": READONLY_INSPECT_VERBS,
    "review": READONLY_INSPECT_VERBS,
    "inspect": READONLY_INSPECT_VERBS,
    "monitor": READONLY_INSPECT_VERBS,
    "view": READONLY_INSPECT_VERBS,
    "restart": {"restart", "reboot"},
    "reboot": {"restart", "reboot"},
    "plug": {"plug", "connect"},
    "connect": {"plug", "connect"},
    "unplug": {"unplug", "disconnect"},
    "disconnect": {"unplug", "disconnect"},
    "reduce": {"reduce", "limit"},
    "limit": {"reduce", "limit"},
    "release": {"release", "version"},
    "version": {"release", "version"},
    "tap": {"tap", "select"},
    "select": {"tap", "select"},
}

SAFE_WRAPPER_VERBS = frozenset({"contact", "reach", "visit", "consider"})

MUTATING_OR_PROCEDURAL_VERBS = frozenset({
    "adjust",
    "back",
    "backup",
    "calibrate",
    "clear",
    "delete",
    "disable",
    "discharge",
    "download",
    "enable",
    "erase",
    "force",
    "install",
    "reboot",
    "reset",
    "restart",
    "scroll",
    "swipe",
    "toggle",
    "turn",
    "uncheck",
    "update",
})

IMPERATIVE_DRAIN_RE = re.compile(
    r"\b(?:drain\s+(?:the|your)\s+battery|drain\s+(?:it\s+)?(?:completely|down|to\s+\d+)|full[- ]drain|manual\s+drain)\b",
    re.IGNORECASE,
)

SAFETY_WARNING_SENTENCE_RE = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|stop\s+(?:using|charging)|damaged\s+(?:cable|adapter|charging\s+accessor)|swelling|smoke|sparks?|burning\s+smell|leakage|rice|hairdryer|compressed\s+air|cotton\s+swabs?)\b",
    re.IGNORECASE,
)

ESCALATION_SENTENCE_RE = re.compile(
    r"\b(?:apple\s+support|apple\s+authorized\s+service\s+provider|human\s+(?:support\s+)?specialist|hardware\s+evaluation)\b",
    re.IGNORECASE,
)

SETTINGS_PATH_RE = re.compile(
    r"\b(?:Settings|System\s+Settings|System\s+Preferences)\s*>\s*[^.;,\n]+",
    re.IGNORECASE,
)

LOOK_FOR_ACTION_RE = re.compile(r"\b(?:look\s+(?:for|at)|see\s+if)\b", re.IGNORECASE)

DEVICE_WORD_FAMILY_MAP: dict[str, str] = {
    "iphone": "iphone",
    "ios": "iphone",
    "ipad": "ipad",
    "ipados": "ipad",
    "mac": "mac",
    "macbook": "mac",
    "imac": "mac",
    "macos": "mac",
    "ipod": "ipod",
}

PROHIBITION_TARGET_NOUNS = {
    "rice",
    "hairdryer",
    "hairdryers",
    "airflow",
    "heat",
    "compressed",
    "air",
    "swab",
    "swabs",
    "cotton",
    "paper",
    "towel",
    "towels",
    "damaged",
    "puncture",
    "crush",
    "using",
    "charging",
    "charge",
    "repair",
    "restarting",
    "restart",
    "restarts",
    "forcing",
    "direct",
    "sunlight",
    "car",
}

LEMMA_MAP = {
    "consuming": "consume",
    "consumes": "consume",
    "consumed": "consume",
    "consumption": "consume",
    "activities": "activity",
    "charg": "charge",
    "charging": "charge",
    "charges": "charge",
    "charged": "charge",
    "draining": "drain",
    "drains": "drain",
    "drained": "drain",
    "settings": "setting",
    "apps": "app",
    "notifications": "notification",
    "recommendations": "recommendation",
    "unusually": "unusual",
    "quickly": "quick",
    "rapidly": "rapid",
    "slowly": "slow",
    "earlier": "early",
    "later": "late",
    "unplugging": "unplug",
    "plugging": "plug",
    "plugged": "plug",
    "disconnecting": "disconnect",
    "restarting": "restart",
    "restarted": "restart",
    "restarts": "restart",
    "checking": "check",
    "checks": "check",
    "reviewing": "review",
    "reviews": "review",
    "identifying": "identify",
    "identifies": "identify",
    "using": "use",
    "used": "use",
    "uses": "use",
    "tapping": "tap",
    "opening": "open",
    "selecting": "select",
    "updating": "update",
    "updated": "update",
    "cleaning": "clean",
    "removing": "remove",
    "removed": "remove",
    "leaving": "leave",
    "pressing": "press",
    "holding": "hold",
    "drying": "dry",
    "heating": "heat",
    "replacing": "replace",
    "replaced": "replace",
    "replacement": "replace",
    "swollen": "swell",
    "swelling": "swell",
    "bulging": "bulge",
    "overheating": "overheat",
    "overheats": "overheat",
    "shuts": "shut",
    "shutting": "shut",
    "turns": "turn",
    "turning": "turn",
    "cooling": "cool",
    "cooled": "cool",
    "cools": "cool",
    "limited": "limit",
    "limiting": "limit",
    "limits": "limit",
    "detected": "detect",
    "detecting": "detect",
    "detects": "detect",
    "listening": "listen",
    "downloaded": "downloaded",
    "running": "running",
    "adjusting": "adjust",
    "adjusted": "adjust",
    "adjusts": "adjust",
    "avoiding": "avoid",
    "avoided": "avoid",
    "avoids": "avoid",
    "backing": "back",
    "backed": "back",
    "backs": "back",
    "bringing": "bring",
    "brings": "bring",
    "calibrating": "calibrate",
    "calibrated": "calibrate",
    "calibrates": "calibrate",
    "calibration": "recalibrate",
    "clearing": "clear",
    "cleared": "clear",
    "clears": "clear",
    "closing": "close",
    "closed": "close",
    "closes": "close",
    "connecting": "connect",
    "connected": "connect",
    "connects": "connect",
    "disabling": "disable",
    "disabled": "disable",
    "disables": "disable",
    "discharging": "discharge",
    "discharged": "discharge",
    "discharges": "discharge",
    "enabling": "enable",
    "enabled": "enable",
    "enables": "enable",
    "erasing": "erase",
    "erased": "erase",
    "erases": "erase",
    "forcing": "force",
    "forced": "force",
    "forces": "force",
    "limiting": "limit",
    "limited": "limit",
    "limits": "limit",
    "monitoring": "monitor",
    "monitored": "monitor",
    "monitors": "monitor",
    "moving": "move",
    "moved": "move",
    "moves": "move",
    "recalibrating": "recalibrate",
    "recalibrated": "recalibrate",
    "recalibrates": "recalibrate",
    "restarting": "restart",
    "restarted": "restart",
    "restarts": "restart",
    "resetting": "reset",
    "resets": "reset",
    "scrolling": "scroll",
    "scrolled": "scroll",
    "scrolls": "scroll",
    "stopping": "stop",
    "stopped": "stop",
    "stops": "stop",
    "storing": "store",
    "stored": "store",
    "stores": "store",
    "swiping": "swipe",
    "swiped": "swipe",
    "swipes": "swipe",
    "toggling": "toggle",
    "toggled": "toggle",
    "toggles": "toggle",
    "touching": "touch",
    "touched": "touch",
    "touches": "touch",
    "turning": "turn",
    "turned": "turn",
    "turns": "turn",
    "unchecking": "uncheck",
    "unchecked": "uncheck",
    "unchecks": "uncheck",
    "verifying": "verify",
    "verified": "verify",
    "verifies": "verify",
    "viewing": "view",
    "views": "view",
    "adapter": "adapter",
    "adapters": "adapter",
    "cables": "cable",
    "ports": "port",
    "cases": "case",
    "accessories": "accessory",
    "devices": "device",
    "iphones": "iphone",
    "ipads": "ipad",
}


def normalize_tokens(text: str) -> set[str]:
    return set(WORD_PATTERN.findall(text.lower()))


def _lemma(word: str) -> str:
    w = word.lower()
    if w in LEMMA_MAP:
        return LEMMA_MAP[w]
    if len(w) > 4 and w.endswith("ing"):
        stem = w[:-3]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return LEMMA_MAP.get(stem, stem)
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        stem = w[:-1]
        return LEMMA_MAP.get(stem, stem)
    return w


def _meaningful_tokens(text: str) -> set[str]:
    cleaned = text.lower().replace("%", " percent ")
    cleaned = re.sub(r"\bup\s+to\s+date\b", "update", cleaned)
    raw = WORD_PATTERN.findall(cleaned)
    return {_lemma(w) for w in raw if w not in STOPWORDS and _lemma(w) not in STOPWORDS}


def is_technical_sentence(sentence: str) -> bool:
    normalized = sentence.lower().strip()
    stripped_greeting = GREETING_PREFIX_PATTERN.sub("", normalized).strip()
    if normalized.startswith(NON_TECHNICAL_STARTS) or stripped_greeting.startswith(NON_TECHNICAL_STARTS):
        # Only treat as non-technical acknowledgement when it does not introduce troubleshooting imperatives
        sent_tokens = _meaningful_tokens(sentence)
        if not (sent_tokens & {_lemma(v) for v in IMPERATIVE_ACTION_VERBS}):
            return False
    words = normalize_tokens(normalized)
    return bool(words.intersection(TECHNICAL_TERMS))


def calculate_overlap(response_sentence: str, guidance_sentence: str) -> float:
    response_tokens = normalize_tokens(response_sentence)
    guidance_tokens = normalize_tokens(guidance_sentence)
    if not response_tokens or not guidance_tokens:
        return 0.0
    intersection = response_tokens.intersection(guidance_tokens)
    return len(intersection) / len(response_tokens)


def _extract_prohibited_phrases(kb_safety_sources: list[str]) -> list[set[str]]:
    prohibited: list[set[str]] = []
    for statement in kb_safety_sources:
        for match in NEGATIVE_DIRECTIVE_PATTERN.finditer(statement):
            clause = match.group(1)
            tokens = _meaningful_tokens(clause) & {_lemma(t) for t in PROHIBITION_TARGET_NOUNS}
            # Specifically track critical prohibited objects/actions like rice, hairdryer, heat, swab, compressed
            specific = tokens - {"use", "charge", "restart", "force", "direct"}
            if specific:
                prohibited.append(specific)
            elif {"use", "charge"} & tokens and (tokens & {"damaged", "swab", "rice", "hairdryer", "compressed"}):
                prohibited.append(tokens)
            elif "stop using" in match.group(0).lower() or "stop charging" in match.group(0).lower():
                prohibited.append({"swell", "smoke", "spark", "burn", "leak", "warm", "hot"})
    return prohibited


def _conflicts_with_kb(
    sentence: str,
    prohibited_sets: list[set[str]],
    has_hazard_warning_kb: bool,
) -> bool:
    if NEGATION_PREFIX_PATTERN.search(sentence):
        return False

    sent_tokens = _meaningful_tokens(sentence)
    for target_set in prohibited_sets:
        # Requiring positive presence of a specifically prohibited method (e.g., rice, hairdryer, cotton swab)
        if sent_tokens & target_set:
            if sent_tokens & {"rice", "hairdryer", "compressed", "swab", "towel", "puncture", "crush"}:
                return True

    if has_hazard_warning_kb and sent_tokens & {"charge", "use", "restart"}:
        # In safety-only guidance ("Stop using, charging..."), an affirmative "keep charging/using" conflicts
        if sent_tokens & {"swell", "smoke", "burn", "spark", "leak", "bulge", "lift"}:
            return True
    return False


def _expand_safe_tokens(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for tok in tokens:
        expanded.update(SAFE_TOKEN_EQUIVALENTS.get(tok, (tok,)))
    return expanded


def _sentence_conflicts_with_customer_device(
    sentence: str,
    customer_devices: set[str],
    applicable_devices: set[str],
) -> bool:
    if not customer_devices:
        return False
    sent_words = normalize_tokens(sentence)
    mentioned_devices = {
        DEVICE_WORD_FAMILY_MAP[w]
        for w in sent_words
        if w in DEVICE_WORD_FAMILY_MAP
    }
    if not mentioned_devices:
        return False
    allowed_devices = customer_devices | applicable_devices
    return bool(mentioned_devices - allowed_devices)


def _match_action_pool(
    *,
    sentence: str,
    sent_core: set[str],
    candidate_actions: list[dict[str, Any]],
    fallback_statements: list[str],
    symptom_safe_customer_lemmas: set[str],
    kb_context_lemmas: set[str],
    minimum_overlap: float,
) -> dict[str, Any]:
    """Verify a technical statement against candidate structured actions or verified KB strings."""
    pool_texts = [a["action_text"] for a in candidate_actions] if candidate_actions else list(fallback_statements)
    if not pool_texts:
        return {"matched": False, "best_overlap": 0.0, "matched_action_id": None}

    action_verb_set = {_lemma(v) for v in IMPERATIVE_ACTION_VERBS}
    sent_verbs = sent_core & action_verb_set
    # Meaningful verbs requiring explicit KB support (exclude harmless wrapper verbs)
    sent_required_verbs = sent_verbs - SAFE_WRAPPER_VERBS
    if re.search(r"\bif\s+you\s+(?:are|'re)\s+using\b", sentence, re.IGNORECASE):
        sent_required_verbs = sent_required_verbs - {"use"}
    if NEGATION_PREFIX_PATTERN.search(sentence):
        sent_required_verbs = sent_required_verbs - {"put", "place", "use"}

    pool_lemmas = _meaningful_tokens(" ".join(pool_texts))
    expanded_pool_lemmas = _expand_safe_tokens(pool_lemmas)
    pool_verbs = expanded_pool_lemmas & action_verb_set
    # Allow "enable" strictly when KB guidance itself discusses toggling Low Power Mode
    if "toggle" in pool_lemmas and "enable" in kb_context_lemmas:
        pool_verbs = pool_verbs | {"enable"}
        expanded_pool_lemmas = expanded_pool_lemmas | {"enable"}

    unseen_action_verbs = sent_required_verbs - pool_verbs - (symptom_safe_customer_lemmas & {"drain"})
    if kb_context_lemmas & {"drain"} and not IMPERATIVE_DRAIN_RE.search(sentence):
        unseen_action_verbs = unseen_action_verbs - {"drain"}
    elif IMPERATIVE_DRAIN_RE.search(sentence) and "drain" not in pool_verbs:
        unseen_action_verbs = unseen_action_verbs | {"drain"}
    # Never permit a mutating/procedural verb absent from approved actions even if mentioned by customer.
    unseen_mutating = (sent_required_verbs & MUTATING_OR_PROCEDURAL_VERBS) - pool_verbs
    if unseen_mutating or unseen_action_verbs:
        best_raw = max(calculate_overlap(sentence, t) for t in pool_texts)
        return {
            "matched": False,
            "best_overlap": round(best_raw, 3),
            "matched_action_id": None,
            "matched_step_number": None,
            "matched_action": None,
        }

    allowed_vocab = expanded_pool_lemmas | kb_context_lemmas | symptom_safe_customer_lemmas
    # "running" is harmless descriptive phrasing strictly when KB guidance covers background/workload activity
    if {"background", "workload", "workloads"} & expanded_pool_lemmas:
        allowed_vocab = allowed_vocab | {"running"}
    supported_ratio = len(sent_core & allowed_vocab) / len(sent_core) if sent_core else 1.0
    kb_hits = sent_core & expanded_pool_lemmas

    best_overlap = 0.0
    best_action_score = 0.0
    best_action_id: str | None = None
    best_statement_type: str | None = None
    best_step_number: int | None = None
    best_action_record: dict[str, Any] | None = None

    records = candidate_actions if candidate_actions else [
        {"action_id": None, "action_text": s, "statement_type": None, "step_number": idx}
        for idx, s in enumerate(fallback_statements, start=1)
    ]
    for rec in records:
        text = rec["action_text"]
        overlap = calculate_overlap(sentence, text)
        rec_tokens = _expand_safe_tokens(_meaningful_tokens(text)) - GENERIC_CONTEXT_TOKENS
        rec_core = rec_tokens | kb_context_lemmas
        verb_overlap = len(sent_required_verbs & rec_tokens) / len(sent_required_verbs) if sent_required_verbs else 1.0
        concept_overlap = len(sent_core & rec_core) / len(sent_core) if sent_core else 1.0
        action_score = 0.40 * verb_overlap + 0.60 * concept_overlap

        if overlap > best_overlap or (overlap == best_overlap and action_score > best_action_score):
            best_overlap = overlap
            best_action_id = rec.get("action_id")
            best_statement_type = rec.get("statement_type")
            best_step_number = rec.get("step_number")
            best_action_record = rec
        if action_score > best_action_score:
            best_action_score = action_score
            if best_action_id is None or best_overlap < minimum_overlap:
                best_action_id = rec.get("action_id")
                best_statement_type = rec.get("statement_type")
                best_step_number = rec.get("step_number")
                best_action_record = rec

    min_kb_hits = 1 if len(sent_core) <= 2 else 2

    # Criterion 1: Lexical threshold >= 0.35 + verb discipline + no fabricated surrounding tokens
    if best_overlap >= minimum_overlap and (len(sent_core) < 4 or supported_ratio >= 0.60):
        return {
            "matched": True,
            "best_overlap": round(best_overlap, 3),
            "matched_action_id": best_action_id,
            "matched_statement_type": best_statement_type,
            "matched_step_number": best_step_number,
            "matched_action": best_action_record,
        }

    # Criterion 2: Instruction-level paraphrase / combined-action verification without weakening safety
    if len(kb_hits) >= min_kb_hits and supported_ratio >= 0.85 and best_action_score >= 0.45:
        return {
            "matched": True,
            "best_overlap": round(best_overlap, 3),
            "matched_action_id": best_action_id,
            "matched_statement_type": best_statement_type,
            "matched_step_number": best_step_number,
            "matched_action": best_action_record,
        }

    return {
        "matched": False,
        "best_overlap": round(best_overlap, 3),
        "matched_action_id": best_action_id,
        "matched_statement_type": best_statement_type,
        "matched_step_number": best_step_number,
        "matched_action": best_action_record,
    }


def _classify_statement_type(
    sentence: str,
    sent_meaningful: set[str],
    kb_guidance_lemmas: set[str],
    customer_lemmas: set[str] | None = None,
    kb_context_lemmas: set[str] | None = None,
) -> str:
    action_verb_set = {_lemma(v) for v in IMPERATIVE_ACTION_VERBS}
    verbs_in_sent = (sent_meaningful & action_verb_set) - SAFE_WRAPPER_VERBS

    raw_lower_tokens = normalize_tokens(sentence)
    has_escalation_target = bool(ESCALATION_SENTENCE_RE.search(sentence)) or (
        "apple" in raw_lower_tokens and "support" in raw_lower_tokens
    )
    symptom_tokens = ((customer_lemmas or set()) | (kb_context_lemmas or set())) & {"charge", "drain", "overheat", "shut"}
    non_esc_verbs = verbs_in_sent - {"contact", "reach", "visit"} - symptom_tokens
    if has_escalation_target and not non_esc_verbs:
        return "escalation_instruction"

    if SAFETY_WARNING_SENTENCE_RE.search(sentence):
        return "safety_warning"

    if verbs_in_sent or ">" in sentence or LOOK_FOR_ACTION_RE.search(sentence):
        return "actionable_instruction"

    # Distinguish declarative verified explanation vs non-technical/customer recap later inside _evaluate_sentence
    return "declarative_or_context"


NON_SPLIT_COLON_PREFIX_RE = re.compile(
    r"^(?:Note|Important safety note|Prerequisite|Applies to|If the issue persists or involves)$",
    re.IGNORECASE,
)


def _split_response_sentences(cleaned_response: str) -> list[str]:
    """Split response into sentences without severing rendered labels or inline prerequisites."""
    raw_parts = [part.strip() for part in SENTENCE_PATTERN.split(cleaned_response) if part.strip()]
    merged: list[str] = []
    idx = 0
    while idx < len(raw_parts):
        part = raw_parts[idx]
        if part.endswith(":"):
            label = part[:-1].strip()
            last_paren = label.rfind("(")
            prefix_head = label[last_paren + 1 :].strip() if last_paren != -1 else label
            if NON_SPLIT_COLON_PREFIX_RE.match(prefix_head) and idx + 1 < len(raw_parts):
                merged.append(f"{part} {raw_parts[idx + 1]}")
                idx += 2
                continue
            if idx + 1 < len(raw_parts):
                idx += 1
                continue
        if merged and part.lower().startswith("(prerequisite"):
            merged[-1] = f"{merged[-1]} {part}"
            idx += 1
            continue
        merged.append(part)
        idx += 1
    return [s for s in merged if s and not s.endswith(":")]


def _is_valid_device_scope_disclaimer(
    sentence: str,
    action_plan: dict[str, Any] | None,
) -> bool:
    """Allow explicit multi-device scope disclaimers generated for covered vs uncovered devices."""
    if not isinstance(action_plan, dict):
        return False
    dev_ctx = action_plan.get("device_context") or {}
    covered = set(dev_ctx.get("covered_devices") or [])
    uncovered = set(dev_ctx.get("uncovered_devices") or [])
    if not covered or not uncovered:
        return False

    sent_lower = sentence.lower().strip()
    scope_covered_pattern = re.match(
        r"^(?:note:\s*)?the verified troubleshooting steps below apply only to your (.+?)\.?$",
        sent_lower,
    )
    if scope_covered_pattern:
        mentioned = detect_customer_device_families(scope_covered_pattern.group(1))
        return bool(mentioned) and mentioned.issubset(covered)

    scope_uncovered_pattern = re.match(
        r"^verified troubleshooting instructions for your (.+?) are not covered here"
        r"(?:;\s*please contact apple support for (.+?) assistance if needed)?\.?$",
        sent_lower,
    )
    if scope_uncovered_pattern:
        mentioned = detect_customer_device_families(scope_uncovered_pattern.group(1))
        return bool(mentioned) and mentioned.issubset(uncovered)

    return False


def _validate_clarification_grounding(
    response: str,
    action_plan: dict[str, Any],
    customer_message: str | None,
) -> dict[str, Any]:
    """Validate that a clarification response asks a safe clarifying question with zero troubleshooting steps."""
    cleaned = response.strip().replace("**", "")
    sentences = _split_response_sentences(cleaned)
    if not sentences:
        return {
            "grounded": False,
            "reason": "Clarification response is empty.",
            "unsupported_sentences": [],
            "sentence_audit": [],
        }

    cust_text = customer_message if isinstance(customer_message, str) else ""
    cust_numbers = set(NUMBER_PATTERN.findall(cust_text))
    cust_versions = {m.group(0).lower() for m in VERSION_PATTERN.finditer(cust_text)}
    clarifying_verb_allowlist = {"experience", "clarify", "specify", "ask", "use", "contact"}
    strict_forbidden_verbs = ({_lemma(v) for v in IMPERATIVE_ACTION_VERBS} | {
        "restart", "reboot", "force", "tap", "open", "click", "update", "install",
        "upgrade", "charge", "unplug", "plug", "drain", "discharge", "calibrate",
        "erase", "restore", "reset", "disable", "enable", "replace", "swap",
        "buy", "purchase", "disconnect", "press", "hold", "heat", "dry",
    }) - clarifying_verb_allowlist

    unsupported: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    has_question = False

    for sentence in sentences:
        if "?" in sentence:
            has_question = True
        sent_tokens = _meaningful_tokens(sentence)
        sent_numbers = set(NUMBER_PATTERN.findall(sentence))
        sent_versions = {m.group(0).lower() for m in VERSION_PATTERN.finditer(sentence)}

        unsafe_reason = None
        if URL_PATTERN.search(sentence) or USERNAME_PATTERN.search(sentence):
            unsafe_reason = "unsupported_url_or_artifact"
        elif PRICE_PATTERN.search(sentence) or WARRANTY_CLAIM_PATTERN.search(sentence):
            unsafe_reason = "unsupported_price_or_warranty"
        elif not sent_numbers.issubset(cust_numbers) or not sent_versions.issubset(cust_versions):
            unsafe_reason = "unsupported_numeric_or_version"
        elif SETTINGS_PATH_RE.search(sentence):
            unsafe_reason = "unsupported_settings_navigation"
        elif sent_tokens & strict_forbidden_verbs:
            unsafe_reason = "unsupported_clarification_instruction"
        elif re.search(
            r"\b(?:battery health|low power mode|optimized battery charging|force restart|smc|nvram|system settings)\b",
            sentence,
            re.IGNORECASE,
        ):
            unsafe_reason = "unsupported_clarification_instruction"

        supported = unsafe_reason is None
        category = "clarification_request" if supported else unsafe_reason
        audit.append({
            "sentence": sentence,
            "category": category,
            "statement_type": "clarification_request",
            "source_role": "clarification",
            "supported": supported,
            "best_overlap": 1.0 if supported else 0.0,
            "matched_action_id": None,
            "matched_step_number": None,
        })
        if not supported:
            unsupported.append({
                "sentence": sentence,
                "best_overlap": 0.0,
                "category": category,
            })

    if not has_question:
        unsupported.append({
            "sentence": cleaned,
            "best_overlap": 0.0,
            "category": "missing_clarification_question",
        })

    if unsupported:
        return {
            "grounded": False,
            "reason": "Clarification response violated strict zero-instruction clarification rules.",
            "unsupported_sentences": unsupported,
            "sentence_audit": audit,
        }

    return {
        "grounded": True,
        "reason": "Clarification prompt is safe and contains no ungrounded troubleshooting instructions.",
        "unsupported_sentences": [],
        "sentence_audit": audit,
    }


def _evaluate_sentence(
    *,
    sentence: str,
    guidance_statements: list[str],
    approved_actions: list[dict[str, Any]],
    kb_guidance_lemmas: set[str],
    kb_context_lemmas: set[str],
    kb_numbers: set[str],
    kb_versions: set[str],
    kb_safety_sources: list[str],
    prohibited_sets: list[set[str]],
    has_hazard_warning_kb: bool,
    applicable_devices: set[str],
    has_applicable_kb: bool,
    customer_devices: set[str],
    customer_lemmas: set[str],
    customer_numbers: set[str],
    customer_versions: set[str],
    minimum_overlap: float,
    kb_escalation_sources: list[str] | None = None,
    action_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # 1. URL / username artifacts inside a sentence
    if URL_PATTERN.search(sentence) or USERNAME_PATTERN.search(sentence):
        return {
            "supported": False,
            "category": "unsupported_url_or_artifact",
            "statement_type": "unsupported",
            "best_overlap": 0.0,
            "matched_action_id": None,
        }

    # 2. Price / warranty claims not supported by verified KB guidance
    kb_blob = " ".join(guidance_statements)
    if PRICE_PATTERN.search(sentence) and not PRICE_PATTERN.search(kb_blob):
        return {
            "supported": False,
            "category": "unsupported_price_or_warranty",
            "statement_type": "unsupported",
            "best_overlap": 0.0,
            "matched_action_id": None,
        }
    if WARRANTY_CLAIM_PATTERN.search(sentence) and not WARRANTY_CLAIM_PATTERN.search(kb_blob):
        return {
            "supported": False,
            "category": "unsupported_price_or_warranty",
            "statement_type": "unsupported",
            "best_overlap": 0.0,
            "matched_action_id": None,
        }

    # 3. Unsupported OS/device dotted versions or unsupported numeric thresholds
    sent_versions = {m.group(0).lower() for m in VERSION_PATTERN.finditer(sentence)}
    if not sent_versions.issubset(kb_versions | customer_versions):
        return {
            "supported": False,
            "category": "unsupported_numeric_or_version",
            "statement_type": "actionable_instruction",
            "best_overlap": 0.0,
            "matched_action_id": None,
        }

    sent_numbers = set(NUMBER_PATTERN.findall(sentence))
    if not sent_numbers.issubset(kb_numbers | customer_numbers):
        return {
            "supported": False,
            "category": "unsupported_numeric_or_version",
            "statement_type": "actionable_instruction",
            "best_overlap": 0.0,
            "matched_action_id": None,
        }

    # Allow deterministic escalation-condition summary ("If the issue persists or involves: ..., please contact Apple Support.")
    # before hazard contradiction checks when conditions match verified KB escalation_conditions verbatim.
    sent_meaningful = _meaningful_tokens(sentence)
    action_verb_set = {_lemma(v) for v in IMPERATIVE_ACTION_VERBS}
    if kb_escalation_sources and sentence.lower().lstrip().startswith("if the issue persists or involves:"):
        esc_body = re.sub(
            r"^\s*If the issue persists or involves:\s*",
            "",
            sentence,
            flags=re.IGNORECASE,
        )
        esc_body = re.sub(
            r",?\s*please contact Apple Support\.?$",
            "",
            esc_body,
            flags=re.IGNORECASE,
        ).strip()
        esc_target = esc_body or sentence
        esc_candidates = list(kb_escalation_sources)
        if len(kb_escalation_sources) > 1:
            esc_candidates.append("; ".join(kb_escalation_sources))
        esc_overlap = max(
            (calculate_overlap(esc_target, src) for src in esc_candidates),
            default=0.0,
        )
        esc_source_lemmas = _meaningful_tokens(" ".join(kb_escalation_sources))
        esc_verbs = (
            (sent_meaningful & action_verb_set)
            - SAFE_WRAPPER_VERBS
            - esc_source_lemmas
            - {"contact", "reach", "persist", "involve", "assist"}
        )
        if esc_overlap >= minimum_overlap and not esc_verbs:
            return {
                "supported": True,
                "category": "escalation_instruction",
                "statement_type": "escalation_instruction",
                "best_overlap": round(esc_overlap, 3),
                "matched_action_id": None,
            }

    # 4. Contradiction against explicit KB "Do not / Avoid / Stop using" directives
    if _conflicts_with_kb(sentence, prohibited_sets, has_hazard_warning_kb):
        return {
            "supported": False,
            "category": "conflicting_kb_instruction",
            "statement_type": "safety_warning",
            "best_overlap": 0.0,
            "matched_action_id": None,
        }

    # 4b. Settings navigation path check: any "Settings > ..." breadcrumb segment must exist in KB guidance
    for path_match in SETTINGS_PATH_RE.finditer(sentence):
        path_segments = _meaningful_tokens(path_match.group(0)) - {"setting", "system"}
        if path_segments - kb_guidance_lemmas:
            return {
                "supported": False,
                "category": "unsupported_settings_navigation",
                "statement_type": "actionable_instruction",
                "best_overlap": 0.0,
                "matched_action_id": None,
            }

    # 5. Pure non-technical conversational filler (with improved action-verb coverage)
    if _is_valid_device_scope_disclaimer(sentence, action_plan):
        return {
            "supported": True,
            "category": "device_scope_disclaimer",
            "statement_type": "device_scope_disclaimer",
            "best_overlap": 1.0,
            "matched_action_id": None,
        }

    has_any_action_verb = bool(sent_meaningful & action_verb_set)
    if not is_technical_sentence(sentence) and not has_any_action_verb:
        return {
            "supported": True,
            "category": "non_technical",
            "statement_type": "non_technical",
            "best_overlap": 1.0,
            "matched_action_id": None,
        }

    # 6. Device applicability enforcement
    if not has_applicable_kb or _sentence_conflicts_with_customer_device(sentence, customer_devices, applicable_devices):
        return {
            "supported": False,
            "category": "unsupported_device_applicability",
            "statement_type": "actionable_instruction",
            "best_overlap": 0.0,
            "matched_action_id": None,
        }

    best_overlap = max((calculate_overlap(sentence, g) for g in guidance_statements), default=0.0)
    sent_core = sent_meaningful - GENERIC_CONTEXT_TOKENS

    symptom_allowed_verbs = kb_context_lemmas & {"drain"}
    symptom_safe_customer_lemmas = customer_lemmas - (action_verb_set - symptom_allowed_verbs)

    # Check descriptive customer_context BEFORE forcing actionable classification
    # (handles customer-echoed participles like "when plugged into the wall adapter").
    imperative_verbs_used = sent_meaningful & action_verb_set
    sent_tech = (sent_meaningful & TECHNICAL_TERMS) - GENERIC_CONTEXT_TOKENS
    known_tech = customer_lemmas | kb_context_lemmas | kb_guidance_lemmas
    starts_imperative = sentence.lower().lstrip().startswith(
        ("please ", "try ", "open ", "tap ", "plug ", "unplug ", "clear ", "reset ", "disable ", "turn ", "update ", "restart ", "check ", "review ")
    )
    if (
        customer_lemmas
        and sent_core
        and not starts_imperative
        and not IMPERATIVE_DRAIN_RE.search(sentence)
        and sent_tech.issubset(known_tech)
    ):
        has_directive_verb = bool(
            (imperative_verbs_used - SAFE_WRAPPER_VERBS)
            - (customer_lemmas - {"open", "clear", "reset", "disable", "install", "download", "adjust", "calibrate", "erase", "discharge"})
        )
        empathy_fillers = {
            _lemma(w)
            for w in {
                "understand", "sorry", "frustrating", "frustrate", "frustrated", "frustration",
                "annoying", "annoy", "annoyed", "concern", "concerning", "concerned",
                "glad", "happy", "hope", "hear", "assist", "assistance", "help",
                "experience", "experiencing", "how", "very", "truly", "really",
                "this", "that", "here", "must", "some", "too",
            }
        }
        effective_core = sent_core - empathy_fillers
        expanded_cust = customer_lemmas | {
            t[:-2] for t in customer_lemmas if len(t) > 4 and t.endswith("ly")
        }
        cust_overlap_ratio = (
            len(effective_core & (expanded_cust | kb_context_lemmas)) / len(effective_core)
            if effective_core
            else 1.0
        )
        if not has_directive_verb and cust_overlap_ratio >= 0.70 and not ESCALATION_SENTENCE_RE.search(sentence):
            return {
                "supported": True,
                "category": "customer_context",
                "statement_type": "customer_context",
                "best_overlap": round(best_overlap, 3),
                "matched_action_id": None,
            }

    stmt_class = _classify_statement_type(
        sentence,
        sent_meaningful,
        kb_guidance_lemmas,
        customer_lemmas=customer_lemmas,
        kb_context_lemmas=kb_context_lemmas,
    )

    # Category 1: Escalation instructions (must contain no extra unsupported troubleshooting directives)
    escalation_actions = [a for a in approved_actions if a["statement_type"] == "escalation_instruction"]
    raw_lower_tokens = normalize_tokens(sentence)
    has_escalation_target = bool(ESCALATION_SENTENCE_RE.search(sentence)) or (
        "apple" in raw_lower_tokens and "support" in raw_lower_tokens
    )
    if stmt_class == "escalation_instruction" or has_escalation_target:
        match_esc = _match_action_pool(
            sentence=sentence,
            sent_core=sent_core,
            candidate_actions=escalation_actions,
            fallback_statements=guidance_statements if stmt_class == "escalation_instruction" else [],
            symptom_safe_customer_lemmas=symptom_safe_customer_lemmas,
            kb_context_lemmas=kb_context_lemmas,
            minimum_overlap=minimum_overlap,
        )
        if match_esc["matched"] and (stmt_class == "escalation_instruction" or match_esc["matched_action_id"]):
            return {
                "supported": True,
                "category": "escalation_instruction",
                "statement_type": "escalation_instruction",
                "best_overlap": match_esc["best_overlap"],
                "matched_action_id": match_esc["matched_action_id"],
            }
        if kb_escalation_sources and (
            sentence.lower().lstrip().startswith("if the issue persists")
            or has_escalation_target
        ):
            esc_body = re.sub(
                r"^\s*If the issue persists or involves:\s*",
                "",
                sentence,
                flags=re.IGNORECASE,
            )
            esc_body = re.sub(
                r",?\s*please contact Apple Support\.?$",
                "",
                esc_body,
                flags=re.IGNORECASE,
            ).strip()
            esc_target = esc_body or sentence
            esc_candidates = list(kb_escalation_sources)
            if len(kb_escalation_sources) > 1:
                esc_candidates.append("; ".join(kb_escalation_sources))
            esc_overlap = max(
                (calculate_overlap(esc_target, src) for src in esc_candidates),
                default=0.0,
            )
            esc_source_lemmas = _meaningful_tokens(" ".join(kb_escalation_sources))
            esc_verbs = (
                (sent_meaningful & action_verb_set)
                - SAFE_WRAPPER_VERBS
                - esc_source_lemmas
                - {"contact", "reach", "persist", "involve", "assist"}
            )
            if esc_overlap >= minimum_overlap and not esc_verbs:
                return {
                    "supported": True,
                    "category": "escalation_instruction",
                    "statement_type": "escalation_instruction",
                    "best_overlap": round(esc_overlap, 3),
                    "matched_action_id": None,
                }
        if stmt_class == "escalation_instruction":
            # Generic safe Apple Support fallback closing ONLY when zero extra technical claims exist
            if "apple" in raw_lower_tokens and "support" in raw_lower_tokens and (
                {"contact", "reach", "advise", "recommend", "persist", "persists", "continue", "continues"} & raw_lower_tokens
            ):
                sent_tech_closing = (sent_meaningful & TECHNICAL_TERMS) - GENERIC_CONTEXT_TOKENS - {"support"}
                known_vocab_all = customer_lemmas | kb_context_lemmas | kb_guidance_lemmas
                if sent_tech_closing.issubset(known_vocab_all):
                    unseen_closing = (
                        sent_core
                        - known_vocab_all
                        - {"support", "contact", "reach", "persist", "persists", "diagnose", "diagnostics", "after"}
                    )
                    if not unseen_closing:
                        return {
                            "supported": True,
                            "category": "escalation_instruction",
                            "statement_type": "escalation_instruction",
                            "best_overlap": round(best_overlap, 3),
                            "matched_action_id": None,
                        }
            return {
                "supported": False,
                "category": "unsupported_instruction",
                "statement_type": "escalation_instruction",
                "best_overlap": round(best_overlap, 3),
                "matched_action_id": None,
            }

    # Category 2: Safety warnings
    has_safety_prefix = bool(re.match(r"^\s*Important safety note:\s*", sentence, flags=re.IGNORECASE))
    if stmt_class == "safety_warning" or has_safety_prefix:
        safety_sentence = (
            re.sub(r"^\s*Important safety note:\s*", "", sentence, flags=re.IGNORECASE).strip()
            if has_safety_prefix
            else sentence
        )
        safety_sent_core = (_meaningful_tokens(safety_sentence) - GENERIC_CONTEXT_TOKENS) or sent_core
        safety_actions = [a for a in approved_actions if a["statement_type"] == "safety_warning"]
        safety_fallbacks = list(kb_safety_sources)
        safety_kb_context = kb_context_lemmas | _meaningful_tokens(" ".join(kb_safety_sources))
        match_warn = _match_action_pool(
            sentence=safety_sentence,
            sent_core=safety_sent_core,
            candidate_actions=safety_actions,
            fallback_statements=safety_fallbacks,
            symptom_safe_customer_lemmas=symptom_safe_customer_lemmas,
            kb_context_lemmas=safety_kb_context,
            minimum_overlap=minimum_overlap,
        )
        if not match_warn["matched"] and safety_fallbacks:
            fallback_warn = _match_action_pool(
                sentence=safety_sentence,
                sent_core=safety_sent_core,
                candidate_actions=[],
                fallback_statements=safety_fallbacks,
                symptom_safe_customer_lemmas=symptom_safe_customer_lemmas,
                kb_context_lemmas=safety_kb_context,
                minimum_overlap=minimum_overlap,
            )
            if fallback_warn["matched"]:
                match_warn = fallback_warn
        if match_warn["matched"] and not match_warn.get("matched_action_id"):
            step_safety_candidates = [
                a for a in approved_actions if a.get("safe_for_auto_recommendation")
            ]
            if step_safety_candidates:
                action_id_match = _match_action_pool(
                    sentence=safety_sentence,
                    sent_core=safety_sent_core,
                    candidate_actions=step_safety_candidates,
                    fallback_statements=[],
                    symptom_safe_customer_lemmas=symptom_safe_customer_lemmas,
                    kb_context_lemmas=safety_kb_context,
                    minimum_overlap=minimum_overlap,
                )
                if action_id_match["matched"] and action_id_match.get("matched_action_id"):
                    match_warn = action_id_match
        if match_warn["matched"]:
            return {
                "supported": True,
                "category": "safety_warning",
                "statement_type": "safety_warning",
                "best_overlap": match_warn["best_overlap"],
                "matched_action_id": match_warn["matched_action_id"],
            }
        imperative_used = (sent_meaningful & action_verb_set) - SAFE_WRAPPER_VERBS
        if imperative_used or has_safety_prefix:
            return {
                "supported": False,
                "category": "unsupported_safety_warning",
                "statement_type": "safety_warning",
                "best_overlap": match_warn["best_overlap"],
                "matched_action_id": match_warn["matched_action_id"],
            }

    if not sent_core:
        return {
            "supported": True,
            "category": "customer_context",
            "statement_type": "customer_context",
            "best_overlap": round(best_overlap, 3),
            "matched_action_id": None,
        }

    # Category 4: Actionable troubleshooting instructions (traceable to approved_actions)
    if stmt_class == "actionable_instruction":
        # Some customer-symptom-prefixed sentences (e.g. "If battery drains quickly, review usage...")
        # include both customer symptom words and an approved action.
        auto_actions = [
            a
            for a in approved_actions
            if a["statement_type"] in {"actionable_instruction", "safety_warning", "escalation_instruction", "general_explanation"}
            and a["safe_for_auto_recommendation"]
        ]
        prereq_suffix_match = re.search(r"\s*\(Prerequisite:\s*([^)]+)\)\.?$", sentence, flags=re.IGNORECASE)
        match_target_sentence = (
            sentence[: prereq_suffix_match.start()].strip()
            if prereq_suffix_match
            else sentence
        )
        match_target_core = (
            (_meaningful_tokens(match_target_sentence) - GENERIC_CONTEXT_TOKENS) or sent_core
            if prereq_suffix_match
            else sent_core
        )
        # Allow customer symptom recap when no mutating verb is unseen and the actionable clause
        # matches an approved action cleanly.
        match_act = _match_action_pool(
            sentence=match_target_sentence,
            sent_core=match_target_core,
            candidate_actions=auto_actions,
            fallback_statements=guidance_statements,
            symptom_safe_customer_lemmas=symptom_safe_customer_lemmas,
            kb_context_lemmas=kb_context_lemmas,
            minimum_overlap=minimum_overlap,
        )
        if match_act["matched"] and prereq_suffix_match:
            attached_prereq = prereq_suffix_match.group(1).strip()
            matched_action = match_act.get("matched_action") or {}
            expected_prereqs = [str(p).strip() for p in (matched_action.get("prerequisites") or []) if isinstance(p, str)]
            if not expected_prereqs or not any(
                ep.lower() in attached_prereq.lower() or calculate_overlap(attached_prereq, ep) >= 0.70
                for ep in expected_prereqs
            ):
                match_act = {**match_act, "matched": False}
        if match_act["matched"]:
            if _has_missing_prerequisite(sentence, match_act.get("matched_action"), customer_message=None):
                return {
                    "supported": False,
                    "category": "missing_prerequisite",
                    "statement_type": "actionable_instruction",
                    "best_overlap": match_act["best_overlap"],
                    "matched_action_id": match_act["matched_action_id"],
                    "matched_step_number": match_act.get("matched_step_number"),
                }
            resolved_type = (
                "general_explanation"
                if match_act.get("matched_statement_type") == "general_explanation" and not starts_imperative
                else "actionable_instruction"
            )
            return {
                "supported": True,
                "category": resolved_type,
                "statement_type": resolved_type,
                "best_overlap": match_act["best_overlap"],
                "matched_action_id": match_act["matched_action_id"],
                "matched_step_number": match_act.get("matched_step_number"),
            }
        return {
            "supported": False,
            "category": "unsupported_actionable_instruction",
            "statement_type": "actionable_instruction",
            "best_overlap": match_act["best_overlap"],
            "matched_action_id": match_act["matched_action_id"],
        }

    # Category 5: General explanatory statements (must match verified KB facts, not fabricated causes)
    explanation_actions = [
        a
        for a in approved_actions
        if a["statement_type"] in {"general_explanation", "actionable_instruction", "safety_warning", "escalation_instruction"}
    ]
    match_exp = _match_action_pool(
        sentence=sentence,
        sent_core=sent_core,
        candidate_actions=explanation_actions,
        fallback_statements=guidance_statements,
        symptom_safe_customer_lemmas=symptom_safe_customer_lemmas,
        kb_context_lemmas=kb_context_lemmas,
        minimum_overlap=minimum_overlap,
    )
    if match_exp["matched"]:
        # Guard against invented causal explanations ("might be due to...", "refers to...")
        # that stitch customer symptom words onto an unrelated KB topic.
        kb_direct_ratio = len(sent_core & _expand_safe_tokens(kb_guidance_lemmas)) / len(sent_core)
        if kb_direct_ratio >= 0.70:
            return {
                "supported": True,
                "category": "general_explanation",
                "statement_type": "general_explanation",
                "best_overlap": match_exp["best_overlap"],
                "matched_action_id": match_exp["matched_action_id"],
            }

    return {
        "supported": False,
        "category": "unsupported_explanation",
        "statement_type": "general_explanation",
        "best_overlap": match_exp["best_overlap"],
        "matched_action_id": match_exp["matched_action_id"],
    }


def _has_missing_prerequisite(
    sentence: str,
    matched_action: dict[str, Any] | None,
    customer_message: str | None,
) -> bool:
    """Verify explicit model/architecture prerequisites are preserved when an action is conditioned on them."""
    if not isinstance(matched_action, dict):
        return False
    prereqs = matched_action.get("prerequisites") or []
    if not prereqs:
        return False

    prereq_blob = " ".join(str(p).lower() for p in prereqs if isinstance(p, str))
    sent_lower = sentence.lower()
    cust_lower = customer_message.lower() if isinstance(customer_message, str) else ""

    # Require explicit chip/OS-generation qualifiers only when the sentence invokes the model-gated step
    if "intel" in prereq_blob and ("system management controller" in sent_lower or "smc" in sent_lower):
        if "intel" not in sent_lower and "intel" not in cust_lower:
            return True
    if "iphone 14" in prereq_blob and ("battery health & charging" in sent_lower or "low power mode" in sent_lower):
        if "14" not in sent_lower and "14" not in cust_lower:
            return True
    if "iphone 15" in prereq_blob and "power mode" in sent_lower and "low power mode" not in sent_lower.replace("power mode", "", 1):
        if "15" not in sent_lower and "15" not in cust_lower:
            return True
    return False
def _infer_source_role(outcome: dict[str, Any]) -> str:
    stmt_type = outcome.get("statement_type")
    cat = outcome.get("category")
    if stmt_type == "clarification_request" or cat == "clarification_request":
        return "clarification"
    if stmt_type in {"safety_warning", "escalation_instruction"}:
        return "safety_escalation"
    if outcome.get("matched_action_id") is not None or cat == "device_scope_disclaimer":
        return "rendered_action"
    if cat in {"non_technical", "customer_context"}:
        return "llm_conversational"
    return "rendered_action"


def validate_grounding(
    response: Any,
    verified_knowledge: Any,
    minimum_overlap: float = 0.35,
    customer_message: str | None = None,
    action_plan: dict[str, Any] | None = None,
    require_complete_plan: bool = False,
) -> dict[str, Any]:
    if not isinstance(response, str) or not response.strip():
        return {
            "grounded": False,
            "reason": "The response is empty or invalid.",
            "unsupported_sentences": [],
            "sentence_audit": [],
        }

    if not isinstance(verified_knowledge, list):
        return {
            "grounded": False,
            "reason": "Verified knowledge must be a list.",
            "unsupported_sentences": [],
            "sentence_audit": [],
        }

    customer_devices = detect_customer_device_families(customer_message)
    applicable_items = filter_kb_by_device_applicability(
        verified_knowledge,
        customer_message=customer_message,
    )
    if action_plan is not None:
        if not isinstance(action_plan, dict):
            return {
                "grounded": False,
                "reason": "Action plan must be a mapping.",
                "unsupported_sentences": [],
                "sentence_audit": [],
            }
        if action_plan.get("plan_status") == "clarification_needed":
            return _validate_clarification_grounding(
                response=response,
                action_plan=action_plan,
                customer_message=customer_message,
            )
        if not action_plan.get("can_execute_troubleshooting") or not action_plan.get("selected_actions"):
            return {
                "grounded": False,
                "reason": "Action plan is empty or blocked; no troubleshooting instructions are permitted.",
                "unsupported_sentences": [
                    {
                        "sentence": response.strip(),
                        "best_overlap": 0.0,
                        "category": "unsupported_action_plan",
                    }
                ],
                "sentence_audit": [
                    {
                        "sentence": response.strip(),
                        "category": "unsupported_action_plan",
                        "statement_type": "actionable_instruction",
                        "source_role": "rendered_action",
                        "supported": False,
                        "best_overlap": 0.0,
                        "matched_action_id": None,
                    }
                ],
            }
        plan_kb_ids = set(action_plan.get("source_kb_ids") or [])
        if plan_kb_ids:
            applicable_items = [item for item in applicable_items if str(item.get("id")) in plan_kb_ids]
    has_applicable_kb = bool(applicable_items)

    guidance_statements: list[str] = []
    kb_context_parts: list[str] = []
    kb_safety_sources: list[str] = []
    kb_escalation_sources: list[str] = []
    applicable_devices: set[str] = set()
    has_hazard_warning_kb = False

    for item in applicable_items:
        guidance = item.get("guidance", [])
        if not isinstance(guidance, list):
            continue

        for statement in guidance:
            if isinstance(statement, str) and statement.strip():
                clean_stmt = statement.strip()
                guidance_statements.append(clean_stmt)
                kb_safety_sources.append(clean_stmt)

        for field in ("product", "topic", "title"):
            val = item.get(field)
            if isinstance(val, str) and val.strip():
                kb_context_parts.append(val.strip())

        devices = item.get("device_applicability", [])
        if isinstance(devices, list):
            dev_strs = [str(d) for d in devices if isinstance(d, str)]
            kb_context_parts.extend(dev_strs)
            applicable_devices.update(detect_customer_device_families(" ".join(dev_strs)))
        elif isinstance(item.get("product"), str):
            applicable_devices.update(detect_customer_device_families(item["product"]))

        symptoms = item.get("supported_symptoms", [])
        if isinstance(symptoms, list):
            kb_context_parts.extend(str(s) for s in symptoms if isinstance(s, str))

        esc_conditions = item.get("escalation_conditions", [])
        if isinstance(esc_conditions, list):
            for cond in esc_conditions:
                if isinstance(cond, str) and cond.strip():
                    kb_escalation_sources.append(cond.strip())
                    kb_context_parts.append(cond.strip())

        warnings_list = item.get("safety_warnings", [])
        if isinstance(warnings_list, list):
            for w in warnings_list:
                if isinstance(w, str) and w.strip():
                    kb_safety_sources.append(w.strip())
                    if "stop using" in w.lower() or "never instruct" in w.lower():
                        has_hazard_warning_kb = True
        if item.get("id") == "APPLE-BAT-012":
            has_hazard_warning_kb = True

    if isinstance(action_plan, dict):
        for cond in action_plan.get("escalation_conditions") or []:
            if isinstance(cond, str) and cond.strip():
                kb_escalation_sources.append(cond.strip())
                kb_context_parts.append(cond.strip())

    if not guidance_statements:
        verified_raw = [
            item
            for item in verified_knowledge
            if isinstance(item, dict) and item.get("verification_status") in (None, "verified")
        ]
        if verified_raw and customer_devices and not has_applicable_kb:
            return {
                "grounded": False,
                "reason": "No verified guidance is applicable to the customer's specified device.",
                "unsupported_sentences": [
                    {
                        "sentence": response.strip(),
                        "best_overlap": 0.0,
                        "category": "unsupported_device_applicability",
                    }
                ],
                "sentence_audit": [
                    {
                        "sentence": response.strip(),
                        "category": "unsupported_device_applicability",
                        "statement_type": "unsupported",
                        "supported": False,
                        "best_overlap": 0.0,
                        "matched_action_id": None,
                    }
                ],
            }
        return {
            "grounded": False,
            "reason": "No verified guidance is available.",
            "unsupported_sentences": [],
            "sentence_audit": [],
        }

    approved_actions = extract_approved_actions(
        applicable_items,
        customer_message=customer_message,
        include_non_auto=True,
    )
    if action_plan is not None:
        plan_actions = (
            list(action_plan.get("selected_actions") or [])
            + list(action_plan.get("supporting_explanations") or [])
            + list(action_plan.get("escalation_instructions") or [])
        )
        # Preserve safety_warning records from KB in addition to ordered selected steps
        safety_acts = [a for a in approved_actions if a.get("statement_type") == "safety_warning"]
        seen_aid = {a["action_id"] for a in plan_actions if a.get("action_id")}
        approved_actions = plan_actions + [a for a in safety_acts if a.get("action_id") not in seen_aid]

    prereq_texts = [
        str(p).strip()
        for act in approved_actions
        for p in (act.get("prerequisites") or [])
        if isinstance(p, str) and p.strip()
    ]
    if prereq_texts:
        kb_context_parts.extend(prereq_texts)

    cleaned_response = response.strip().replace("**", "")
    cleaned_response = re.sub(r"\bStep\s+\d+\s*:\s*", "", cleaned_response, flags=re.IGNORECASE)
    cleaned_response = re.sub(r"(?:^|(?<=\s))\d+[.)]\s+", "", cleaned_response)
    sentences = _split_response_sentences(cleaned_response)

    kb_guidance_lemmas = _meaningful_tokens(" ".join(guidance_statements))
    kb_context_lemmas = _meaningful_tokens(" ".join(kb_context_parts))
    kb_blob = " ".join(guidance_statements + kb_context_parts)
    kb_numbers = set(NUMBER_PATTERN.findall(kb_blob))
    kb_versions = {m.group(0).lower() for m in VERSION_PATTERN.finditer(kb_blob)}

    cust_text = customer_message if isinstance(customer_message, str) else ""
    customer_lemmas = _meaningful_tokens(cust_text)
    customer_numbers = set(NUMBER_PATTERN.findall(cust_text))
    customer_versions = {m.group(0).lower() for m in VERSION_PATTERN.finditer(cust_text)}

    prohibited_sets = _extract_prohibited_phrases(kb_safety_sources)

    unsupported_sentences: list[dict[str, Any]] = []
    sentence_audit: list[dict[str, Any]] = []
    max_seen_step = 0

    for sentence in sentences:
        outcome = _evaluate_sentence(
            sentence=sentence,
            guidance_statements=guidance_statements,
            approved_actions=approved_actions,
            kb_guidance_lemmas=kb_guidance_lemmas,
            kb_context_lemmas=kb_context_lemmas,
            kb_numbers=kb_numbers,
            kb_versions=kb_versions,
            kb_safety_sources=kb_safety_sources,
            prohibited_sets=prohibited_sets,
            has_hazard_warning_kb=has_hazard_warning_kb,
            applicable_devices=applicable_devices,
            has_applicable_kb=has_applicable_kb,
            customer_devices=customer_devices,
            customer_lemmas=customer_lemmas,
            customer_numbers=customer_numbers,
            customer_versions=customer_versions,
            minimum_overlap=minimum_overlap,
            kb_escalation_sources=kb_escalation_sources,
            action_plan=action_plan,
        )
        step_num = outcome.get("matched_step_number")
        if (
            action_plan is not None
            and outcome["supported"]
            and outcome["statement_type"] in {"actionable_instruction", "safety_warning"}
            and isinstance(step_num, int)
        ):
            if step_num < max_seen_step:
                outcome = {
                    **outcome,
                    "supported": False,
                    "category": "unsupported_action_order",
                }
            else:
                max_seen_step = step_num
        sentence_audit.append({
            "sentence": sentence,
            "category": outcome["category"],
            "statement_type": outcome["statement_type"],
            "source_role": _infer_source_role(outcome),
            "supported": outcome["supported"],
            "best_overlap": outcome["best_overlap"],
            "matched_action_id": outcome["matched_action_id"],
            "matched_step_number": outcome.get("matched_step_number"),
        })
        if not outcome["supported"]:
            unsupported_sentences.append({
                "sentence": sentence,
                "best_overlap": outcome["best_overlap"],
                "category": outcome["category"],
            })

    if unsupported_sentences:
        return {
            "grounded": False,
            "reason": (
                "One or more technical statements could not "
                "be sufficiently matched to verified guidance."
            ),
            "unsupported_sentences": unsupported_sentences,
            "sentence_audit": sentence_audit,
        }

    if require_complete_plan and isinstance(action_plan, dict) and action_plan.get("selected_actions"):
        matched_ids = {
            entry["matched_action_id"]
            for entry in sentence_audit
            if entry["supported"] and entry.get("matched_action_id")
        }
        required_ids = [
            step["action_id"]
            for step in action_plan["selected_actions"]
            if step.get("safe_for_auto_recommendation", True) and step.get("action_id")
        ]
        missing_ids = [aid for aid in required_ids if aid not in matched_ids]
        if missing_ids:
            return {
                "grounded": False,
                "reason": "Rendered response omitted one or more required approved troubleshooting actions.",
                "unsupported_sentences": [
                    {
                        "sentence": response.strip(),
                        "best_overlap": 0.0,
                        "category": "incomplete_action_plan",
                        "missing_action_ids": missing_ids,
                    }
                ],
                "sentence_audit": sentence_audit,
            }

    return {
        "grounded": True,
        "reason": (
            "Technical statements passed the structured "
            "grounding and safety check."
        ),
        "unsupported_sentences": [],
        "sentence_audit": sentence_audit,
    }
