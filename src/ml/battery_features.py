import html
import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Minimal negation-preserving stopword list targeting noisy function words (including 'at', 'off')
NEGATION_SAFE_STOPWORDS = {
    "a", "an", "the", "at", "off", "from", "to", "of", "in", "on", "for", "with",
    "and", "or", "is", "are", "was", "were", "be", "been", "being", "am",
    "i", "me", "my", "you", "your", "it", "its", "this", "that", "these", "those",
    "just", "so", "very", "really", "im", "ive", "ya", "yall",
}

LIGHT_NORM_RULES = [
    (re.compile(r"\bbatteries\b"), "battery"),
    (re.compile(r"\bchargers\b"), "charger"),
    (re.compile(r"\bcables\b"), "cable"),
    (re.compile(r"\bports\b"), "port"),
    (re.compile(r"\bdrained\b|\bdrains\b|\bdraining\b"), "drain"),
    (re.compile(r"\bswelling\b|\bswollen\b|\bswells\b"), "swell"),
    (re.compile(r"\bbulging\b|\bbulged\b|\bbulges\b"), "bulge"),
    (re.compile(r"\boverheated\b|\boverheating\b|\boverheats\b"), "overheat"),
    (re.compile(r"\bheats\b|\bheated\b|\bheating\b"), "heat"),
    (re.compile(r"\bcrashes\b|\bcrashing\b|\bcrashed\b"), "crash"),
    (re.compile(r"\bshuts\b|\bshutting\b"), "shut"),
    (re.compile(r"\bdies\b|\bdying\b|\bdied\b"), "die"),
]

PHRASE_BINDINGS = [
    (re.compile(r"\bno\s+change\b"), "no_change"),
    (re.compile(r"\bturns?\s+off\b"), "turn_off"),
    (re.compile(r"\bshuts?\s+off\b"), "shut_off"),
    (re.compile(r"\bon\s+(?:the\s+)?charger\b"), "on_charger"),
    (re.compile(r"\boff\s+(?:the\s+)?charger\b"), "off_charger"),
]


class BatteryTextPreprocessor(BaseEstimator, TransformerMixin):
    """Negation-preserving text preprocessing for battery intent tweets."""

    def __init__(self, decode_html=True, normalize_text=True, remove_noisy_stopwords=False, bind_phrases=True):
        self.decode_html = decode_html
        self.normalize_text = normalize_text
        self.remove_noisy_stopwords = remove_noisy_stopwords
        self.bind_phrases = bind_phrases

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for raw in X:
            t = "" if raw is None else str(raw)
            if self.decode_html:
                t = html.unescape(t)
            t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
            t = t.lower()
            if self.bind_phrases:
                for pat, rep in PHRASE_BINDINGS:
                    t = pat.sub(rep, t)
            if self.normalize_text:
                for pat, rep in LIGHT_NORM_RULES:
                    t = pat.sub(rep, t)
            if self.remove_noisy_stopwords:
                tokens = re.findall(r"[a-z0-9_']+%?", t)
                tokens = [tok for tok in tokens if tok not in NEGATION_SAFE_STOPWORDS]
                t = " ".join(tokens)
            out.append(t)
        return out


class DomainFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts leak-free domain cues strictly from customer_text."""

    FEATURE_NAMES = [
        "high_pct_shutdown",
        "pct_drop",
        "while_charging",
        "charging_failure",
        "accessory_error",
        "financial_charge",
        "swelling_bulge",
        "negation_no_change",
        "has_negation",
        "heat_cue",
        "drain_cue",
        "lpm_cue",
        "replacement_cue",
        "health_cue",
        "is_multi_symptom",
    ]

    def __init__(self, scale=1.0):
        self.scale = scale

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for raw in X:
            t = html.unescape("" if raw is None else str(raw)).lower()
            t = t.replace("\u2019", "'").replace("\u2018", "'")

            f_high_pct = float(bool(
                re.search(r"(?:dies|died|dying|shuts?\s*down|shut\s*off|turns?\s*off|power\s*off)\s+(?:at|with|on|around)?\s*(?:[2-9]\d|100)\s*%", t)
                or re.search(r"(?:[2-9]\d|100)\s*%.*?(?:dies|died|shuts?\s*down|shut\s*off|turns?\s*off)", t)
            ))
            f_pct_drop = float(bool(
                re.search(r"(?:from\s*)?\d+\s*%\s*(?:to|down\s*to)\s*\d+\s*%", t)
            ))
            f_while_chg = float(bool(
                re.search(r"(?:while|when)\s+(?:on\s+(?:the\s+)?charger|charging|plugged\s+in)|on\s+(?:the\s+)?charger", t)
            ))
            f_chg_fail = float(bool(
                re.search(r"not\s+charging|won'?t\s+charge|doesn'?t\s+charge|refuses?\s+to\s+charge|charging\s+(?:port|cable|cord|adapter|case|led)|blinking\s+(?:dim\s+)?(?:green|orange|amber)|charge\s+port", t)
            ))
            f_acc_err = float(bool(
                re.search(r"accessory\s+(?:not\s+supported|doesn'?t\s+work|may\s+not)|this\s+accessory", t)
            ))
            f_fin_chg = float(bool(
                re.search(r"credit\s+card|debit\s+card|itunes|apple\s+music|gift\s+card|refund|invoice|billing|\$\d+|£\d+|charged\s+(?:me|twice|over|\$|£)", t)
            ))
            f_swell = float(bool(
                re.search(r"swell\w*|bulg\w*|puff\w*|expand\w*|splitting\s+open|breaking\s+out", t)
            ))
            f_no_chg = float(bool(
                re.search(r"no\s+change|not\s+(?:a\s+)?battery|nothing\s+wrong\s+with\s+(?:the\s+)?battery|battery\s+is\s+fine", t)
            ))
            f_neg = float(bool(
                re.search(r"\b(?:no|not|never|none|nothing|neither|without)\b", t)
            ))
            f_heat = float(bool(
                re.search(r"\b(?:overheat\w*|hot|heating|burning\s+up|scorching)\b", t)
            ))
            f_drain = float(bool(
                re.search(r"\b(?:drain\w*|deplet\w*|doesn'?t\s+last\s+long|lasts?\s+(?:only\s+)?\d+\s*(?:hrs?|hours?|mins?|minutes?)|charge\s+(?:it\s+)?\d+\s+times\s+a\s+day)\b", t)
            ))
            f_lpm = float(bool(re.search(r"\blow\s+power\s+mode\b", t)))
            f_rep = float(bool(re.search(r"\b(?:replace\w*|new\s+battery)\b", t)))
            f_health = float(bool(re.search(r"\b(?:battery\s+health|capacity|service\s+battery|wear|cycle)\b", t)))

            sym_count = f_heat + f_drain + f_chg_fail + f_high_pct + f_swell + f_lpm + f_rep + f_health
            f_multi = 1.0 if sym_count >= 2.0 else 0.0

            rows.append([
                f_high_pct, f_pct_drop, f_while_chg, f_chg_fail, f_acc_err,
                f_fin_chg, f_swell, f_no_chg, f_neg, f_heat, f_drain,
                f_lpm, f_rep, f_health, f_multi,
            ])
        return np.asarray(rows, dtype=float) * self.scale

