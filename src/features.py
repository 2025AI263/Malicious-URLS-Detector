"""
features.py
-----------
Raw URL string  ->  numbers.

Do custom transformers yahan hain. Dono scikit-learn ke BaseEstimator +
TransformerMixin se bane hain, is liye ye Pipeline ke andar fit/transform
hote hain (matlab test data ka koi data leak nahi hota).

1. UrlFeatureExtractor : handcrafted numeric features (length, dots, IP, ...)
2. TldExtractor         : URL ka TLD (.com, .xyz ...) categorical feature
"""
import math
import re
from collections import Counter
from urllib.parse import urlparse

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

SUSPICIOUS_WORDS = [
    "login", "verify", "secure", "account", "update", "bank", "signin",
    "confirm", "password", "paypal", "free", "bonus", "webscr", "support",
]

SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "cutt.ly", "rebrand.ly", "shorturl.at", "tiny.cc",
}

IP_RE = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")
HEX_IP_RE = re.compile(r"^0x[0-9a-f]+$", re.I)

FEATURE_NAMES = [
    "url_len", "host_len", "path_len", "query_len",
    "n_dots", "n_hyphens", "n_underscores", "n_digits", "n_letters",
    "digit_letter_ratio", "n_at", "n_question", "n_equals", "n_percent",
    "n_ampersand", "n_slashes", "path_depth", "n_subdomains",
    "has_ip", "is_https", "has_port", "n_suspicious_words",
    "is_shortener", "entropy",
]


def _parse(url: str):
    """Safely split URL into (host, path, query, port). Scheme na ho to http:// laga do."""
    url = str(url).strip()
    candidate = url if "://" in url else "http://" + url
    try:
        p = urlparse(candidate)
        try:
            port = p.port
        except ValueError:
            port = None
        return p.hostname or "", p.path or "", p.query or "", port
    except ValueError:  # malformed URL, e.g. 'http://[abc'
        host = candidate.split("//", 1)[-1].split("/", 1)[0]
        return host, "", "", None


def _entropy(s: str) -> float:
    """Shannon entropy: random-looking strings ki entropy zyada hoti hai."""
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_one(url: str) -> list:
    """Ek URL -> FEATURE_NAMES ke order me numbers ki list."""
    url = str(url).strip()
    low = url.lower()
    host, path, query, port = _parse(url)
    host = host.lower()

    n_digits = sum(ch.isdigit() for ch in url)
    n_letters = sum(ch.isalpha() for ch in url)
    labels = [x for x in host.split(".") if x]
    # Naive subdomain count: 'a.b.example.com' -> 2  (www ko ginte nahi)
    n_sub = max(len([x for x in labels if x != "www"]) - 2, 0)

    return [
        len(url), len(host), len(path), len(query),
        url.count("."), url.count("-"), url.count("_"), n_digits, n_letters,
        n_digits / (n_letters + 1),
        url.count("@"), url.count("?"), url.count("="), url.count("%"),
        url.count("&"), url.count("/"),
        len([s for s in path.split("/") if s]),
        n_sub,
        int(bool(IP_RE.match(host) or HEX_IP_RE.match(host))),
        int(low.startswith("https://")),
        int(port is not None),
        sum(w in low for w in SUSPICIOUS_WORDS),
        int(host in SHORTENERS or host.replace("www.", "") in SHORTENERS),
        _entropy(url),
    ]


def get_tld(url: str) -> str:
    host, *_ = _parse(url)
    host = host.lower()
    if not host:
        return "none"
    if IP_RE.match(host):
        return "ip"
    return host.rsplit(".", 1)[-1] if "." in host else "none"


class UrlFeatureExtractor(BaseEstimator, TransformerMixin):
    """Handcrafted numeric features. Input: 1 column of URLs."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        urls = np.asarray(X).reshape(-1)
        return np.array([extract_one(u) for u in urls], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)


class TldExtractor(BaseEstimator, TransformerMixin):
    """URL -> TLD string, 2D shape (n, 1) taake OneHotEncoder use kar sake."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        urls = np.asarray(X).reshape(-1)
        return np.array([[get_tld(u)] for u in urls], dtype=object)

    def get_feature_names_out(self, input_features=None):
        return np.array(["tld"])
