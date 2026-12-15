import re
from urllib.parse import urlsplit

from safety_guardrail import CRISIS_RESOURCE_URLS


_UNIVERSITY_OF_RE = re.compile(
    r"\bUniversity of\s+[A-Za-z][\w&'.-]*(?:\s+[A-Za-z][\w&'.-]*)*"
    r"(?=\s+(?:have|has|need|needs|want|wants|require|requires|required|"
    r"admission|admissions|deadline|deadlines|financial|scholarship|scholarships|"
    r"apply|application|applications|campus|major|majors|tuition|essay|essays|"
    r"transfer|transfers|open|closed|offer|offers|look|looks|start|starts|"
    r"what|who|when|where|why|how|is|are|was|were|do|does|did)\b|[?!.]\Z|\Z)",
    re.IGNORECASE,
)

_NAMED_INSTITUTION_LOWER_RE = re.compile(
    r"\b[a-z][\w&'.-]*(?:\s+[a-z][\w&'.-]*)*\s+"
    r"(?:university|college|institute|school|community college|state university)\b"
    r"(?=\s+(?:have|has|need|needs|want|wants|require|requires|required|"
    r"admission|admissions|deadline|deadlines|financial|scholarship|scholarships|"
    r"apply|application|applications|campus|major|majors|tuition|essay|essays|"
    r"transfer|transfers|open|closed|offer|offers|look|looks|start|starts|"
    r"what|who|when|where|why|how|is|are|was|were|do|does|did)\b|[?!.]\Z|\Z)",
)

_NAMED_INSTITUTION_RE = re.compile(
    r"\b(?:[A-Z]{2,8}|[A-Z][\w&'.-]*(?:\s+[A-Z][\w&'.-]*)*)\s+"
    r"(?:University|College|Institute|School|Community College|State University)\b"
    r"(?=\s+(?:have|has|need|needs|want|wants|require|requires|required|"
    r"admission|admissions|deadline|deadlines|financial|scholarship|scholarships|"
    r"apply|application|applications|campus|major|majors|tuition|essay|essays|"
    r"transfer|transfers|open|closed|offer|offers|look|looks|start|starts|"
    r"what|who|when|where|why|how|is|are|was|were|do|does|did)\b|[?!.]\Z|\Z)",
)

_UC_RE = re.compile(r"\bUC\s+[A-Z][\w&'.-]*(?:\s+[A-Z][\w&'.-]*)*", re.IGNORECASE)

_INSTITUTION_MARKERS = (
    "course",
    "courses",
    "class",
    "classes",
    "apply",
    "admission",
    "admissions",
    "acceptance",
    "requirements",
    "deadline",
    "deadlines",
    "financial aid",
    "scholarship",
    "scholarships",
    "campus",
    "transfer",
    "major",
    "majors",
    "tuition",
    "essay",
    "housing",
    "major",
    "majors",
    "tuition",
    "program",
    "programs",
)

_INSTITUTION_QUERY_FILLER_WORDS = {
    "a",
    "about",
    "admission",
    "admissions",
    "aid",
    "an",
    "application",
    "applications",
    "apply",
    "are",
    "at",
    "by",
    "can",
    "classes",
    "college",
    "courses",
    "deadline",
    "deadlines",
    "did",
    "do",
    "does",
    "for",
    "financial",
    "have",
    "how",
    "in",
    "is",
    "major",
    "majors",
    "me",
    "of",
    "on",
    "program",
    "programs",
    "question",
    "requirements",
    "scholarship",
    "scholarships",
    "the",
    "to",
    "transfer",
    "tuition",
    "offered",
    "university",
    "what",
    "whatre",
    "whats",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "would",
}

_NON_INSTITUTION_ACRONYMS = {
    "ACT",
    "AP",
    "CSS",
    "EFC",
    "FAFSA",
    "GPA",
    "GRE",
    "IELTS",
    "SAI",
    "SAT",
    "TOEFL",
}

_GENERIC_WORDS = {
    "university",
    "college",
    "institute",
    "school",
    "community",
    "state",
    "california",
    "of",
    "the",
    "and",
    "for",
    "at",
    "campus",
}

_TRAILING_QUERY_WORDS = {
    "have",
    "has",
    "need",
    "needs",
    "want",
    "wants",
    "require",
    "requires",
    "required",
    "admission",
    "admissions",
    "deadline",
    "deadlines",
    "financial",
    "scholarship",
    "scholarships",
    "apply",
    "application",
    "applications",
    "campus",
    "major",
    "majors",
    "tuition",
    "essay",
    "essays",
    "transfer",
    "transfers",
    "open",
    "closed",
    "offer",
    "offers",
    "look",
    "looks",
    "start",
    "starts",
    "what",
    "who",
    "when",
    "where",
    "why",
    "how",
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
}


def _normalize_tokens(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", text.lower()) if token]


def _trim_trailing_query_words(phrase: str) -> str:
    words = phrase.split()
    while words and words[-1].lower() in _TRAILING_QUERY_WORDS:
        words.pop()
    return " ".join(words)


def _trim_lowercase_institution_candidate(phrase: str) -> str:
    words = [
        re.sub(r"[^a-z0-9]", "", word.lower())
        for word in phrase.split()
    ]
    words = [word for word in words if word]
    while words and (
        words[0] in _INSTITUTION_QUERY_FILLER_WORDS
        or words[0].upper() in _NON_INSTITUTION_ACRONYMS
    ):
        words.pop(0)

    lowered_words = words
    if lowered_words[-2:] in (["community", "college"], ["state", "university"]):
        name_words = words[:-2]
    elif lowered_words and lowered_words[-1] in {
        "university",
        "college",
        "institute",
        "school",
    }:
        name_words = words[:-1]
    else:
        return ""
    if not name_words:
        return ""
    return " ".join(words)


def _extract_institution_phrase(query: str) -> str:
    cleaned_query = re.sub(r"[,:;()\[\]{}]", " ", query)
    for pattern in (_UNIVERSITY_OF_RE, _UC_RE, _NAMED_INSTITUTION_RE, _NAMED_INSTITUTION_LOWER_RE):
        candidate_query = (
            cleaned_query.lower()
            if pattern is _NAMED_INSTITUTION_LOWER_RE
            else cleaned_query
        )
        match = pattern.search(candidate_query)
        if match:
            phrase = _trim_trailing_query_words(match.group(0).strip())
            if pattern is _NAMED_INSTITUTION_LOWER_RE:
                phrase = _trim_lowercase_institution_candidate(phrase)
                if not phrase:
                    continue
            return phrase

    lowered = query.lower()
    if not any(marker in lowered for marker in _INSTITUTION_MARKERS):
        return ""

    acronym_after_preposition = re.search(r"\b(?:by|at|for|from|about|of)\s+(?P<acro>[A-Z]{2,8})\b", query)
    if acronym_after_preposition and acronym_after_preposition.group("acro") not in _NON_INSTITUTION_ACRONYMS:
        return acronym_after_preposition.group("acro")

    acronym_match = re.search(r"\b[A-Z]{2,8}\b", query)
    if acronym_match and acronym_match.group(0) not in _NON_INSTITUTION_ACRONYMS:
        return acronym_match.group(0)

    return ""


def extract_institution_phrase(query: str) -> str:
    """Return a university or college named in a query, if one is present."""
    return _extract_institution_phrase(query)


def institution_key_from_url(url: str) -> str:
    """Return the registrable .edu host used to group university sources."""
    if not url:
        return ""
    parsed = urlsplit(url if "://" in url else f"//{url}")
    host = (parsed.hostname or "").lower().removeprefix("www.").rstrip(".")
    labels = host.split(".")
    if host.endswith(".edu.au") and len(labels) >= 3:
        return ".".join(labels[-3:])
    if host.endswith(".ac.uk") and len(labels) >= 3:
        return ".".join(labels[-3:])
    if host.endswith(".edu") and len(labels) >= 2:
        return ".".join(labels[-2:])
    return ""


def _institution_signatures(phrase: str) -> tuple[str, str, list[str]]:
    words = re.findall(r"[A-Za-z0-9]+", phrase)
    compact = re.sub(r"[^a-z0-9]+", "", phrase.lower())

    initials = ""
    if len(words) > 1 and words[0].lower() == "uc":
        initials = "uc" + "".join(
            word[0].lower()
            for word in words[1:]
            if word and word.lower() not in {"of", "the", "and", "for", "at"}
        )
    elif len(words) > 1:
        initials = "".join(
            word[0].lower()
            for word in words
            if word and word.lower() not in {"of", "the", "and", "for", "at"}
        )

    tokens = [
        token
        for token in _normalize_tokens(phrase)
        if token not in _GENERIC_WORDS and len(token) >= 3
    ]

    return compact, initials, tokens


def institution_matches_metadata(query: str, metadata: dict) -> bool:
    """Match a named institution to its indexed name, domain key, or source URL."""
    phrase = _extract_institution_phrase(query)
    if not phrase:
        return True

    compact, initials, tokens = _institution_signatures(phrase)
    query_tokens = set(tokens)
    explicit_identity = (
        metadata.get("institution_name", ""),
        metadata.get("institution_key", ""),
    )
    candidates = explicit_identity if any(explicit_identity) else (
        metadata.get("url", ""),
        metadata.get("source_url", ""),
        metadata.get("canonical_url", ""),
    )
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        candidate_compact, candidate_initials, _ = _institution_signatures(candidate)
        if compact and (
            compact == candidate_compact
            or (len(compact) >= 3 and compact == candidate_initials)
        ):
            return True
        if len(initials) >= 3 and (
            initials == candidate_initials or initials in candidate_compact
        ):
            return True
        candidate_tokens = set(_normalize_tokens(candidate))
        if query_tokens and query_tokens.issubset(candidate_tokens):
            return True
    return False


def filter_sources_for_query(query: str, source_urls: list[str]) -> list[str]:
    """
    Keep only sources related to the specific university named in the query.

    When the query does not name a university or similar institution, the
    original source list is returned unchanged.
    """
    phrase = _extract_institution_phrase(query)
    if not phrase:
        return source_urls

    crisis_resource_urls = {
        resource.lower().rstrip("/") for resource in CRISIS_RESOURCE_URLS
    }
    return [
        url
        for url in source_urls
        if (
            url.lower().rstrip("/") in crisis_resource_urls
            or institution_matches_metadata(query, {"url": url})
        )
    ]


def should_omit_sources_section(query: str, source_urls: list[str]) -> bool:
    """Return True when a university-specific query has no matching sources."""
    return bool(_extract_institution_phrase(query)) and not filter_sources_for_query(query, source_urls)