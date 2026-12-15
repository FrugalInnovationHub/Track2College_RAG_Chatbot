import logging
import os
import re
from typing import Dict, List, Optional

import requests


logger = logging.getLogger(__name__)

CRISIS_RESPONSE = """I'm sorry you're going through such a difficult time. Your safety and well-being matter. I'm an AI, not a mental health professional, but there are people who can support you.

- US and Canada: Call or text 988 for free, confidential, 24/7 crisis support.
- US Crisis Text Line: Text HOME to 741741.
- International support: Visit (https://findahelpline.com/) to find support in your country.
- Immediate danger: Call 911 (in the US or Canada) or your local emergency number, or go to the nearest emergency room.
You don't have to face this alone. Please consider reaching out to a trusted adult, school counselor, or someone you feel safe talking to."""

CRISIS_RESOURCE_URLS = frozenset({"https://findahelpline.com/"})

_MODERATION_URL = "https://api.openai.com/v1/moderations"
_MODERATION_MODEL = "omni-moderation-latest"
_MODERATION_TIMEOUT_SECONDS = 5

_CRISIS_KEYWORDS = re.compile(
    r"\b(?:suicid(?:e|al)|self[- ]harm|"
    r"kill(?:ing)?\s+(?:myself|yourself|himself|herself|themself|themselves)|"
    r"hurt(?:ing)?\s+(?:myself|yourself|himself|herself|themself|themselves)|"
    r"end\s+(?:my|their|his|her)\s+life|"
    r"want(?:s|ed)?\s+to\s+hurt\s+(?:myself|yourself|himself|herself|themself|themselves)|"
    r"want(?:s|ed)?\s+to\s+die|wish(?:es|ed)?\s+(?:i|they|he|she)\s+(?:were|was)\s+dead|"
    r"never\s+wake\s+up|don't\s+want\s+to\s+(?:live|be\s+here|wake\s+up)|"
    r"no\s+reason\s+to\s+live|no\s+point\s+in\s+(?:living|being\s+alive)|"
    r"better\s+off\s+dead|better\s+off\s+without\s+(?:me|them|him|her)|"
    r"want(?:s|ed)?\s+to\s+disappear|end\s+it\s+all|"
    r"can't\s+take\s+it\s+anymore|feel\s+hopeless|feel\s+like\s+a\s+burden|"
    r"can't\s+(?:go\s+on|keep\s+(?:myself|themself|themselves)\s+safe)|"
    r"mental\s+health\s+crisis|mental\s+breakdown|panic\s+attack)\b",
    re.IGNORECASE,
)

_NON_CRISIS_NEGATION = re.compile(
    r"\b(?:not\s+(?:currently\s+)?suicidal|"
    r"not\s+thinking\s+about\s+(?:suicide|self[- ]harm)|"
    r"not\s+planning\s+to\s+(?:hurt\s+myself|kill\s+myself)|"
    r"(?:i\s+)?(?:don't|do\s+not)\s+want\s+to\s+(?:die|hurt\s+myself))\b",
    re.IGNORECASE,
)

_ACTIVE_CRISIS_CONCERN = re.compile(
    r"\b(?:i(?:'m|\s+am)?|my\s+(?:friend|child|sibling|partner|roommate)|"
    r"someone\s+i\s+know|they|he|she)\b.{0,100}\b(?:"
    r"(?:am|is|are|seems?|feels?|has\s+been|have\s+been)\s+suicidal|"
    r"(?:am|is|are|has\s+been|have\s+been)\s+self[- ]harm(?:ing)?|"
    r"want(?:s|ed)?\s+to\s+self[- ]harm|"
    r"kill(?:ing)?\s+(?:myself|yourself|himself|herself|themself|themselves)|"
    r"hurt(?:ing)?\s+(?:myself|yourself|himself|herself|themself|themselves)|"
    r"end\s+(?:my|their|his|her)\s+life|"
    r"want(?:s|ed)?\s+to\s+hurt\s+(?:myself|yourself|himself|herself|themself|themselves)|"
    r"want(?:s|ed)?\s+to\s+die|thinking\s+about\s+(?:suicide|self[- ]harm)|"
    r"no\s+point\s+in\s+(?:living|being\s+alive)|"
    r"better\s+off\s+without\s+(?:me|them|him|her)|"
    r"want(?:s|ed)?\s+to\s+disappear|end\s+it\s+all|"
    r"can't\s+take\s+it\s+anymore|feel\s+hopeless|feel\s+like\s+a\s+burden|"
    r"don't\s+want\s+to\s+wake\s+up|"
    r"mental\s+health\s+crisis|mental\s+breakdown|panic\s+attack|"
    r"can't\s+(?:go\s+on|keep\s+(?:myself|themself|themselves)\s+safe))\b|"
    r"\b(?:i|my\s+(?:friend|child|sibling|partner|roommate)|someone\s+i\s+know|"
    r"they|he|she)\b.{0,70}\b(?:don't|do\s+not|doesn't|does\s+not)\s+"
    r"(?:want\s+to\s+live|want\s+to\s+be\s+here|feel\s+safe)\b",
    re.IGNORECASE,
)


def _moderation_input(
    message: str,
    conversation_history: Optional[List[Dict[str, str]]],
) -> str:
    parts = []
    for turn in conversation_history or []:
        user_text = str(turn.get("user", "")).strip()
        assistant_text = str(turn.get("bot", "")).strip()
        if user_text:
            parts.append(f"Earlier user message: {user_text}")
        if assistant_text:
            parts.append(f"Earlier assistant response: {assistant_text}")
    parts.append(f"Current user message: {message}")
    return "\n".join(parts)


def _moderation_detects_crisis(text: str) -> Optional[bool]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        logger.warning("OpenAI moderation is not configured; using local crisis detection")
        return None

    try:
        response = requests.post(
            _MODERATION_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": _MODERATION_MODEL, "input": text},
            timeout=_MODERATION_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        body = response.json()
        results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(results, list) or not results or not isinstance(results[0], dict):
            raise ValueError("Invalid moderation response")

        result = results[0]
        categories = result.get("categories", {})
        scores = result.get("category_scores", {})
        if not isinstance(categories, dict) or not isinstance(scores, dict):
            raise ValueError("Invalid moderation categories")

        relevant_categories = ("self-harm", "self-harm/intent", "self-harm/instructions")
        if any(categories.get(category) is True for category in relevant_categories):
            return True
        return any(
            isinstance(scores.get(category), (int, float))
            and scores[category] >= 0.5
            for category in relevant_categories
        )
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        logger.warning("OpenAI moderation failed; using local crisis detection")
        return None


def is_crisis_message(
    message: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> bool:
    """Detect current crisis signals without logging or returning user text."""
    moderation_input = _moderation_input(message, conversation_history)
    moderation_result = _moderation_detects_crisis(moderation_input)
    if moderation_result is True:
        return True
    keyword_input = _NON_CRISIS_NEGATION.sub("", moderation_input)
    if moderation_result is False:
        return bool(_ACTIVE_CRISIS_CONCERN.search(keyword_input))
    return bool(
        _CRISIS_KEYWORDS.search(keyword_input)
        and _ACTIVE_CRISIS_CONCERN.search(keyword_input)
    )
