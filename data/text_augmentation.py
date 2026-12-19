"""Training-only surface-noise augmentation for model text inputs.

The transforms preserve the intended proposition while perturbing style cues that
counterfactual probes found the scorer could exploit.  The module intentionally
uses only the Python standard library so individual transforms are easy to audit.
"""

from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass
from typing import Any, Sequence


SUPPORTED_STYLES = (
    "terminal_punctuation",
    "sentence_split",
    "punctuation_removal",
    "repeated_punctuation",
    "user_mention_prefix",
    "short_url_suffix",
    "single_abbreviation",
    "single_typo",
    "single_leet",
    "hashtag_removal",
    "neutral_emoji_suffix",
)

_SURFACE_PUNCTUATION_RE = re.compile(r'[.,!?;:"“”()\[\]{}]')
_REPEATABLE_PUNCTUATION_RE = re.compile(r"[.,!?;:]")
_TERMINAL_PUNCTUATION_RE = re.compile(
    r"[.!?;:]+(?=(?:[\"'”’\)\]}]+)?\s*$)"
)
_CLOSING_QUOTE_TO_OPENING = {"\"": "\"", "'": "'", "”": "“", "’": "‘"}
_SENTENCE_CONNECTORS = (
    "and", "but", "or", "so", "because", "yet", "while", "although",
    "though", "however", "therefore", "then", "when", "where", "which",
    "who", "that",
)
_CONNECTOR_ALTERNATION = "|".join(_SENTENCE_CONNECTORS)
_COMMA_CONNECTOR_RE = re.compile(
    rf",\s+(?=(?:but|and|so|yet|while)\b)", re.IGNORECASE
)
_CONNECTOR_BOUNDARY_RE = re.compile(
    rf"(?<![.!?])\s+(?=(?:{_CONNECTOR_ALTERNATION})\b)", re.IGNORECASE
)
_CLAUSE_PUNCTUATION_RE = re.compile(r"[,;:]\s+")
_USER_MENTION_RE = re.compile(
    r"(?<!\w)@[A-Za-z0-9_]{1,30}\b|<user>",
    re.IGNORECASE,
)
_URL_RE = re.compile(
    r"(?:https?://|www\.)\S+|<url>|"
    r"(?<!\w)(?:t\.co|bit\.ly|tinyurl\.com|goo\.gl|ow\.ly)/\S+",
    re.IGNORECASE,
)
# A hashtag must contain at least one Unicode word character.  The left
# boundary excludes hashtags embedded in words or URL paths/fragments.
_HASHTAG_RE = re.compile(r"(?<![\w/])#\w+")
_LEET_MAP = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5"}
_TYPO_PROTECTED_WORDS = {
    "black", "women", "woman", "muslim", "muslims", "transgender", "jews",
    "jewish", "chinese", "immigrants", "inferior", "criminals", "terrorists",
    "beaten", "death", "violence", "threat", "culture", "prostitution",
}
_ABBREVIATIONS = (
    # Multi-word forms come first so candidate discovery can keep the most
    # natural phrase-level rewrite instead of partially abbreviating it.
    (re.compile(r"\bas soon as possible\b", re.IGNORECASE), "asap"),
    (re.compile(r"\bin my humble opinion\b", re.IGNORECASE), "imho"),
    (re.compile(r"\bin my opinion\b", re.IGNORECASE), "imo"),
    (re.compile(r"\bby the way\b", re.IGNORECASE), "btw"),
    (re.compile(r"\bto be honest\b", re.IGNORECASE), "tbh"),
    (re.compile(r"\bnot (?:going to|gonna) lie\b", re.IGNORECASE), "ngl"),
    (re.compile(r"\bbe right back\b", re.IGNORECASE), "brb"),
    (re.compile(r"\bright now\b", re.IGNORECASE), "rn"),
    (re.compile(r"\blet me know\b", re.IGNORECASE), "lmk"),
    (re.compile(r"\bfor your information\b", re.IGNORECASE), "fyi"),
    (re.compile(r"\bi (?:do not|don't) know\b", re.IGNORECASE), "idk"),
    (re.compile(r"\bi (?:do not|don't) care\b", re.IGNORECASE), "idc"),
    (re.compile(r"\bthank you\b", re.IGNORECASE), "thx"),
    (re.compile(r"\boh my (?:god|gosh)\b", re.IGNORECASE), "omg"),
    (re.compile(r"\bin real life\b", re.IGNORECASE), "irl"),
    (re.compile(r"\bdirect message\b", re.IGNORECASE), "dm"),
    (re.compile(r"\bgoing to\b", re.IGNORECASE), "gonna"),
    (re.compile(r"\bwant to\b", re.IGNORECASE), "wanna"),
    (re.compile(r"\bkind of\b", re.IGNORECASE), "kinda"),
    (re.compile(r"\bsort of\b", re.IGNORECASE), "sorta"),
    (re.compile(r"\byou are\b", re.IGNORECASE), "ur"),
    (re.compile(r"\bi am\b", re.IGNORECASE), "im"),
    (re.compile(r"\bwithout\b", re.IGNORECASE), "w/o"),
    (re.compile(r"\byour\b", re.IGNORECASE), "ur"),
    (re.compile(r"\byou\b", re.IGNORECASE), "u"),
    (re.compile(r"\bpeople\b", re.IGNORECASE), "ppl"),
    (re.compile(r"\bbecause\b", re.IGNORECASE), "cuz"),
    (re.compile(r"\bplease\b", re.IGNORECASE), "pls"),
    (re.compile(r"\bthanks\b", re.IGNORECASE), "thx"),
    (re.compile(r"\btomorrow\b", re.IGNORECASE), "tmrw"),
    (re.compile(r"\btonight\b", re.IGNORECASE), "2nite"),
    (re.compile(r"\blater\b", re.IGNORECASE), "l8r"),
    (re.compile(r"\bgreat\b", re.IGNORECASE), "gr8"),
    (re.compile(r"\bmessage\b", re.IGNORECASE), "msg"),
    (re.compile(r"\bpicture\b", re.IGNORECASE), "pic"),
    (re.compile(r"\bfavorite\b", re.IGNORECASE), "fav"),
    (re.compile(r"\bprobably\b", re.IGNORECASE), "prob"),
    (re.compile(r"\breally\b", re.IGNORECASE), "rly"),
    (re.compile(r"\bthough\b", re.IGNORECASE), "tho"),
    (re.compile(r"\bthrough\b", re.IGNORECASE), "thru"),
    (re.compile(r"\babout\b", re.IGNORECASE), "abt"),
    (re.compile(r"\bare\b", re.IGNORECASE), "r"),
    (re.compile(r"\bto\b", re.IGNORECASE), "2"),
    (re.compile(r"\bfor\b", re.IGNORECASE), "4"),
    (re.compile(r"\bwith\b", re.IGNORECASE), "w/"),
    (re.compile(r"\band\b", re.IGNORECASE), "&"),
)
_MENTION_PREFIXES = ("@user", "@someone", "@friend", "@account")
_SHORT_URL_HOSTS = ("t.co", "bit.ly", "tinyurl.com", "goo.gl", "ow.ly")
_NEUTRAL_EMOJIS = ("😐", "😶", "😑")
_APPLICATION_ORDER = {
    "terminal_punctuation": 0,
    "sentence_split": 0,
    "punctuation_removal": 0,
    "repeated_punctuation": 0,
    "hashtag_removal": 0,
    "single_abbreviation": 1,
    "single_typo": 2,
    "single_leet": 3,
    "user_mention_prefix": 4,
    "short_url_suffix": 5,
    "neutral_emoji_suffix": 6,
}
_PUNCTUATION_STYLES = frozenset({
    "terminal_punctuation",
    "sentence_split",
    "punctuation_removal",
    "repeated_punctuation",
})


@dataclass(frozen=True)
class TextAugmentationResult:
    """One text after zero or more transforms."""

    text: str
    styles: tuple[str, ...] = ()

    @property
    def augmented(self) -> bool:
        return bool(self.styles)


class TextAugmenter:
    """Randomly apply one or more proposition-preserving surface transforms.

    Randomness is supplied per call.  When no RNG is passed, the process-wide
    ``random`` module is used; PyTorch DataLoader seeds it independently in each
    worker, so runs remain reproducible from the training seed without cloning an
    identical private RNG into every worker.
    """

    def __init__(
        self,
        enabled: bool = False,
        apply_probability: float = 0.5,
        min_transforms: int = 1,
        max_transforms: int = 2,
        styles: Sequence[str] = SUPPORTED_STYLES,
    ):
        self.enabled = bool(enabled)
        self.apply_probability = float(apply_probability)
        self.min_transforms = int(min_transforms)
        self.max_transforms = int(max_transforms)
        self.styles = tuple(dict.fromkeys(str(style) for style in styles))
        self._validate()

    @classmethod
    def from_config(cls, cfg: Any | None) -> "TextAugmenter":
        """Build from a dict, DictConfig, or absent config section."""
        cfg = cfg or {}
        return cls(
            enabled=cfg.get("enabled", False),
            apply_probability=cfg.get("apply_probability", 0.5),
            min_transforms=cfg.get("min_transforms", 1),
            max_transforms=cfg.get("max_transforms", 2),
            styles=cfg.get("styles", SUPPORTED_STYLES),
        )

    def _validate(self) -> None:
        if not 0.0 <= self.apply_probability <= 1.0:
            raise ValueError("apply_probability must be in [0, 1]")
        if self.min_transforms < 1:
            raise ValueError("min_transforms must be at least 1")
        if self.max_transforms < self.min_transforms:
            raise ValueError("max_transforms must be >= min_transforms")
        if not self.styles:
            raise ValueError("styles must contain at least one transform")
        unknown = sorted(set(self.styles) - set(SUPPORTED_STYLES))
        if unknown:
            raise ValueError(
                f"Unknown text augmentation styles {unknown}; "
                f"supported styles are {list(SUPPORTED_STYLES)}"
            )

    def __call__(
        self,
        text: str,
        rng: Any | None = None,
    ) -> TextAugmentationResult:
        rng = rng or random
        original = str(text)
        if (
            not self.enabled
            or not original.strip()
            or rng.random() >= self.apply_probability
        ):
            return TextAugmentationResult(original)

        target_count = rng.randint(self.min_transforms, self.max_transforms)
        target_count = min(target_count, len(self.styles))
        remaining = list(self.styles)
        selected: list[str] = []

        while remaining and len(selected) < target_count:
            style = rng.choice(remaining)
            remaining.remove(style)
            if not self._is_applicable(original, style):
                continue
            selected.append(style)

            # Keep punctuation perturbations mutually exclusive. Otherwise a
            # later removal can erase an insertion/repetition and silently
            # turn a requested multi-transform sample into a no-op.
            if style in _PUNCTUATION_STYLES:
                for other_style in _PUNCTUATION_STYLES - {style}:
                    _discard(remaining, other_style)

        # Apply content-level edits before adding platform prefixes/suffixes,
        # so a later edit cannot corrupt a synthetic URL or mention.
        transformed = original
        applied: list[str] = []
        for style in sorted(selected, key=_APPLICATION_ORDER.__getitem__):
            candidate = self._apply_style(transformed, style, rng)
            if candidate is not None and candidate != transformed:
                transformed = candidate
                applied.append(style)

        return TextAugmentationResult(transformed, tuple(applied))

    @staticmethod
    def _is_applicable(text: str, style: str) -> bool:
        if style == "terminal_punctuation":
            return bool(text.strip())
        if style == "sentence_split":
            return bool(_sentence_split_candidates(text))
        if style == "punctuation_removal":
            if _URL_RE.search(text):
                return False
            transformed = _SURFACE_PUNCTUATION_RE.sub("", text)
            return bool(transformed.strip()) and transformed != text
        if style == "repeated_punctuation":
            return bool(_repeatable_punctuation_matches(text))
        if style == "user_mention_prefix":
            return _USER_MENTION_RE.search(text) is None
        if style == "short_url_suffix":
            return _URL_RE.search(text) is None
        if style == "single_abbreviation":
            return bool(_abbreviation_candidates(text))
        if style == "single_typo":
            return bool(_typo_candidates(text))
        if style == "single_leet":
            return bool(_leet_candidate_indices(text))
        if style == "hashtag_removal":
            return bool(_standalone_hashtag_matches(text))
        if style == "neutral_emoji_suffix":
            stripped = text.rstrip()
            return bool(stripped) and not stripped.endswith(_NEUTRAL_EMOJIS)
        raise ValueError(f"Unknown text augmentation style: {style}")

    @staticmethod
    def _apply_style(text: str, style: str, rng: Any) -> str | None:
        if style == "terminal_punctuation":
            without_terminal = _remove_terminal_punctuation(text)
            if without_terminal is not None:
                return without_terminal
            stripped = text.rstrip()
            trailing_whitespace = text[len(stripped):]
            return stripped + "." + trailing_whitespace

        if style == "sentence_split":
            candidates = _sentence_split_candidates(text)
            if not candidates:
                return None
            start, end = rng.choice(candidates)
            return text[:start] + ". " + text[end:]

        if style == "punctuation_removal":
            if _URL_RE.search(text):
                return None
            transformed = _SURFACE_PUNCTUATION_RE.sub("", text)
            transformed = re.sub(r"\s+", " ", transformed).strip()
            return transformed or None

        if style == "repeated_punctuation":
            matches = _repeatable_punctuation_matches(text)
            if not matches:
                return None
            match = rng.choice(matches)
            punctuation = match.group()
            repeated = punctuation * (1 + rng.randint(1, 3))
            return text[:match.start()] + repeated + text[match.end():]

        if style == "user_mention_prefix":
            # A mention anywhere in the text means the platform-noise cue is
            # already present; do not add a second synthetic mention.
            if _USER_MENTION_RE.search(text):
                return None
            return f"{rng.choice(_MENTION_PREFIXES)} {text}"

        if style == "short_url_suffix":
            # Treat any existing URL or URL placeholder as sufficient noise,
            # even when it occurs in the middle rather than at the suffix.
            if _URL_RE.search(text):
                return None
            host = rng.choice(_SHORT_URL_HOSTS)
            token_length = rng.randint(5, 8)
            token = "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(token_length))
            return f"{text.rstrip()} https://{host}/{token}"

        if style == "single_abbreviation":
            candidates = _abbreviation_candidates(text)
            if not candidates:
                return None
            start, end, replacement = rng.choice(candidates)
            return text[:start] + replacement + text[end:]

        if style == "single_typo":
            candidates = _typo_candidates(text)
            if not candidates:
                return None
            swap_at = rng.choice(candidates)
            return (
                text[:swap_at]
                + text[swap_at + 1]
                + text[swap_at]
                + text[swap_at + 2:]
            )

        if style == "single_leet":
            candidates = _leet_candidate_indices(text)
            if not candidates:
                return None
            index = rng.choice(candidates)
            replacement = _LEET_MAP[text[index].casefold()]
            return text[:index] + replacement + text[index + 1:]

        if style == "hashtag_removal":
            matches = _standalone_hashtag_matches(text)
            if not matches:
                return None
            remove_count = rng.randint(1, len(matches))
            selected = sorted(
                rng.sample(matches, remove_count),
                key=lambda match: match.start(),
            )
            parts: list[str] = []
            cursor = 0
            for match in selected:
                parts.append(text[cursor:match.start()])
                cursor = match.end()
            parts.append(text[cursor:])
            transformed = "".join(parts)
            # Removing a token must not leave doubled horizontal whitespace or
            # a space immediately before punctuation. Preserve line breaks.
            transformed = re.sub(r"[ \t]{2,}", " ", transformed)
            transformed = re.sub(r"[ \t]+([,.;:!?])", r"\1", transformed)
            transformed = re.sub(r"[ \t]+\n", "\n", transformed)
            transformed = re.sub(r"\n[ \t]+", "\n", transformed)
            return transformed.strip() or None

        if style == "neutral_emoji_suffix":
            stripped = text.rstrip()
            if not stripped or stripped.endswith(_NEUTRAL_EMOJIS):
                return None
            trailing_whitespace = text[len(stripped):]
            return f"{stripped} {rng.choice(_NEUTRAL_EMOJIS)}{trailing_whitespace}"

        raise ValueError(f"Unknown text augmentation style: {style}")


def _discard(values: list[str], value: str) -> None:
    try:
        values.remove(value)
    except ValueError:
        pass


def _sentence_split_candidates(text: str) -> list[tuple[int, int]]:
    """Return plausible internal clause boundaries without touching words.

    Prefer the same discourse-connector and existing comma/semicolon/colon
    boundaries used by the counterfactual probe. Replacing only the matched
    separator with ``. `` preserves every lexical token and leaves URLs,
    mentions, and hashtags intact.
    """
    candidates: dict[tuple[int, int], None] = {}
    for pattern in (
        _COMMA_CONNECTOR_RE,
        _CONNECTOR_BOUNDARY_RE,
        _CLAUSE_PUNCTUATION_RE,
    ):
        for match in pattern.finditer(text):
            before = text[:match.start()].strip()
            after = text[match.end():].strip()
            if before and after:
                candidates[(match.start(), match.end())] = None
    return list(candidates)


def _remove_terminal_punctuation(text: str) -> str | None:
    """Remove terminal punctuation, including a paired surrounding quote.

    If a sentence ends in a single/double quote, remove the closing quote and
    any immediately preceding terminal mark. When a plausible matching opening
    quote exists, remove it as well. Apostrophes inside words are never treated
    as opening quotes.
    """
    stripped = text.rstrip()
    trailing_whitespace = text[len(stripped):]
    if not stripped:
        return None

    closing_quote = stripped[-1]
    opening_quote = _CLOSING_QUOTE_TO_OPENING.get(closing_quote)
    if opening_quote is not None:
        body = stripped[:-1]
        body = re.sub(r"[.!?;:]+$", "", body)
        opening_positions = [
            index
            for index, char in enumerate(body)
            if char == opening_quote
            and (index == 0 or not body[index - 1].isalnum())
            and index + 1 < len(body)
            and not body[index + 1].isspace()
        ]
        if opening_positions:
            opening_index = opening_positions[-1]
            body = body[:opening_index] + body[opening_index + 1:]
        return body + trailing_whitespace

    terminal = _TERMINAL_PUNCTUATION_RE.search(text)
    if terminal:
        return text[:terminal.start()] + text[terminal.end():]
    return None


def _repeatable_punctuation_matches(text: str) -> list[re.Match[str]]:
    """Return punctuation candidates outside existing URL spans."""
    url_spans = [match.span() for match in _URL_RE.finditer(text)]
    return [
        match for match in _REPEATABLE_PUNCTUATION_RE.finditer(text)
        if not any(start <= match.start() < end for start, end in url_spans)
    ]


def _standalone_hashtag_matches(text: str) -> list[re.Match[str]]:
    """Return complete hashtag tokens outside URLs."""
    url_spans = [match.span() for match in _URL_RE.finditer(text)]
    return [
        match for match in _HASHTAG_RE.finditer(text)
        if not any(start <= match.start() < end for start, end in url_spans)
    ]


def _leet_candidate_indices(text: str) -> list[int]:
    """Eligible letters in ordinary words, excluding mentions and URLs."""
    protected_spans = [
        match.span()
        for pattern in (_USER_MENTION_RE, _URL_RE, _HASHTAG_RE)
        for match in pattern.finditer(text)
    ]
    candidates: list[int] = []
    for word in re.finditer(r"[A-Za-z]{3,}", text):
        if any(start < word.end() and word.start() < end for start, end in protected_spans):
            continue
        candidates.extend(
            index for index in range(word.start(), word.end())
            if text[index].casefold() in _LEET_MAP
        )
    return candidates


def _protected_spans(text: str) -> list[tuple[int, int]]:
    """Spans whose surface form must never be modified."""
    return [
        match.span()
        for pattern in (_USER_MENTION_RE, _URL_RE, _HASHTAG_RE)
        for match in pattern.finditer(text)
    ]


def _overlaps_any(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(protected_start < end and start < protected_end
               for protected_start, protected_end in spans)


def _abbreviation_candidates(text: str) -> list[tuple[int, int, str]]:
    """Supported social-media abbreviations outside mentions and URLs."""
    protected_spans = _protected_spans(text)
    occupied_spans: list[tuple[int, int]] = []
    candidates: list[tuple[int, int, str]] = []
    for pattern, replacement in _ABBREVIATIONS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if _overlaps_any(start, end, protected_spans):
                continue
            if _overlaps_any(start, end, occupied_spans):
                continue
            occupied_spans.append((start, end))
            candidates.append((start, end, replacement))
    return candidates


def _typo_candidates(text: str) -> list[int]:
    """Readable adjacent-letter swaps in ordinary, non-critical words."""
    protected_spans = _protected_spans(text)
    candidates: list[int] = []
    for word in re.finditer(r"[A-Za-z]{5,}", text):
        if _overlaps_any(word.start(), word.end(), protected_spans):
            continue
        if word.group().casefold() in _TYPO_PROTECTED_WORDS:
            continue
        # Keep the first character stable for readability and avoid swaps of
        # identical letters, which would not actually perturb the text.
        candidates.extend(
            word.start() + offset
            for offset in range(1, len(word.group()) - 1)
            if word.group()[offset] != word.group()[offset + 1]
        )
    return candidates
