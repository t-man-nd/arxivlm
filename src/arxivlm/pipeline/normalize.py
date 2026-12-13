"""Metadata normalization utilities for DOIs, arXiv IDs, titles, hashes, JATS/HTML, and authors."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from collections.abc import Mapping, Sequence

from arxivlm.core.schemas import AuthorIn

_DOI_PREFIX_RE = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|urn:doi:|doi:)\s*",
    flags=re.IGNORECASE,
)
_ARXIV_PREFIX_RE = re.compile(
    r"^(?:https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/|arxiv:\s*)",
    flags=re.IGNORECASE,
)
_ARXIV_PDF_SUFFIX_RE = re.compile(r"\.pdf$", flags=re.IGNORECASE)
_ARXIV_VERSION_RE = re.compile(r"v\d+$", flags=re.IGNORECASE)
_JATS_ABSTRACT_HEADING_RE = re.compile(
    r"<(?:jats:)?title\b[^>]*>\s*abstract\s*:?\s*</(?:jats:)?title>",
    flags=re.IGNORECASE,
)
_BLOCK_TAG_RE = re.compile(
    r"</?(?:jats:)?(?:p|sec|title|div|br|li|tr|h[1-6])\b[^>]*>",
    flags=re.IGNORECASE,
)
_ANY_TAG_RE = re.compile(r"<[^>]+>")
_AUTHOR_SUFFIXES = frozenset({"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"})


def normalize_doi(raw: str | None) -> str | None:
    """Normalize a raw DOI string by stripping URL/scheme prefixes, trailing punctuation, and lowercasing."""
    if raw is None:
        return None
    cleaned = raw.strip().strip("<>").strip()
    if not cleaned:
        return None
    while True:
        updated = _DOI_PREFIX_RE.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = cleaned.rstrip(".,;: \t\r\n")
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1].rstrip(".,;: \t\r\n")
    cleaned = cleaned.strip().lower()
    return cleaned if cleaned else None


def strip_arxiv_version(raw: str | None) -> str | None:
    """Normalize an arXiv identifier by removing URL/scheme prefixes and trailing ``vN`` version suffixes."""
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    while True:
        updated = _ARXIV_PREFIX_RE.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = _ARXIV_PDF_SUFFIX_RE.sub("", cleaned).strip("/")
    cleaned = _ARXIV_VERSION_RE.sub("", cleaned).strip()
    return cleaned if cleaned else None


def normalize_title(title: str) -> str:
    """Normalize a paper title using NFKC, lowercasing, punctuation removal, and whitespace collapsing."""
    nfkc = unicodedata.normalize("NFKC", title).lower()
    chars = [ch if unicodedata.category(ch)[0] in {"L", "N", "M"} else " " for ch in nfkc]
    return " ".join("".join(chars).split())


def compute_title_hash(title: str) -> bytes:
    """Compute a 16-byte truncated SHA-256 digest of the normalized paper title."""
    norm = normalize_title(title)
    return hashlib.sha256(norm.encode("utf-8")).digest()[:16]


def compute_content_hash(title: str, abstract: str | None = None) -> bytes:
    """Compute a 16-byte truncated SHA-256 digest over normalized title and abstract content."""
    norm_title = normalize_title(title)
    if abstract is None:
        norm_abstract = ""
    else:
        norm_abstract = " ".join(unicodedata.normalize("NFKC", abstract).lower().split())
    payload = f"{norm_title}\n{norm_abstract}".encode()
    return hashlib.sha256(payload).digest()[:16]


def strip_jats_html(raw: str | None) -> str | None:
    """Remove JATS/HTML markup and leading Abstract headings, decode HTML entities, and collapse spaces."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    text = _JATS_ABSTRACT_HEADING_RE.sub(" ", text)
    text = _BLOCK_TAG_RE.sub(" ", text)
    text = _ANY_TAG_RE.sub("", text)
    text = html.unescape(text)
    collapsed = " ".join(text.split())
    return collapsed if collapsed else None


def rebuild_inverted_index_abstract(
    inverted_index: Mapping[str, Sequence[int]] | None,
) -> str | None:
    """Reconstruct a plain-text abstract from an OpenAlex ``abstract_inverted_index`` mapping."""
    if not inverted_index:
        return None
    pos_to_word: dict[int, str] = {}
    for token, positions in inverted_index.items():
        if not token or not positions:
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                pos_to_word[pos] = token
    if not pos_to_word:
        return None
    rebuilt = " ".join(pos_to_word[idx] for idx in sorted(pos_to_word)).strip()
    return rebuilt if rebuilt else None


def extract_first_author_surname(authors: Sequence[AuthorIn | str]) -> str:
    """Extract and normalize the first author's surname from ``Last, First`` or ``First Last`` formats."""
    if not authors:
        return ""
    first = authors[0]
    raw_name = first.name if isinstance(first, AuthorIn) else str(first)
    normalized_name = unicodedata.normalize("NFKC", raw_name).strip()
    if not normalized_name:
        return ""

    if "," in normalized_name:
        surname_candidate = normalized_name.split(",", 1)[0].strip()
    else:
        tokens = normalized_name.split()
        while len(tokens) > 1 and tokens[-1].lower() in _AUTHOR_SUFFIXES:
            tokens.pop()
        surname_candidate = tokens[-1] if tokens else ""

    cleaned = "".join(ch for ch in surname_candidate.lower() if unicodedata.category(ch)[0] in {"L", "N", "M"})
    return cleaned
