"""Recognise clause numbers at the start of a block: 'ARTICLE IV', '12.3', '(b)', '(iv)'.

The hard part is not the regexes, it is ambiguity:
    * '(i)' is the 9th letter after '(h)', but the first roman numeral after '(a)'s parent.
      Same for (v), (x), (l), (c), (d), (m). Decide from the previous sibling's style.
    * '12.' at the start of a block is a clause number; '12.' inside "pay within 12. days"
      is a typo. Only the block start counts.
    * "Section 3.2" at the start of a block is a heading; "as set forth in Section 3.2"
      anywhere else is a cross-reference, not a heading.
    * Numbers can be missing entirely: Word's automatic list numbering is sometimes not
      in the PDF text layer. ``sections.tree_quality`` detects that and flags it.
"""

from __future__ import annotations

import re

from lexguard.chunking.models import ClauseMarker, MarkerStyle

ROMAN_AMBIGUOUS = frozenset({"i", "v", "x", "l", "c", "d", "m"})

_ALPHA_STYLES = frozenset({MarkerStyle.ALPHA_LOWER, MarkerStyle.ALPHA_UPPER})
_ROMAN_STYLES = frozenset({MarkerStyle.ROMAN_LOWER, MarkerStyle.ROMAN_UPPER})

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_CANONICAL_ROMAN = re.compile(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
# No contract has a hundred roman sub-clauses, so '(cc)' is a doubled letter, not 200.
_MAX_ROMAN_CLAUSE = 99

# Up to 3 digits, then 1-2 digits per level: excludes years, dates and '1.000'.
_NUMBER = r"[1-9]\d{0,2}(?:\.\d{1,2})*"

_ARTICLE = re.compile(r"(?:ARTICLE|Article)\s+(?P<id>[IVXLCDM]+|[1-9]\d{0,2})(?!\w)")
_SECTION = re.compile(rf"(?:(?:SECTION|Section)\s+|§\s*)(?P<id>{_NUMBER})(?!\w|\.\d)")
# Single letter, doubled letter, roman or number, so 'SCHEDULE OF FEES' does not match.
_EXHIBIT = re.compile(
    r"(?P<word>EXHIBIT|SCHEDULE|ANNEX|APPENDIX|Exhibit|Schedule|Annex|Appendix)\s+"
    r"(?P<quote>[\"“])?"
    r"(?P<id>(?:[IVX]+|([A-Z])\4?|[1-9]\d{0,2})(?:[.-]\d{1,2})*)"
    r"(?(quote)[\"”])(?!\w|[.-]\d)"
)
# '1.' needs its dot (a bare '30' is just a number); '1.2' does not.
_DECIMAL = re.compile(
    r"(?P<id>[1-9]\d{0,2})\.(?!\d)"
    r"|(?P<multi>[1-9]\d{0,2}(?:\.\d{1,2})+)(?:\.(?!\d)|(?=[\s(:]|$))"
)
# Lower case only: '3.2 million' is an amount, '5.1 Month-to-Month Tenancy' is a heading.
_QUANTITY = re.compile(
    r"\s*(?:[%‰$€£¥₹]"
    r"|(?:(?:business|calendar|working)\s+)?(?:percent|per\s+cent|percentage|basis\s+points?|bps|hundred|thousand|million|billion"
    r"|trillion|times|dollars?|euros?|pounds?|cents?|seconds?|minutes?|hours?|days?|weeks?"
    r"|months?|years?|miles?|met(?:er|re)s?|feet|inch(?:es)?|acres?|square|kg|km|cm|mm"
    r"|[KMGT]B|USD|EUR|GBP|INR|CAD|AUD|JPY|CHF)\b)"
)
# Two digits at most: '(123) 456-7890' is a phone number.
_PAREN_NUMBER = re.compile(r"\(?(?P<id>[1-9]\d?)\)(?=[\s(A-Z\"“]|$)")
# The text after ')' may be glued on ('(a)Customer') but not in lower case ('(s)he').
_PAREN_LETTER = re.compile(r"\(?(?P<id>[a-z]+|[A-Z]+)\)(?=[\s(A-Z\"“]|$)")
# The space is required, so 'i.e.' is not a marker. Upper case is roman only: 'J. Smith'.
_DOTTED_LETTER = re.compile(r"(?P<id>[a-z]|[ivxl]{2,}|[IVX]|[IVXL]{2,})\.(?=\s|$)")

# Stripped between marker and text. '(' stays: in '12.3(b) ...' it opens the next marker.
_SEPARATORS = " \t\r\n\f\v\u00a0.,:;)-\u2013\u2014"

_CROSS_REFERENCE = re.compile(
    r"\b(?:in|to|under|of|with|by|per|see|from|notwithstanding)\s*[(\[]?\s*$", re.IGNORECASE
)


def roman_to_int(text: str) -> int | None:
    """Convert a roman numeral (either case) to an int; None if it is not a valid numeral.

    'iv' -> 4, 'XII' -> 12, 'iiii' -> None (not canonical), '' -> None.
    """
    upper = text.upper()
    if not text or text not in (upper, text.lower()) or not _CANONICAL_ROMAN.fullmatch(upper):
        return None
    values = [_ROMAN_VALUES[char] for char in upper]
    # A numeral smaller than its right neighbour is subtracted: IV = 5 - 1.
    following = [*values[1:], 0]
    return sum(-v if v < nxt else v for v, nxt in zip(values, following, strict=True))


def alpha_to_int(text: str) -> int | None:
    """'a' -> 1 ... 'z' -> 26, 'aa' -> 27 (some contracts continue (aa), (bb)). None otherwise."""
    if not re.fullmatch(r"([a-z])\1?|([A-Z])\2?", text):
        return None
    return ord(text[0].lower()) - ord("a") + 1 + 26 * (len(text) - 1)


def _letter_marker(raw: str, letters: str) -> ClauseMarker | None:
    """Build an alpha or roman marker; a single letter is always alpha here."""
    lower = letters.islower()
    roman = roman_to_int(letters) if len(letters) > 1 else None
    if roman is not None and roman <= _MAX_ROMAN_CLAUSE:
        style = MarkerStyle.ROMAN_LOWER if lower else MarkerStyle.ROMAN_UPPER
        return ClauseMarker(raw=raw, style=style, parts=(letters,), value=roman)
    alpha = alpha_to_int(letters)
    if alpha is None:
        return None
    style = MarkerStyle.ALPHA_LOWER if lower else MarkerStyle.ALPHA_UPPER
    return ClauseMarker(raw=raw, style=style, parts=(letters,), value=alpha)


def _exhibit_ordinal(word: str, part: str) -> int | None:
    """Ordinal of an exhibit id. Annexes and schedules count I, II; exhibits count H, I, J."""
    if part.isdigit():
        return int(part)
    if len(part) == 1 and word.lower() not in ("annex", "schedule"):
        return alpha_to_int(part)
    roman = roman_to_int(part) if set(part) <= set("IVX") else None
    return roman if roman is not None else alpha_to_int(part)


def _match_marker(text: str) -> tuple[ClauseMarker, int] | None:
    """Return the marker at the start of ``text`` and the offset where it ends."""
    if m := _ARTICLE.match(text):
        ident = m["id"]
        value = int(ident) if ident.isdigit() else roman_to_int(ident)
        if value is None:
            return None
        return (
            ClauseMarker(raw=m[0], style=MarkerStyle.ARTICLE, parts=(ident,), value=value),
            m.end(),
        )

    if m := _SECTION.match(text):
        parts = tuple(m["id"].split("."))
        return (
            ClauseMarker(
                raw=m[0], style=MarkerStyle.SECTION_WORD, parts=parts, value=int(parts[-1])
            ),
            m.end(),
        )

    if m := _EXHIBIT.match(text):
        parts = tuple(re.split(r"[.-]", m["id"]))
        value = _exhibit_ordinal(m["word"], parts[-1])
        if value is None:
            return None
        return (
            ClauseMarker(raw=m[0], style=MarkerStyle.EXHIBIT, parts=parts, value=value),
            m.end(),
        )

    if m := _DECIMAL.match(text):
        if m["multi"] and _QUANTITY.match(text, m.end()):
            return None
        parts = tuple((m["id"] or m["multi"]).split("."))
        return (
            ClauseMarker(raw=m[0], style=MarkerStyle.DECIMAL, parts=parts, value=int(parts[-1])),
            m.end(),
        )

    if m := _PAREN_NUMBER.match(text):
        if _QUANTITY.match(text, m.end()):
            return None  # A wrapped 'thirty / (30) days'.
        ident = m["id"]
        return (
            ClauseMarker(
                raw=m[0], style=MarkerStyle.PAREN_NUMBER, parts=(ident,), value=int(ident)
            ),
            m.end(),
        )

    if m := _PAREN_LETTER.match(text):
        marker = _letter_marker(m[0], m["id"])
        return (marker, m.end()) if marker else None

    if m := _DOTTED_LETTER.match(text):
        ident = m["id"]
        if ident in ("I", "V", "X"):
            # 'H.' is never a marker, so 'I.' has no letter reading left.
            return (
                ClauseMarker(
                    raw=m[0],
                    style=MarkerStyle.ROMAN_UPPER,
                    parts=(ident,),
                    value=roman_to_int(ident),
                ),
                m.end(),
            )
        marker = _letter_marker(m[0], ident)
        return (marker, m.end()) if marker else None

    return None


def parse_marker(text: str) -> tuple[ClauseMarker | None, str]:
    """Parse a clause marker at the very start of ``text``.

    Returns ``(marker, rest)`` where ``rest`` is the text after the marker with leading
    punctuation and spaces removed, or ``(None, text)`` when there is no marker.

    Recognise, in this order (longest match first):
        ARTICLE/Article + roman or arabic          -> ARTICLE
        Section/SECTION/§ + decimal number         -> SECTION_WORD
        EXHIBIT/Schedule/Annex/Appendix + id       -> EXHIBIT
        1.  1.2  1.2.3  (optionally with a trailing '.')  -> DECIMAL
        (1) 1)                                     -> PAREN_NUMBER
        (a) a) a.   (A) A)                         -> ALPHA_LOWER / ALPHA_UPPER
        (i) i)  (IV) IV.                           -> ROMAN_LOWER / ROMAN_UPPER
    Ambiguous letters (see ``ROMAN_AMBIGUOUS``) are returned as ALPHA here; the caller
    resolves them with ``resolve_ambiguous``, because only it knows the siblings.
    The exception is a dotted capital: 'I.' is ROMAN_UPPER at once, because 'A.' and 'H.'
    are not markers (they are usually initials, as in 'J. Smith').
    ``parts`` keep the document's spelling ('IV', '01') for citations; ``value`` is the number.
    A compound '12.3(b) ...' yields '12.3' and leaves '(b) ...' in ``rest`` to parse again.
    Guard against false positives: a number followed by a unit or currency ("12.5 %",
    "3.2 million") is not a marker; a year ("2026.") is not a marker.
    """
    stripped = text.lstrip()
    matched = _match_marker(stripped)
    if matched is None:
        return None, text
    marker, end = matched
    return marker, stripped[end:].lstrip(_SEPARATORS)


def resolve_ambiguous(
    marker: ClauseMarker,
    previous_sibling: ClauseMarker | None,
    parent: ClauseMarker | None,
) -> ClauseMarker:
    """Decide whether an ambiguous alpha marker like '(i)' is really a roman numeral.

    Rules:
        * Previous sibling is ALPHA and this letter comes next in sequence ('(h)' -> '(i)'):
          keep ALPHA.
        * Previous sibling is ROMAN and this numeral comes next ('(iv)' -> '(v)'): ROMAN.
        * No previous sibling and the letter is 'i': ROMAN whatever the parent, because a
          list starts at (i) but never at its ninth letter ('12.3' > '(i)').
        * No previous sibling and the parent is ALPHA (e.g. inside '(a)'): ROMAN, because
          contracts nest (a) > (i) > (A).
        * Otherwise keep ALPHA.
    The reverse case is also fixed: '(ii)' or '(xx)' parses as ROMAN, but directly after
    '(hh)' or '(ww)' it is a doubled letter.
    Return a new marker with the corrected style and ``value``.
    """
    letters = marker.parts[-1]
    lower = letters.islower()
    alpha_style = MarkerStyle.ALPHA_LOWER if lower else MarkerStyle.ALPHA_UPPER
    roman_style = MarkerStyle.ROMAN_LOWER if lower else MarkerStyle.ROMAN_UPPER

    if marker.style in _ROMAN_STYLES:
        as_alpha = marker.model_copy(update={"style": alpha_style, "value": alpha_to_int(letters)})
        follows_alpha = (
            len(letters) > 1
            and previous_sibling is not None
            and is_next_in_sequence(previous_sibling, as_alpha)
        )
        return as_alpha if follows_alpha else marker

    if marker.style not in _ALPHA_STYLES or letters.lower() not in ROMAN_AMBIGUOUS:
        return marker

    as_roman = marker.model_copy(update={"style": roman_style, "value": roman_to_int(letters)})
    if previous_sibling is not None:
        return as_roman if is_next_in_sequence(previous_sibling, as_roman) else marker
    if letters.lower() == "i" or (parent is not None and parent.style in _ALPHA_STYLES):
        return as_roman
    return marker


def _ordinals(marker: ClauseMarker) -> tuple[int | None, ...]:
    """Every part as a number, so '4.01' and '4.1' compare equal."""
    leading = (int(p) if p.isdigit() else alpha_to_int(p) for p in marker.parts[:-1])
    return (*leading, marker.value)


def is_next_in_sequence(previous: ClauseMarker, current: ClauseMarker) -> bool:
    """True when ``current`` directly follows ``previous`` at the same level.

    '(a)' -> '(b)', '(iv)' -> '(v)', '12.3' -> '12.4', '12.3' -> '13' (next top-level is
    also fine for the caller to handle). '12' -> '12.1' goes a level deeper, so it is False.
    Used to detect gaps that suggest a missed heading.
    """
    if previous.style is not current.style:
        return False
    if (
        current.style is MarkerStyle.EXHIBIT
        and previous.raw.split()[0].lower() != current.raw.split()[0].lower()
    ):
        return False  # 'Exhibit A' and 'Schedule B' are separate series.
    before, after = _ordinals(previous), _ordinals(current)
    depth = len(after)
    if depth > len(before) or before[: depth - 1] != after[:-1]:
        return False
    last_before, last_after = before[depth - 1], after[-1]
    return last_before is not None and last_after == last_before + 1


def is_cross_reference_context(text_before: str) -> bool:
    """True when the words just before a 'Section 3.2' mention make it a reference.

    e.g. text ending in "as set forth in", "pursuant to", "subject to", "under", "of",
    "in accordance with". Used only for markers that do not start a block.
    """
    return _CROSS_REFERENCE.search(text_before) is not None
