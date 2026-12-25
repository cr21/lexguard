"""Build the clause tree of a contract from its blocks in reading order.

Algorithm (a stack, like parsing nested brackets):
    1. Walk body blocks in reading order (skip HEADER/FOOTER; TABLE blocks attach to the
       current node by table_id).
    2. If a block starts with a clause marker, decide its level from the marker style and
       the styles already open on the stack: pop until the top is a valid parent, then
       push a new node. Styles nest in the order this document first used them, which
       is why the level comes from the stack and not from a fixed table.
    3. Otherwise the block belongs to the node on top of the stack.
    4. Special regions: everything before the first marker is PREAMBLE (or RECITALS when
       it starts with WHEREAS); "IN WITNESS WHEREOF" starts SIGNATURES; an EXHIBIT marker
       resets the stack under a new top-level EXHIBIT node (numbering restarts there).

When the tree looks wrong (see ``tree_quality``), the service can call a
``HeadingFallback`` (an LLM, implemented on Day 4) to propose headings. Today it is only
an interface.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import count, pairwise
from typing import Protocol

from lexguard.chunking.models import ClauseMarker, MarkerStyle, SectionKind, SectionNode
from lexguard.chunking.numbering import is_next_in_sequence, parse_marker, resolve_ambiguous
from lexguard.ingestion.schema import Block, BlockType, Document

logger = logging.getLogger(__name__)

# A period or colon ends a title only before a space or the end, so '99.9%' is not split.
_TITLE_END = re.compile(r"([.:])(?=\s|$)")
_WORD = re.compile(r"[^\W\d_][\w'\u2019-]*")
# Usually lower case even in a Title Case heading: 'Termination for Convenience'.
_JOINING_WORDS = frozenset(
    {"a", "an", "and", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
)
_MIN_CAPITALISED_SHARE = 0.8  # "Mostly" Title Case; ALL CAPS passes too.

_WHEREAS = re.compile(r"WHEREAS\b", re.IGNORECASE)
_IN_WITNESS = re.compile(r"IN\s+WITNESS\s+WHEREOF\b", re.IGNORECASE)

_NUMBER_STYLES = frozenset({MarkerStyle.DECIMAL, MarkerStyle.SECTION_WORD})

# A term in straight or curly double quotes, with no space just inside the quotes: that
# stops the text BETWEEN two quoted terms from looking like a term itself.
_QUOTED = r"[\"“](?P<{name}>[^\s\"“”](?:[^\"“”]{{0,98}}[^\s\"“”])?)[\"”]"
_QUOTED_TERM = re.compile(_QUOTED.format(name="term"))

# '"Affiliate" means', '"Fee" or "Fees" shall mean', '"Person", as used here, has the meaning'.
_FORMAL_DEFINITION = re.compile(
    r"(?P<terms>[\"“][^\"“”]+[\"”](?:\s*(?:,|and|or|,\s*and|,\s*or)\s*[\"“][^\"“”]+[\"”])*)"
    r"(?:\s*,[^,.;\"“”]{1,80},|\s*\([^()\"“”]{1,80}\))?"  # A short aside before the verb.
    r"\s*(?:shall\s+|will\s+)?(?:means?|(?:has|have)\s+the\s+(?:same\s+)?meanings?)\b",
    re.IGNORECASE,
)

# Text in brackets; one nested pair is allowed: '(with all amendments (if any), the "Leases")'.
_BRACKETS = re.compile(r"\((?:[^()]|\([^()]*\))*\)")
# The only words allowed right before an inline term: '(each a "Store" and collectively, the
# "Stores")'. So '(the word "or" is not exclusive)' does not define "or".
_INLINE_LEAD_IN = re.compile(
    r"(?:^|[(,;\"”])\s*(?:(?:the|this|a|an|each|any|all|such|and|or|as|together|collectively"
    r"|individually|respectively|hereinafter|hereafter|herein|referred|to|called|defined)\s+)*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class SectionConfig:
    """Tunable settings for tree building."""

    max_title_words: int = 12  # A heading's title after the marker is short.
    min_numbered_coverage: float = 0.6  # Below this share of body text in numbered nodes, flag it.
    definitions_titles: tuple[str, ...] = ("definitions", "defined terms", "interpretation")


@dataclass(slots=True)
class TreeQuality:
    """How trustworthy a clause tree is. Logged per document; low scores trigger fallback."""

    numbered_coverage: float  # Share of body characters inside numbered clause nodes.
    max_depth: int
    node_count: int
    sequence_gaps: list[str] = field(default_factory=list)  # e.g. ['12.3 -> 12.5'].
    warnings: list[str] = field(default_factory=list)

    @property
    def needs_fallback(self) -> bool:
        """True when coverage is low or gaps suggest missed headings."""
        return len(self.warnings) > 0


class HeadingFallback(Protocol):
    """Something that can propose clause headings when the rules fail. Day 4: an LLM."""

    def propose_headings(self, blocks: list[Block]) -> dict[str, str]:
        """Return {block_id: marker_text} for blocks that start a clause, e.g. {'b17': '4.2'}."""
        ...


def split_title(
    text_after_marker: str, config: SectionConfig | None = None
) -> tuple[str | None, str]:
    """Split 'Termination for Convenience. Either party may...' into a title and body.

    A title is the text up to the first period or colon when it is short (at most
    ``max_title_words``) and mostly Title Case or ALL CAPS. Otherwise there is no title and
    the whole text is body. When the text alone is ambiguous, the caller can also use
    ``Block.is_bold``: a bold first line is strong evidence of a title.
    """
    if config is None:
        config = SectionConfig()

    # The delimiter is captured, so a match gives [title, delimiter, body].
    parts = _TITLE_END.split(text_after_marker, maxsplit=1)
    # Without a delimiter the whole text may be the title ('Definitions').
    candidate, delimiter, body = parts if len(parts) == 3 else (text_after_marker, "", "")
    candidate = candidate.strip()
    body = body.lstrip(".: \t\n")

    words = [word for word in _WORD.findall(candidate) if word not in _JOINING_WORDS]
    if not words or len(candidate.split()) > config.max_title_words:
        return None, text_after_marker
    if sum(word[0].isupper() for word in words) / len(words) < _MIN_CAPITALISED_SHARE:
        return None, text_after_marker
    if delimiter == "." and body[:1].islower():
        return None, text_after_marker  # An abbreviation: 'Acme Inc. shall pay'.
    return candidate, body


# --- Building the tree ---------------------------------------------------------------------
#
# The stack holds the nodes that are still "open", outermost first. While reading 3.2(b)(i):
#
#     stack = [ROOT, 3, 3.2, (b), (i)]
#
# The last node is where new text goes. A new marker first closes (pops) every node that
# cannot contain it, then becomes a child of whatever is left on top. So the only hard
# question is "how far do I pop?", which is what the ``_close_for_...`` helpers answer.


def _is_article(marker: ClauseMarker) -> bool:
    """True for the outermost numbering: 'ARTICLE IV', or 'IV.' used as a heading."""
    return marker.style is MarkerStyle.ARTICLE or (
        marker.style is MarkerStyle.ROMAN_UPPER and marker.raw.endswith(".")
    )


def _region_depth(stack: list[SectionNode]) -> int:
    """Stack index of the node where numbering starts: the open exhibit, or ROOT (0)."""
    for depth, node in enumerate(stack):
        if node.kind is SectionKind.EXHIBIT:
            return depth
    return 0


def _close_for_number(stack: list[SectionNode], marker: ClauseMarker) -> None:
    """Pop until the top can contain a number: '3.2' goes inside '3', '4' inside nothing."""
    region = _region_depth(stack)
    while len(stack) - 1 > region:
        top = stack[-1].marker
        if top is not None:
            if _is_article(top):
                return  # Articles contain numbers, whatever the number is.
            size = len(top.parts)
            is_prefix = size < len(marker.parts) and marker.parts[:size] == top.parts
            if top.style in _NUMBER_STYLES and is_prefix:
                return  # ('3',) is the start of ('3', '2').
        stack.pop()


def _close_for_letter(stack: list[SectionNode], marker: ClauseMarker) -> ClauseMarker:
    """Pop until the top can contain a letter, roman or bracketed number.

    Returns the marker with its final style, because '(i)' is only known to be a letter or
    a numeral once we know which open node it follows.
    """
    # Innermost first. Headings are skipped: a letter never continues a heading's series.
    siblings = [
        (depth, node.marker)
        for depth, node in reversed(list(enumerate(stack)))
        if depth > _region_depth(stack)
        and node.marker is not None
        and node.marker.style not in _NUMBER_STYLES
        and not _is_article(node.marker)
    ]

    # Case 1: it directly follows an open node: '(a)' -> '(b)', or '(ii)' -> back to '(b)'.
    for depth, previous in siblings:
        resolved = resolve_ambiguous(marker, previous, stack[depth - 1].marker)
        if is_next_in_sequence(previous, resolved):
            del stack[depth:]  # Close the sibling and everything inside it.
            return resolved

    # No sibling to compare with. The parent is deliberately not passed: after '(a)', a '(d)'
    # is a letter whose neighbours were missed, not the roman numeral 500.
    resolved = resolve_ambiguous(marker, None, None)

    # Case 2: the style is open but a number was skipped: '(a)' -> '(c)'. Still a sibling;
    # ``tree_quality`` reports the gap.
    for depth, previous in siblings:
        if previous.style is resolved.style:
            del stack[depth:]
            return resolved

    # Case 3: a style that is not open starts a list one level deeper: '(b)' -> '(i)'.
    return resolved


def _citation_path(marker: ClauseMarker, parent: SectionNode, region: SectionNode) -> str:
    """How a lawyer would cite the clause: '3.2(b)(ii)', 'Article IV', 'Exhibit A > 1'."""
    if marker.style is MarkerStyle.EXHIBIT:
        word, identifier = marker.raw.split(maxsplit=1)
        identifier = identifier.strip('"\u201c\u201d')  # 'Exhibit "B"' is cited as Exhibit B.
        return f"{word.capitalize()} {identifier}"

    number = ".".join(marker.parts)
    if marker.style is MarkerStyle.ARTICLE:
        number = f"Article {number}"
    elif marker.style not in _NUMBER_STYLES and not _is_article(marker):
        return f"{parent.path}({number})"  # Letters only make sense after their parent.

    # '3.2' already names its parent, but a lone '1' may restart in every article.
    prefix = parent.path if len(marker.parts) == 1 else region.path
    return f"{prefix} > {number}" if prefix else number


def _clause_title(rest: str, block: Block, config: SectionConfig) -> str | None:
    """The title after a marker, using bold as evidence when the wording is not enough."""
    title, _ = split_title(rest, config)
    if title is None and block.is_bold and 0 < len(rest.split()) <= config.max_title_words:
        return rest.strip()  # e.g. a bold 'Limitation of liability'.
    return title


def _clause_kind(marker: ClauseMarker, title: str | None, config: SectionConfig) -> SectionKind:
    """Most markers are clauses; some titles and exhibits are special."""
    if marker.style is MarkerStyle.EXHIBIT:
        return SectionKind.EXHIBIT
    name = (title or "").strip(" .:").lower()
    if name in config.definitions_titles:
        return SectionKind.DEFINITIONS
    return SectionKind.RECITALS if name == "recitals" else SectionKind.CLAUSE


def build_section_tree(document: Document, config: SectionConfig | None = None) -> SectionNode:
    """Build the clause tree for a whole document (algorithm in the module docstring).

    Each node's ``path`` is its citation path ('12.3(b)(ii)', 'Exhibit A', 'Preamble').
    Each body block belongs to exactly one node; each table to the node it falls inside.
    Node ids are stable for the same input (use a counter in document order).
    """
    return _build_tree(document, config or SectionConfig(), proposed={})


def _build_tree(
    document: Document, config: SectionConfig, proposed: Mapping[str, ClauseMarker]
) -> SectionNode:
    """Build the tree. ``proposed`` gives {block_id: marker} for blocks whose own text has no
    marker because it was lost; the text itself is never changed."""
    ids = (f"{document.doc_id[:12]}-s{index}" for index in count())
    root = SectionNode(node_id=next(ids), kind=SectionKind.ROOT, level=0)
    stack = [root]  # ROOT is never popped, so stack[-1] always exists.

    def open_node(
        kind: SectionKind, path: str, marker: ClauseMarker | None = None, title: str | None = None
    ) -> None:
        """Add a node under the top of the stack and make it the new top."""
        parent = stack[-1]
        node = SectionNode(
            node_id=next(ids),
            kind=kind,
            marker=marker,
            title=title,
            level=parent.level + 1,
            path=path,
        )
        parent.children.append(node)
        stack.append(node)

    seen_clause = False  # Until the first marker we are in the preamble or the recitals.

    # iter_blocks() is already in reading order, without page headers and footers.
    for block in document.iter_blocks():
        # 1. Tables never start a clause: attach them to the clause we are in.
        if block.block_type is BlockType.TABLE or block.table_id is not None:
            if len(stack) == 1:
                open_node(SectionKind.PREAMBLE, "Preamble")
            if block.table_id is None:
                stack[-1].block_ids.append(block.block_id)  # Not parsed: keep it as text.
            elif block.table_id not in stack[-1].table_ids:
                stack[-1].table_ids.append(block.table_id)
            continue

        text = block.text.strip()

        # 2. Signatures close every open clause.
        if _IN_WITNESS.match(text):
            del stack[1:]
            open_node(SectionKind.SIGNATURES, "Signatures")
            stack[-1].block_ids.append(block.block_id)
            continue

        marker, rest = parse_marker(text)
        if marker is None and block.block_id in proposed:
            marker = proposed[block.block_id]  # ``rest`` is already the whole text.

        # 'EXHIBIT 99.3' above the title is a filing label for the whole document, not an
        # exhibit of this contract: exhibits come after the clauses.
        if marker is not None and marker.style is MarkerStyle.EXHIBIT and not seen_clause:
            marker = None

        # 3. No marker: the text belongs to the clause we are in.
        if marker is None:
            if not seen_clause and _WHEREAS.match(text):
                if all(node.kind is not SectionKind.RECITALS for node in stack):
                    del stack[1:]  # Close the preamble.
                    open_node(SectionKind.RECITALS, "Recitals")
            elif len(stack) == 1:
                open_node(SectionKind.PREAMBLE, "Preamble")
            stack[-1].block_ids.append(block.block_id)
            continue

        # 4. A marker: close what cannot contain it, then open its node. The loop handles
        # stacked markers: '(a)(i) the fee' opens '(a)' and, inside it, '(i)'.
        while marker is not None:
            if marker.style is MarkerStyle.EXHIBIT:
                del stack[1:]  # Numbering restarts inside an exhibit.
            elif _is_article(marker):
                del stack[_region_depth(stack) + 1 :]
            elif marker.style in _NUMBER_STYLES:
                _close_for_number(stack, marker)
            else:
                marker = _close_for_letter(stack, marker)

            following, following_rest = parse_marker(rest) if rest.startswith("(") else (None, "")
            title = None if following else _clause_title(rest, block, config)
            open_node(
                _clause_kind(marker, title, config),
                _citation_path(marker, stack[-1], stack[_region_depth(stack)]),
                marker,
                title,
            )
            marker, rest = following, following_rest

        # The block goes to the innermost node only, so that no text is counted twice.
        seen_clause = True
        stack[-1].block_ids.append(block.block_id)

    return root


def _breadcrumb_label(node: SectionNode) -> str:
    """One breadcrumb entry: '3 Termination', '(b)', or 'Preamble' when there is no marker."""
    if node.marker is None:
        return node.path  # Preamble, Recitals and Signatures have no number or title.
    # '3.' is shown as '3'; split and join turn a line break inside the marker into a space.
    number = " ".join(node.marker.raw.split()).rstrip(".")
    return f"{number} {node.title}" if node.title else number


def breadcrumbs(root: SectionNode) -> dict[str, list[str]]:
    """Return {node_id: ['Article 12 Termination', '12.3 Termination for Convenience', ...]}.

    Each entry is marker + title for every ancestor below the root and the node itself.
    Chunks prepend this to their text so an embedded '(b) thirty (30) days' notice' still
    knows it is about termination. Nodes without a marker use their path ('Preamble').
    """
    trails: dict[str, list[str]] = {}

    def visit(node: SectionNode, parent_trail: list[str]) -> None:
        # A node's trail is its parent's trail plus itself. ``[*...]`` makes a new list, so
        # siblings never change each other's trail (``append`` would).
        trail = [*parent_trail, _breadcrumb_label(node)]
        trails[node.node_id] = trail
        for child in node.children:
            visit(child, trail)

    # Start below the root: it is not a real clause, so it has no entry.
    for child in root.children:
        visit(child, [])
    return trails


def _defined_terms(text: str) -> list[str]:
    """Every term that ``text`` defines, formal definitions first."""
    found: list[str] = []

    # Formal: '"Fee" or "Fees" means ...' defines both terms.
    for definition in _FORMAL_DEFINITION.finditer(text):
        found += [quoted["term"] for quoted in _QUOTED_TERM.finditer(definition["terms"])]

    # Inline: '... (the "Effective Date")'. Check the words just before each quoted term.
    for brackets in _BRACKETS.finditer(text):
        inside = brackets[0]
        for quoted in _QUOTED_TERM.finditer(inside):
            if _INLINE_LEAD_IN.search(inside[: quoted.start()]):
                found.append(quoted["term"])

    # American style puts the comma inside the quotes: '"Affiliate," means'.
    return [" ".join(term.split()).rstrip(",.;:") for term in found]


def find_definitions(root: SectionNode, blocks_by_id: dict[str, Block]) -> dict[str, str]:
    """Return {defined_term: block_id} for definitions written like '"Affiliate" means ...'.

    Look in DEFINITIONS nodes first, then anywhere for the pattern: a quoted term (straight
    or curly quotes, often bold) followed by 'means', 'shall mean' or 'has the meaning'.
    Also catch inline definitions: '... (the "Effective Date")'.
    When a term is defined twice, the first one found wins.
    """
    nodes = root.walk()
    # Clauses inside a definitions section count too: '1.1 "Affiliate" means ...'.
    in_definitions = [
        inner for node in nodes if node.kind is SectionKind.DEFINITIONS for inner in node.walk()
    ]

    definitions: dict[str, str] = {}
    # The definitions section comes first in the list, so its entries win. Its nodes are
    # visited again with the rest, which is harmless: ``setdefault`` never overwrites.
    for node in [*in_definitions, *nodes]:
        for block_id in node.block_ids:
            for term in _defined_terms(blocks_by_id[block_id].text):
                definitions.setdefault(term, block_id)
    return definitions


def tree_quality(
    root: SectionNode, blocks_by_id: dict[str, Block], config: SectionConfig | None = None
) -> TreeQuality:
    """Score the tree: numbered coverage, depth, node count and numbering gaps.

    Gaps ('12.3' followed by '12.5') and low coverage are the signs that headings were
    missed, usually because list numbers were not in the text layer or OCR mangled them.
    """
    if not config:
        config = SectionConfig()
    all_nodes = root.walk()
    node_count = len(all_nodes)
    max_depth = max(all_nodes, key=lambda x: x.level).level
    sequence_gaps = []
    all_text_total = 0
    all_numbered_text_total = 0
    for node in all_nodes:
        for block_id in node.block_ids:
            text = blocks_by_id[block_id].text
            all_text_total += len(text)
            if node.marker and node.marker.style != MarkerStyle.EXHIBIT:
                all_numbered_text_total += len(text)
    coverage = all_numbered_text_total / all_text_total if all_text_total else 0.0
    all_nodes = root.walk()

    for node in all_nodes:
        filtered_children = []
        for child in node.children:
            if child.marker is None:
                continue
            else:
                filtered_children.append(child)
        if not filtered_children:
            continue
        first_marker = filtered_children[0].marker
        if first_marker and first_marker.style != MarkerStyle.EXHIBIT and first_marker.value != 1:
            sequence_gaps.append(f"start -> {filtered_children[0].path}")
        for prev, curr in pairwise(filtered_children):
            if not prev.marker or not curr.marker:
                continue
            if prev.marker.style != curr.marker.style:
                continue
            if not is_next_in_sequence(prev.marker, curr.marker):
                sequence_gaps.append(f"{prev.path} -> {curr.path}")

    warnings = []
    if len(sequence_gaps) > 0:
        warnings.append(f"{len(sequence_gaps)} numbering gaps")
    if all_text_total and coverage < config.min_numbered_coverage:
        warnings.append(f"coverage {coverage:.2f} is below {config.min_numbered_coverage}")

    return TreeQuality(
        numbered_coverage=coverage,
        max_depth=max_depth,
        node_count=node_count,
        sequence_gaps=sequence_gaps,
        warnings=warnings,
    )


def _may_hide_a_heading(block: Block) -> bool:
    """True for text without a marker of its own. Tables and signatures never start a clause."""
    if block.block_type is BlockType.TABLE or block.table_id is not None:
        return False
    text = block.text.strip()
    return bool(text) and not _IN_WITNESS.match(text) and parse_marker(text)[0] is None


def apply_heading_fallback(
    document: Document,
    root: SectionNode,
    fallback: HeadingFallback,
    config: SectionConfig | None = None,
) -> SectionNode:
    """Ask ``fallback`` for headings on the blocks without a marker and rebuild the tree.

    That includes unmarked blocks INSIDE numbered nodes: when '2.' is lost, clause 2 is
    swallowed by clause 1, so looking only outside numbered nodes would never find it.

    Only accept proposals whose marker parses with ``numbering.parse_marker``; never let
    the fallback invent text. Return the rebuilt tree, or ``root`` itself when nothing was
    accepted. The run and every rejected proposal are logged.
    """
    candidates = [block for block in document.iter_blocks() if _may_hide_a_heading(block)]
    if not candidates:
        return root  # Nothing to ask about, so save the (paid) call.

    offered = {block.block_id for block in candidates}
    accepted: dict[str, ClauseMarker] = {}
    for block_id, marker_text in fallback.propose_headings(candidates).items():
        marker, invented = parse_marker(marker_text)
        # Three checks on an answer we do not trust: it is about a block we asked about, it
        # is a real marker ('banana' is not), and it is ONLY a marker ('3.2 Fees' is not).
        if block_id in offered and marker is not None and not invented:
            accepted[block_id] = marker
        else:
            logger.warning(
                "%s: rejected heading proposal %r for block %s",
                document.doc_id,
                marker_text,
                block_id,
            )

    logger.info(
        "%s: heading fallback ran on %d blocks, %d headings accepted",
        document.doc_id,
        len(candidates),
        len(accepted),
    )
    if not accepted:
        return root
    return _build_tree(document, config or SectionConfig(), accepted)
