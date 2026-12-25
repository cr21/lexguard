"""Data models for the clause tree and chunks. Fields are the design; methods are yours.

A ``Chunk`` is the unit that gets embedded (Day 6), retrieved (Day 7), cited in answers
and shown to a lawyer. Everything a citation needs must be on the chunk itself: no
re-parsing to find where a sentence came from.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from lexguard.ingestion.schema import BBox


class MarkerStyle(StrEnum):
    """How a clause number is written."""

    ARTICLE = "article"  # "ARTICLE IV", "Article 4"
    SECTION_WORD = "section_word"  # "Section 12.3"
    DECIMAL = "decimal"  # "12.", "12.3", "12.3.1"
    PAREN_NUMBER = "paren_number"  # "(1)", "1)"; its own level, often below "(A)"
    ALPHA_LOWER = "alpha_lower"  # "(a)", "a)", "a."
    ALPHA_UPPER = "alpha_upper"  # "(A)"
    ROMAN_LOWER = "roman_lower"  # "(i)", "(iv)"
    ROMAN_UPPER = "roman_upper"  # "(IV)", "IV."
    EXHIBIT = "exhibit"  # "EXHIBIT A", "Schedule 2", "Annex I", "Appendix B"


class SectionKind(StrEnum):
    """What part of the contract a section node is."""

    ROOT = "root"
    PREAMBLE = "preamble"  # Title, parties, date: before the first numbered clause.
    RECITALS = "recitals"  # WHEREAS clauses.
    DEFINITIONS = "definitions"  # The definitions article or section.
    CLAUSE = "clause"  # Any numbered operative clause at any depth.
    SIGNATURES = "signatures"  # IN WITNESS WHEREOF and signature blocks.
    EXHIBIT = "exhibit"  # Exhibits, schedules, annexes; numbering restarts inside.


class ClauseMarker(BaseModel):
    """A parsed clause number at the start of a block, e.g. '12.3(b)' or '(iv)'."""

    model_config = ConfigDict(frozen=True)

    raw: str = Field(description="As written, e.g. 'Section 12.3' or '(iv)'.")
    style: MarkerStyle
    parts: tuple[str, ...] = Field(description="Normalised pieces, e.g. ('12', '3').")
    value: int | None = Field(default=None, description="Ordinal of the last part: (c) -> 3.")


class SectionNode(BaseModel):
    """One node of the clause tree."""

    node_id: str = Field(description="Stable id: '<doc_id[:12]>-s<index>'.")
    kind: SectionKind
    marker: ClauseMarker | None = None
    title: str | None = Field(default=None, description="e.g. 'Termination for Convenience'.")
    level: int = Field(ge=0, description="0 = root, 1 = article or top clause, ...")
    path: str = Field(default="", description="Citation path, e.g. '12.3(b)(ii)' or 'Exhibit A'.")
    block_ids: list[str] = Field(
        default_factory=list, description="Body blocks owned directly by this node, in order."
    )
    table_ids: list[str] = Field(default_factory=list)
    children: list[SectionNode] = Field(default_factory=list)

    def walk(self) -> list[SectionNode]:
        """Return this node and all descendants in document order (pre-order)."""
        nodes: list[SectionNode] = [self]
        for child in self.children:
            nodes.extend(child.walk())  # The child and everything inside it.
        return nodes


class ChunkType(StrEnum):
    """What a chunk holds. Retrieval and extraction treat these differently."""

    CLAUSE = "clause"
    DEFINITION = "definition"  # One defined term and its meaning.
    TABLE = "table"
    PREAMBLE = "preamble"
    RECITALS = "recitals"
    SIGNATURES = "signatures"
    EXHIBIT = "exhibit"


class CitationSpan(BaseModel):
    """A region of one page that a chunk's text came from."""

    model_config = ConfigDict(frozen=True)

    page_number: int = Field(ge=1)
    bbox: BBox


class Chunk(BaseModel):
    """A retrievable, citable piece of a contract."""

    chunk_id: str = Field(description="Stable: '<doc_id>-c<ordinal>' plus a short text hash.")
    doc_id: str
    ordinal: int = Field(ge=0, description="Position in the document, 0-based.")
    chunk_type: ChunkType
    section_path: str = Field(description="e.g. '12.3(b)', 'Exhibit A', 'Preamble'.")
    section_titles: list[str] = Field(
        default_factory=list,
        description="Breadcrumb, e.g. ['Article 12 Termination', '12.3 For Convenience'].",
    )
    text: str = Field(description="The clause text only; what a lawyer would quote.")
    contextual_text: str = Field(
        description="Breadcrumb header + text. This is what gets embedded on Day 6."
    )
    token_count: int = Field(ge=0, description="Tokens in contextual_text.")
    citations: list[CitationSpan] = Field(
        min_length=1, description="At least one; a clause crossing a page break has two."
    )
    block_ids: list[str] = Field(default_factory=list)
    table_id: str | None = None
    defined_term: str | None = Field(default=None, description="For DEFINITION chunks.")
    parent_chunk_id: str | None = Field(
        default=None, description="Set when a long clause was split; points at the first part."
    )
    part: int = Field(default=0, ge=0, description="0 for unsplit chunks; 1, 2... for parts.")
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    extraction_methods: list[str] = Field(
        default_factory=list,
        description="Methods of the pages it came from, e.g. ['native', 'ocr'] (for trust).",
    )
