"""Tests for the clause tree, built from the nested_clauses_pdf fixture."""

from pathlib import Path

import pytest

from conftest import EXPECTED_OUTLINE
from lexguard.chunking.models import SectionKind, SectionNode
from lexguard.chunking.sections import (
    SectionConfig,
    TreeQuality,
    apply_heading_fallback,
    breadcrumbs,
    build_section_tree,
    find_definitions,
    split_title,
    tree_quality,
)
from lexguard.ingestion.schema import (
    BBox,
    Block,
    BlockType,
    Document,
    DocumentMetadata,
    ExtractionMethod,
    Page,
)
from lexguard.ingestion.service import IngestionService


@pytest.fixture(scope="module")
def nested_document(nested_clauses_pdf: Path) -> Document:
    return IngestionService().ingest_path(nested_clauses_pdf)


def descendants(node: SectionNode) -> list[SectionNode]:
    """Every node below ``node`` in document order."""
    return [found for child in node.children for found in (child, *descendants(child))]


def by_path(root: SectionNode) -> dict[str, SectionNode]:
    nodes = descendants(root)
    found = {node.path: node for node in nodes}
    assert len(found) == len(nodes), "two nodes share a path"
    return found


def make_document(*blocks: str | Block) -> Document:
    """A one-page document with one block per argument, b0, b1, ..."""
    built = [
        Block(
            block_id=f"b{index}",
            page_number=1,
            text=item,
            bbox=BBox(x0=72, y0=72, x1=540, y1=90),
            reading_order=index,
            method=ExtractionMethod.NATIVE,
        )
        if isinstance(item, str)
        else item.model_copy(update={"block_id": f"b{index}", "reading_order": index})
        for index, item in enumerate(blocks)
    ]
    page = Page(page_number=1, width=612, height=792, method=ExtractionMethod.NATIVE, blocks=built)
    metadata = DocumentMetadata(
        source_uri="test", sha256="0" * 64, file_size_bytes=0, page_count=1, parser_version="0"
    )
    return Document(doc_id="doc_0123456789abcdef", metadata=metadata, pages=[page])


def paths(*texts: str) -> list[str]:
    return [node.path for node in descendants(build_section_tree(make_document(*texts)))]


@pytest.mark.parametrize(
    ("text", "title", "body"),
    [
        (
            "Termination for Convenience. Either party may end it.",
            "Termination for Convenience",
            "Either party may end it.",
        ),
        ("GOVERNING LAW: This Agreement is", "GOVERNING LAW", "This Agreement is"),
        ("Fees: the monthly fees", "Fees", "the monthly fees"),
        ("IP Rights. Provider owns", "IP Rights", "Provider owns"),
        ("Fees & Taxes (Monthly). Customer pays", "Fees & Taxes (Monthly)", "Customer pays"),
        ("Definitions", "Definitions", ""),
        ("Definitions.", "Definitions", ""),
    ],
)
def test_split_title(text: str, title: str, body: str) -> None:
    assert split_title(text) == (title, body)


@pytest.mark.parametrize(
    "text",
    [
        "The Customer shall pay all fees.",
        "the other party becomes insolvent; or",
        "Uptime of 99.9% applies each month.",
        "Acme Inc. shall pay.",
        "",
        " . ",
    ],
)
def test_split_title_without_title_keeps_all_text(text: str) -> None:
    assert split_title(text) == (None, text)


def test_split_title_word_limit_is_inclusive() -> None:
    config = SectionConfig(max_title_words=2)
    assert split_title("Service Credits. Customer", config) == ("Service Credits", "Customer")
    assert split_title("Service Credit Terms. Customer", config)[0] is None


def test_tree_matches_expected_outline(nested_document: Document) -> None:
    root = build_section_tree(nested_document)
    assert [(node.path, node.title) for node in descendants(root)] == EXPECTED_OUTLINE


def test_levels_kinds_and_ids(nested_document: Document) -> None:
    root = build_section_tree(nested_document)
    nodes = by_path(root)
    assert (root.kind, root.level) == (SectionKind.ROOT, 0)
    assert [nodes[p].level for p in ("3", "3.2", "3.2(b)", "3.2(b)(ii)")] == [1, 2, 3, 4]
    assert nodes["1"].kind is SectionKind.DEFINITIONS
    assert nodes["Exhibit A"].kind is SectionKind.EXHIBIT
    prefix = nested_document.doc_id[:12]
    expected_ids = [f"{prefix}-s{i}" for i in range(len(nodes) + 1)]
    assert [node.node_id for node in (root, *descendants(root))] == expected_ids


def test_cross_reference_does_not_start_a_section(nested_document: Document) -> None:
    texts = {block.block_id: block.text for block in nested_document.iter_blocks()}
    term = by_path(build_section_tree(nested_document))["2"]
    assert any("as set forth in Section 3.2" in texts[block_id] for block_id in term.block_ids)


def test_exhibit_restarts_numbering(nested_document: Document) -> None:
    root = build_section_tree(nested_document)
    exhibit = by_path(root)["Exhibit A"]
    assert exhibit in root.children
    assert [child.path for child in exhibit.children] == ["Exhibit A > 1", "Exhibit A > 2"]


def test_clause_crossing_page_break_is_one_node(nested_document: Document) -> None:
    pages = {block.block_id: block.page_number for block in nested_document.iter_blocks()}
    clause = by_path(build_section_tree(nested_document))["3.2(b)"]
    assert [pages[block_id] for block_id in clause.block_ids] == [1, 2]


def test_every_body_block_belongs_to_exactly_one_node(nested_document: Document) -> None:
    root = build_section_tree(nested_document)
    owned = [block_id for node in (root, *descendants(root)) for block_id in node.block_ids]
    assert owned == [block.block_id for block in nested_document.iter_blocks()]


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        # A sibling closes the one before it, and a number closes every letter.
        (["1. A", "(a) x", "(b) x", "2. B"], ["1", "1(a)", "1(b)", "2"]),
        # Three letter levels, then back out to the first.
        (
            ["1. A", "(a) x", "(i) x", "(A) x", "(1) x", "(ii) x", "(b) x"],
            ["1", "1(a)", "1(a)(i)", "1(a)(i)(A)", "1(a)(i)(A)(1)", "1(a)(ii)", "1(b)"],
        ),
        # Ambiguous letters: numerals after (iv), letters after (h).
        (["3.1 A", "(iv) x", "(v) x", "(vi) x"], ["3.1", "3.1(iv)", "3.1(v)", "3.1(vi)"]),
        (["1. A", "(h) x", "(i) x", "(j) x"], ["1", "1(h)", "1(i)", "1(j)"]),
        # Missed markers leave a gap but not a wrong level.
        (["1. A", "(a) x", "(d) x"], ["1", "1(a)", "1(d)"]),
        (["2.1 A", "3.1 B"], ["2.1", "3.1"]),
        # Articles contain numbers; a lone number may restart in each article.
        (
            ["ARTICLE I", "1.1 A", "(a) x", "ARTICLE II", "2.1 B"],
            ["Article I", "1.1", "1.1(a)", "Article II", "2.1"],
        ),
        (
            ["I. Scope", "1. A", "II. Fees", "1. B"],
            ["I", "I > 1", "II", "II > 1"],
        ),
        (["Section 3. A", "3.1 B", "Section 4. C"], ["3", "3.1", "4"]),
        # Several markers at the start of one block.
        (["1. A", "(a)(i) x", "(ii) x"], ["1", "1(a)", "1(a)(i)", "1(a)(ii)"]),
        # A filing label on top is not an exhibit of the contract; a later one is.
        (
            ["EXHIBIT 99.3", "AGREEMENT", "1. A", 'Exhibit "B"', "(a) x"],
            ["Preamble", "1", "Exhibit B", "Exhibit B(a)"],
        ),
        (["just text"], ["Preamble"]),
        ([], []),
    ],
)
def test_nesting(texts: list[str], expected: list[str]) -> None:
    assert paths(*texts) == expected


def test_stacked_markers_give_the_block_to_the_innermost_node() -> None:
    nodes = by_path(build_section_tree(make_document("(a)(i) the fee")))
    assert (nodes["(a)"].block_ids, nodes["(a)(i)"].block_ids) == ([], ["b0"])


def test_bold_text_is_a_title() -> None:
    bold = make_document("1. Limitation of liability").pages[0].blocks[0]
    bold.is_bold = True
    root = build_section_tree(make_document(bold, "2. Limitation of liability"))
    assert [node.title for node in root.children] == ["Limitation of liability", None]


def test_tables_attach_to_the_open_clause() -> None:
    table = make_document("1. Service").pages[0].blocks[0]
    table.block_type = BlockType.TABLE
    parsed = table.model_copy(update={"table_id": "t1"})
    root = build_section_tree(make_document("2. Fees", parsed, table))
    [fees] = root.children
    assert (fees.table_ids, fees.block_ids) == (["t1"], ["b0", "b2"])


def definitions_in(*texts: str) -> dict[str, str]:
    document = make_document(*texts)
    blocks = {block.block_id: block for block in document.iter_blocks()}
    return find_definitions(build_section_tree(document), blocks)


def test_definitions_are_found(nested_document: Document) -> None:
    blocks = {block.block_id: block for block in nested_document.iter_blocks()}
    found = find_definitions(build_section_tree(nested_document), blocks)
    assert set(found) == {"Affiliate", "Effective Date", "Provider", "Customer"}
    assert blocks[found["Affiliate"]].text.startswith('"Affiliate" means')
    assert '(the "Effective Date")' in blocks[found["Effective Date"]].text


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("“Affiliate” means any entity", ["Affiliate"]),
        ('"Affiliate" shall mean any entity', ["Affiliate"]),
        ('"Affiliate" has the meaning set forth in Section 3', ["Affiliate"]),
        ('"Affiliate," means any entity', ["Affiliate"]),
        ('"Fee" or "Fees" means the amounts', ["Fee", "Fees"]),
        ('"Person", as used in this Agreement, means anyone', ["Person"]),
        ('"Affiliate" (or its plural) means any entity', ["Affiliate"]),
        ('Acme ("Provider") and Birch (the "Customer")', ["Provider", "Customer"]),
        ("(each a “Store” and collectively, the “Stores”)", ["Store", "Stores"]),
        ("leases (with all amendments (if any), the “Leases”)", ["Leases"]),
        ('(hereinafter referred to as the "Company")', ["Company"]),
        # Quoted text that defines nothing.
        ('The "Affiliate" shall pay by any means', []),
        ('(the word "or" is not exclusive)', []),
        ('marked "Confidential" by a party', []),
        ('Clauses "A" and "B" apply by other means', []),
        ("Affiliate means any entity", []),
    ],
)
def test_definition_patterns(text: str, terms: list[str]) -> None:
    assert list(definitions_in(text)) == terms


def test_definitions_section_wins_over_earlier_text() -> None:
    found = definitions_in(
        'Acme (the "Provider")',
        "1. Definitions",
        '1.1 "Provider" means Acme Cloud, Inc.',
        "2. Term",
        '"Provider" means someone else.',
    )
    assert found == {"Provider": "b2"}


def test_walk_is_in_document_order(nested_document: Document) -> None:
    root = build_section_tree(nested_document)
    assert root.walk() == [root, *descendants(root)]


def test_breadcrumbs(nested_document: Document) -> None:
    root = build_section_tree(nested_document)
    trails = breadcrumbs(root)
    nodes = by_path(root)

    termination = ["3 Termination", "3.2 Termination for Cause"]
    assert trails[nodes["3"].node_id] == ["3 Termination"]
    assert trails[nodes["3.2(a)"].node_id] == [*termination, "(a)"]
    assert trails[nodes["3.2(b)(ii)"].node_id] == [*termination, "(b)", "(ii)"]
    assert trails[nodes["Preamble"].node_id] == ["Preamble"]
    assert trails[nodes["Exhibit A > 1"].node_id] == [
        "EXHIBIT A Service Levels",
        "1 Availability",
    ]
    # One entry per node, and none for the root.
    assert list(trails) == [node.node_id for node in descendants(root)]


def test_breadcrumbs_of_an_empty_tree() -> None:
    assert breadcrumbs(build_section_tree(make_document())) == {}


def quality_of(document: Document, config: SectionConfig | None = None) -> TreeQuality:
    blocks = {block.block_id: block for block in document.iter_blocks()}
    return tree_quality(build_section_tree(document), blocks, config)


def test_tree_quality_of_a_good_tree(nested_document: Document) -> None:
    quality = quality_of(nested_document)
    assert (quality.max_depth, quality.node_count) == (4, 16)
    assert quality.numbered_coverage > 0.6
    assert (quality.sequence_gaps, quality.warnings) == ([], [])
    assert not quality.needs_fallback


def test_tree_quality_flags_missing_numbers(nested_document: Document) -> None:
    """Without its '2.' marker, clause 2 is swallowed by clause 1 and leaves a gap."""
    document = nested_document.model_copy(deep=True)  # The fixture is shared: do not edit it.
    [heading] = [block for block in document.iter_blocks() if block.text == "2. Term"]
    heading.text = "Term"
    quality = quality_of(document)
    assert quality.sequence_gaps == ["1 -> 3"]
    assert quality.needs_fallback


@pytest.mark.parametrize(
    ("texts", "gaps"),
    [
        (["1. A", "2. B", "4. C"], ["2 -> 4"]),
        (["1. A", "3. B", "5. C"], ["1 -> 3", "3 -> 5"]),
        (["1. A", "(a) x", "(c) x"], ["1(a) -> 1(c)"]),
        (["1. A", "1.2 B"], ["start -> 1.2"]),
        # Not gaps: a new style, an exhibit that is not the first, numbering inside it.
        (["1. A", "(a) x", "2. B", "Exhibit B", "1. C"], []),
    ],
)
def test_tree_quality_gaps(texts: list[str], gaps: list[str]) -> None:
    assert quality_of(make_document(*texts)).sequence_gaps == gaps


def test_tree_quality_coverage_ignores_unnumbered_text() -> None:
    document = make_document("x" * 30, "1. " + "y" * 7)  # 10 of 40 characters are numbered.
    quality = quality_of(document)
    assert quality.numbered_coverage == pytest.approx(0.25)
    assert quality.needs_fallback
    assert not quality_of(document, SectionConfig(min_numbered_coverage=0.2)).needs_fallback


def test_tree_quality_of_an_empty_document() -> None:
    quality = quality_of(make_document())
    assert quality.numbered_coverage == 0.0
    assert not quality.needs_fallback  # Nothing for a fallback to work with.


class FakeFallback:
    """Proposes a marker for each block whose text starts with a given key."""

    def __init__(self, proposals: dict[str, str], extra: dict[str, str] | None = None) -> None:
        self.proposals = proposals
        self.extra = extra or {}  # Raw answers, e.g. for a block that does not exist.
        self.asked: list[str] = []

    def propose_headings(self, blocks: list[Block]) -> dict[str, str]:
        self.asked = [block.text for block in blocks]
        found = {
            block.block_id: marker
            for block in blocks
            for start, marker in self.proposals.items()
            if block.text.startswith(start)
        }
        return found | self.extra


@pytest.mark.parametrize(
    ("lost", "text"), [("3.2", "Termination for Cause. Either party"), ("2.", "Term")]
)
def test_heading_fallback_restores_a_lost_marker(
    nested_document: Document, lost: str, text: str
) -> None:
    document = nested_document.model_copy(deep=True)  # The fixture is shared: do not edit it.
    [block] = [b for b in document.iter_blocks() if b.text.startswith(f"{lost} {text}")]
    block.text = without_marker = block.text.removeprefix(lost).strip()

    broken = build_section_tree(document)
    fallback = FakeFallback({}, extra={block.block_id: lost})
    fixed = apply_heading_fallback(document, broken, fallback)

    assert [(node.path, node.title) for node in descendants(broken)] != EXPECTED_OUTLINE
    assert [(node.path, node.title) for node in descendants(fixed)] == EXPECTED_OUTLINE
    # The contract's own words are unchanged and no block is lost.
    assert block.text == without_marker
    owned = [block_id for node in descendants(fixed) for block_id in node.block_ids]
    assert owned == [b.block_id for b in document.iter_blocks()]


@pytest.mark.parametrize("proposal", ["banana", "", "3.2 million", "2. An Invented Title"])
def test_heading_fallback_rejects_unparseable_markers(
    proposal: str, caplog: pytest.LogCaptureFixture
) -> None:
    document = make_document("1. A", "Fees are due")
    root = build_section_tree(document)
    assert apply_heading_fallback(document, root, FakeFallback({"Fees": proposal})) is root
    assert "rejected heading proposal" in caplog.text


def test_heading_fallback_ignores_blocks_it_was_not_asked_about() -> None:
    document = make_document("1. A", "Fees are due")
    root = build_section_tree(document)
    # b0 already has its own marker and b9 does not exist.
    fallback = FakeFallback({}, extra={"b0": "7.", "b9": "8."})
    assert apply_heading_fallback(document, root, fallback) is root


def test_heading_fallback_is_asked_only_about_unmarked_text() -> None:
    table = make_document("Service").pages[0].blocks[0]
    table.block_type = BlockType.TABLE
    document = make_document("Title", "1. A", "Fees", table, "IN WITNESS WHEREOF, signed")
    fallback = FakeFallback({})
    apply_heading_fallback(document, build_section_tree(document), fallback)
    assert fallback.asked == ["Title", "Fees"]


def test_heading_fallback_is_not_called_without_candidates() -> None:
    document = make_document("1. A")
    root = build_section_tree(document)
    fallback = FakeFallback({"1": "2."})
    assert apply_heading_fallback(document, root, fallback) is root
    assert fallback.asked == []


def test_heading_fallback_run_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    document = make_document("1. A", "Fees are due")
    apply_heading_fallback(document, build_section_tree(document), FakeFallback({"Fees": "2."}))
    assert "heading fallback ran on 1 blocks, 1 headings accepted" in caplog.text
