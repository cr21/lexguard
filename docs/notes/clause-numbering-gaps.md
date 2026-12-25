# Clause numbering: known gaps

Numbering that can appear in contracts and that `lexguard.chunking.numbering` does not
handle. "Result" is what the code does today. When a marker is missed, the block is treated
as body text, so its clause cannot be cited separately.

Checked against `parse_marker` and `resolve_ambiguous` on 2026-12-25.

## 1. Markers that are missed

`parse_marker` returns `(None, text)` for all of these.

| Pattern | Example | Note |
|---|---|---|
| Dotted capital letter | `A. Background` | Common in recitals. Skipped on purpose: it looks like initials (`J. Smith`). |
| Spelled-out article | `ARTICLE ONE TERM`, `Article First` | Needs a word-to-number table. |
| Section with a roman number | `SECTION I. Fees` | Only decimal numbers are accepted after "Section". |
| Other heading words | `Clause 4.1 Fees`, `Paragraph 3 Fees`, `Part II Fees`, `Sec. 4.1 Fees` | "Clause" is usual in UK and Indian contracts. |
| Other attachment words | `Attachment A`, `Annexure A`, `Addendum 1`, `Rider 1` | Numbering will not restart inside them. |
| Lower-case heading word | `section 3.2 Fees` | Skipped: usually running text. |
| Number without a dot | `1 Definitions` | Skipped: looks like a quantity (`30 days`). |
| Whole number + letter in brackets | `1(a) Fees` | `1.1(a) Fees` does work. |
| Inserted clause | `12A. Fees`, `12.3A Fees`, `(a-1) fee`, `Section 409A Compliance` | Common after amendments. |
| Square brackets | `[a] fee` | |
| Dot inside brackets | `(1.) Fees` | `1.) Fees` does work, as a decimal. |
| Hyphenated number | `1-1 Fees` | |
| Three-digit sub-number | `7.100 Fees` | Skipped: looks like an amount (`1.000`). |
| Bracketed number over 99 | `(100) fee` | Skipped: looks like a phone area code. |
| Mixed or tripled letters | `(ab) fee`, `(aaa) fee` | Only `(aa)`, `(bb)` ... `(zz)` continue after `(z)`. |
| Bullets | `• fee`, `- fee` | There is no number to cite. |
| Lower-case text glued to the marker | `(b)customer` | Skipped: looks like `(s)he`. |
| Opening quote or Markdown before the number | `“1. Fees`, `**1. Fees**` | Amendments often quote the replaced clause. |

## 2. Text wrongly read as a marker

| Pattern | Example | Result |
|---|---|---|
| Sentence starting with a reference | `Section 3.2 shall survive termination.` | Starts a new section 3.2. |
| Sentence starting with an exhibit | `Exhibit A to the Agreement is amended` | Starts a new Exhibit A. |
| Initials I, V or X | `V. Smith` | Roman 5. |
| Quantity with an unlisted unit | `2.5 units per order`, `(30) consecutive days` | Decimal 2.5 and bracketed 30. Only listed units are rejected. |
| Wrapped line starting with a list reference | `(i) and (ii) above` | Starts a clause (i). |

The reverse also happens: a real heading that starts with a lower-case unit word, such as
`5.1 days of leave`, is rejected as a quantity.

## 3. Markers read with the wrong meaning

| Pattern | Example | Result |
|---|---|---|
| Letter `c`, `d`, `l`, `m`, `v` or `x` first under a letter | `(c)` under `(a)` when an earlier sibling was missed | Roman, so `(c)` becomes 100. |
| Roman list with a missed item | `(iii)`, then `(v)` | `(v)` stays a letter with value 22, because it is not next in sequence. |
| `(i)` as a letter when `(h)` was missed and no sibling is known | `(i)` | Roman 1. |
| Annex or schedule lettered up to I | `Schedule H`, `Schedule I` | `Schedule I` is 1, so a false gap is reported. |
| Exhibit or appendix with roman numbers | `Exhibit I`, `Exhibit II` | `Exhibit I` is 9 and `Exhibit II` is 2, so a false gap is reported. |
| Number + letter after a dot | `1.a Fees` | Marker `1.`; the rest is `a Fees`, so the letter is lost. |
| Reserved range | `4.1 through 4.5 [Reserved]` | Only 4.1 is recorded, so a gap to 4.6 is reported. |
| Same level written in two styles | `Section 3.1`, then `3.2` | Never in sequence, because the styles differ. |

## 4. OCR and PDF text problems

| Problem | Example | Result |
|---|---|---|
| Letter read instead of a digit | `l. Definitions` (was `1.`) | Letter l, value 12. |
| Letter O instead of zero | `1O. Fees` | Missed. |
| Comma instead of a dot | `12,3 Fees` | Missed. |
| Extra spaces | `12 . 3 Fees`, `( a ) fee` | Missed. |
| Unusual Unicode characters | `１. Fees` (full-width), `ⅳ. Fees` (single character) | Missed. |
| Word's automatic numbering not in the text layer | `Definitions` (was `1. Definitions`) | Missed. `tree_quality` is meant to flag this; it is not implemented yet. |

## 5. Several markers in one block

`parse_marker` reads only the first marker of a block.

- **Stacked markers:** `(a)(i) the fee` gives `(a)`, with `(i) the fee` left in the rest.
  The caller must call `parse_marker` again.
- **Inline lists:** in `The Customer shall: (a) pay the fees; and (b) give notice.`, neither
  `(a)` nor `(b)` is found, because they are not at the start of the block.

## Suggested order

1. `A.` recitals, `Clause 4.1`, `ARTICLE ONE`, `1(a)` and `12A.`: likely to be common, and
   small changes.
2. Sentences starting with `Section 3.2 shall ...`: they create false sections. Checking for
   a verb after the number would catch most of them.
3. OCR repairs: do these before parsing, not inside the patterns.

This order is a judgement, not a measurement. Count the patterns in real contracts first.
