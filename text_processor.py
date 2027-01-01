
import re


_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*PAGE\s+NUMBER\s*:\s*\d+\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)

# Empty OCR metadata blocks (e.g. "[HANDWRITTEN CONTENT]\nNone")
_EMPTY_OCR_SECTION_RE = re.compile(
    r"(?:^|\n)[ \t]*\[(?:"
    r"PRINTED\s+TEXT|"
    r"TABLES\s*(?:&|AND)\s*DIAGRAMS|"
    r"HANDWRITTEN\s+CONTENT|"
    r"MATHEMATICAL\s+EXPRESSIONS|"
    r"DIAGRAMS?(?:\s*(?:/|&|AND)\s*(?:CHARTS?|FIGURES?))?"
    r")\][ \t]*:?[ \t]*(?:\n+[ \t]*|[ \t]+)(?:None\.?|N/?A|\[none\])[ \t]*(?=\n|$)",
    flags=re.IGNORECASE,
)

# Standalone OCR bracket labels without meaningful prose payload
_OCR_LABEL_LINE_RE = re.compile(
    r"^[ \t]*\[(?:PRINTED\s+TEXT|TABLES\s*(?:&|AND)\s*DIAGRAMS|HANDWRITTEN\s+CONTENT|MATHEMATICAL\s+EXPRESSIONS)\][ \t]*:?[ \t]*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
_OCR_INLINE_LABEL_RE = re.compile(
    r"^[ \t]*\[(?:PRINTED\s+TEXT|TABLES\s*(?:&|AND)\s*DIAGRAMS|HANDWRITTEN\s+CONTENT|MATHEMATICAL\s+EXPRESSIONS)\][ \t]*:?[ \t]+",
    flags=re.IGNORECASE | re.MULTILINE,
)

_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
_MD_HEADING_RE = re.compile(r"^[ \t]{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:Chapter|Section|Appendix|Part)\s+[A-Za-z0-9]+(?:[.\-]\d+)*\b(?:\s*[:.\-–]\s*.+|\s+[A-Z].*)?$",
    flags=re.IGNORECASE,
)
_NUMBERED_SUBHEADING_RE = re.compile(
    r"^\d+(?:\.\d+)+\.?\s+[A-Z][^\n]{1,90}$"
)
_SINGLE_NUM_HEADING_RE = re.compile(
    r"^\d{1,2}\.\s+[A-Z][A-Za-z0-9][^\n]{1,75}$"
)
_LIST_ITEM_RE = re.compile(
    r"^[ \t]{0,4}(?:[-*•▪◦‣–]\s+|\[\s*[xX ]?\s*\]\s+|\d{1,3}[.)]\s+|[A-Za-z][.)]\s+(?=\S))"
)
_PIPE_SEPARATOR_RE = re.compile(r"^[ \t]*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?[ \t]*$")
_ASCII_BORDER_RE = re.compile(r"^[ \t]*\+(?:-+\+)+[ \t]*$")
_MATH_DELIM_OPEN_RE = re.compile(
    r"^[ \t]*(?:\$\$|\\\[|\\begin\{(?:equation|align|gather|multline|cases|bmatrix|pmatrix|matrix)\*?\})"
)
_LATEX_OR_UNICODE_MATH_RE = re.compile(
    r"(?:\\(?:frac|sum|int|prod|sqrt|partial|nabla|lim|log|ln|exp|sin|cos|tan|theta|alpha|beta|gamma|delta|lambda|mu|sigma|omega|approx|leq|geq|neq|in|forall|exists|cdot|times)\b"
    r"|[∑∫∏√≤≥≠≈∈∉∀∃∇∂±×÷∞παβγδεθλμστωΔΣΩΦΨ→⇒⇔])"
)
_EQUATION_LINE_RE = re.compile(
    r"^[ \t]*(?:[A-Za-zα-ωΑ-Ω][A-Za-z0-9_(),\s'*+-/^]*=[ \t]*[A-Za-z0-9_α-ωΑ-Ω().\s+\-*/^∑∫√≤≥≠≈]+)[ \t]*$"
)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bProf)"
    r"(?<!\bFig)(?<!\bEq)(?<!\bpp)(?<!\bNo)(?<!\d)"
    r"(?<=[.!?])\s+(?=(?:[A-Z0-9(\[\"'•\-–]|$))"
)

_PRINTED_PAGE_EXPLICIT_RE = re.compile(
    r"^(?:page|pg\.?|p\.)\s+([ivxlcdm]{1,6}|\d{1,5})(?:\s*(?:of|/)\s*\d+)?$",
    flags=re.IGNORECASE,
)
_PRINTED_PAGE_DASHED_RE = re.compile(
    r"^[-–—]\s*([ivxlcdm]{1,6}|\d{1,5})\s*[-–—]$",
    flags=re.IGNORECASE,
)
_ROMAN_NUMERAL_RE = re.compile(r"^[ivxlcdm]{1,6}$", flags=re.IGNORECASE)


def _strip_ocr_boilerplate(text: str) -> str:
    """Remove synthetic OCR section markers and empty placeholder values while preserving content."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _PAGE_NUMBER_LINE_RE.sub("", cleaned)
    # Apply twice in case adjacent empty sections abut cleanly
    cleaned = _EMPTY_OCR_SECTION_RE.sub("\n", cleaned)
    cleaned = _EMPTY_OCR_SECTION_RE.sub("\n", cleaned)
    cleaned = _OCR_LABEL_LINE_RE.sub("", cleaned)
    cleaned = _OCR_INLINE_LABEL_RE.sub("", cleaned)
    return cleaned


def _looks_like_aligned_row(line: str) -> bool:
    """Check whether a line contains multi-column tab or multi-space internal gaps."""
    stripped = line.strip()
    if not stripped or _LIST_ITEM_RE.match(line):
        return False
    if "\t" in stripped:
        cells = [c.strip() for c in stripped.split("\t") if c.strip()]
        if len(cells) >= 2:
            return True
    if "|" in stripped:
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len([c for c in cells if c]) >= 2 or _PIPE_SEPARATOR_RE.match(stripped):
            return True
    # Space-aligned table row: at least two column separators of 2+ spaces inside line
    if len(re.findall(r"(?<=\S)[ ]{2,}(?=\S)", stripped)) >= 2:
        return True
    return False


def clean_text(text):
    """Clean OCR boilerplate and normalize excess whitespace while preserving structure."""
    if not text:
        return ""
    normalized = _strip_ocr_boilerplate(text)
    raw_lines = normalized.split("\n")
    out_lines = []
    in_fence = False
    fence_char = ""

    for idx, line in enumerate(raw_lines):
        fence_m = _FENCE_OPEN_RE.match(line)
        if not in_fence and fence_m:
            in_fence = True
            fence_char = fence_m.group(1)[0]
            out_lines.append(line.rstrip())
            continue
        if in_fence:
            out_lines.append(line.rstrip())
            if line.strip().startswith(fence_char * 3):
                in_fence = False
                fence_char = ""
            continue

        # Preserve indented code blocks (4+ spaces) when not a list item
        if (line.startswith("    ") or line.startswith("\t")) and line.strip() and not _LIST_ITEM_RE.match(line):
            out_lines.append(line.rstrip())
            continue

        # Preserve column alignment on pipe/tab/space-aligned tabular rows
        if _looks_like_aligned_row(line):
            out_lines.append(line.rstrip())
            continue

        # Normal prose / heading / list line: normalize internal horizontal runs safely
        leading = ""
        if _LIST_ITEM_RE.match(line):
            lead_m = re.match(r"^[ \t]*", line)
            leading = " " * min(4, len(lead_m.group(0))) if lead_m else ""
            body = re.sub(r"[ \t]+", " ", line.strip())
            out_lines.append(leading + body)
        else:
            out_lines.append(re.sub(r"[ \t]+", " ", line).strip())

    joined = "\n".join(out_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


_PAGE_MARKER_RE = re.compile(
    r"(?:={10,}\s*PAGE\s+(\d+)\s*={10,}|^\s*PAGE\s+(\d+)\s*(?=\r?\n\[EXTRACTION FAILED:))",
    flags=re.IGNORECASE | re.MULTILINE,
)

_EXTRACTION_FAILED_BLOCK_RE = re.compile(
    r"^\s*\[EXTRACTION FAILED\s*:\s*(.+?)\]\s*$",
    flags=re.IGNORECASE | re.DOTALL,
)
_BLANK_PAGE_BLOCK_RE = re.compile(
    r"^\s*\[BLANK\s+PAGE\]\s*$",
    flags=re.IGNORECASE,
)


def extract_failed_pages(text):
    """Return a {page_number: error_message} map for failed OCR page blocks."""
    failed = {}
    matches = list(_PAGE_MARKER_RE.finditer(text or ""))
    for i, match in enumerate(matches):
        page_number = int(match.group(1) or match.group(2))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        segment = text[start:end].strip()
        fail_match = _EXTRACTION_FAILED_BLOCK_RE.match(segment)
        if fail_match:
            failed[page_number] = clean_text(fail_match.group(1))
    return failed


def extract_pages(text):
    """Separate successfully extracted PDF text page by page, excluding failed OCR blocks."""
    matches = list(_PAGE_MARKER_RE.finditer(text or ""))
    pages = []

    for i, match in enumerate(matches):
        page_number = int(match.group(1) or match.group(2))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        segment = text[start:end].strip()

        if _EXTRACTION_FAILED_BLOCK_RE.match(segment) or _BLANK_PAGE_BLOCK_RE.match(segment):
            continue

        # Strip any inline/trailing [EXTRACTION FAILED: ...] line if malformed input lacks a header
        segment = re.sub(
            r"(?:\r?\n)?\s*PAGE\s+\d+\s*\r?\n\s*\[EXTRACTION FAILED\s*:.*?\]\s*$",
            "",
            segment,
            flags=re.IGNORECASE | re.DOTALL,
        )

        page_text = clean_text(segment)

        if page_text and not _EXTRACTION_FAILED_BLOCK_RE.match(page_text) and not _BLANK_PAGE_BLOCK_RE.match(page_text):
            pages.append({
                "page": page_number,
                "text": page_text
            })

    if not matches and (text or "").strip():
        cleaned = clean_text(text)
        if cleaned and not _EXTRACTION_FAILED_BLOCK_RE.match(cleaned) and not _BLANK_PAGE_BLOCK_RE.match(cleaned):
            pages.append({
                "page": 1,
                "text": cleaned
            })

    return pages


def _detect_printed_page(page_text: str) -> str | None:
    """
    Conservatively detect a printed page label from header/footer lines when reliably
    identifiable (excluding OCR synthetic `PAGE NUMBER: N` and likely 4-digit years).
    """
    non_empty = [ln.strip() for ln in (page_text or "").splitlines() if ln.strip()]
    if not non_empty:
        return None

    candidates = []
    # Check extreme header/footer lines first
    candidates.append((non_empty[0], True))
    if len(non_empty) >= 2:
        candidates.append((non_empty[-1], True))
    if len(non_empty) >= 3:
        candidates.append((non_empty[1], False))
        candidates.append((non_empty[-2], False))

    for line, is_extreme in candidates:
        m = _PRINTED_PAGE_EXPLICIT_RE.match(line) or _PRINTED_PAGE_DASHED_RE.match(line)
        if m:
            val = m.group(1)
            if val.isdigit():
                return str(int(val))
            return val.lower()

        if is_extreme and len(non_empty) >= 3:
            if line.isdigit():
                num = int(line)
                # Reject likely copyright/publication years (e.g., 1995..2099) on bare lines
                if 1 <= num <= 3000 and not (1900 <= num <= 2099):
                    return str(num)
            elif _ROMAN_NUMERAL_RE.match(line) and (line.islower() or len(line) >= 2):
                # Avoid ambiguous uppercase single-letter "I" standalone heading/pronoun
                if line != "I":
                    return line.lower()
    return None


def _normalize_heading_text(line: str) -> str:
    stripped = line.strip()
    md_m = _MD_HEADING_RE.match(stripped)
    if md_m:
        return md_m.group(2).strip().rstrip(":")
    return stripped.rstrip(":")


def _is_heading_line(line: str, prev_blank: bool, next_blank: bool, next_line: str | None) -> bool:
    """Identify structural section headings while avoiding prose sentences, list items, and tables."""
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return False
    if "|" in stripped or "\t" in stripped or _LIST_ITEM_RE.match(line):
        return False
    if _MD_HEADING_RE.match(line):
        return True
    if _CHAPTER_HEADING_RE.match(stripped):
        return True
    if _NUMBERED_SUBHEADING_RE.match(stripped) and not stripped.endswith((".", "?", "!")):
        return True
    if _SINGLE_NUM_HEADING_RE.match(stripped) and not stripped.endswith((".", "?", "!", ",")) and len(stripped.split()) <= 10:
        # Treat "1. Title" as a numbered list item whenever another list item follows
        if next_line is not None and _LIST_ITEM_RE.match(next_line):
            return False
        return True
    # Short standalone ALL-CAPS heading
    words = stripped.split()
    alpha_chars = [c for c in stripped if c.isalpha()]
    if (
        1 <= len(words) <= 10
        and len(alpha_chars) >= 3
        and stripped == stripped.upper()
        and not any(sym in stripped for sym in ("=", "+", "/", "\\", ";"))
        and (prev_blank or next_blank)
    ):
        return True
    # Standalone short title line flanked cleanly by blank space or followed by list/table
    if (
        (prev_blank and (next_blank or (next_line is not None and (_LIST_ITEM_RE.match(next_line) or _looks_like_aligned_row(next_line)))))
        and 1 <= len(words) <= 8
        and stripped[0].isupper()
        and not stripped.endswith((".", ",", ";", "?", "!", ")"))
        and "=" not in stripped
    ):
        return True
    return False


def _is_math_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _MATH_DELIM_OPEN_RE.match(stripped):
        return True
    if _LATEX_OR_UNICODE_MATH_RE.search(stripped):
        # Either standalone equation or math-dense line
        if len(stripped.split()) <= 24 or "=" in stripped:
            return True
    if _EQUATION_LINE_RE.match(stripped) and len(stripped.split()) <= 20:
        if any(op in stripped for op in ("+", "-", "*", "/", "^", "(", "∑", "∫", "√")) or re.match(r"^[A-Za-z_]\w*\(", stripped):
            return True
    return False


def _split_sentences(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p and p.strip()]
    return parts if parts else [text]


def _extract_table_parts(table_lines: list[str]) -> tuple[list[str], list[str]]:
    """Split table lines into repeatable header line(s) and data rows."""
    if not table_lines:
        return [], []
    # Markdown pipe table with separator row (`|---|---|`)
    for idx in range(min(3, len(table_lines))):
        if _PIPE_SEPARATOR_RE.match(table_lines[idx]):
            header = table_lines[: idx + 1]
            rows = table_lines[idx + 1 :]
            if rows:
                return header, rows
            return table_lines[:1], table_lines[1:]
    # ASCII grid table (`+---+---+` top border)
    if _ASCII_BORDER_RE.match(table_lines[0]) and len(table_lines) >= 3:
        if _ASCII_BORDER_RE.match(table_lines[2]):
            return table_lines[:3], table_lines[3:]
    # Headerless pipe/tab/space-aligned table: first row serves as column header
    return table_lines[:1], table_lines[1:]


def _parse_structural_blocks(page_text: str) -> list[dict]:
    """
    Parse cleaned page text into typed structural blocks:
    heading, code, math, table, list, prose.
    """
    lines = (page_text or "").splitlines()
    blocks: list[dict] = []
    n = len(lines)
    i = 0

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # 1. Fenced code block
        fence_m = _FENCE_OPEN_RE.match(line)
        if fence_m:
            fence_tok = fence_m.group(1)[0] * 3
            block_lines = [line]
            i += 1
            while i < n:
                block_lines.append(lines[i])
                if lines[i].strip().startswith(fence_tok):
                    i += 1
                    break
                i += 1
            blocks.append({"type": "code", "lines": block_lines, "text": "\n".join(block_lines)})
            continue

        # 2. Delimited display math block (`$$`, `\[`, `\begin{equation}...`)
        if _MATH_DELIM_OPEN_RE.match(stripped):
            block_lines = [line]
            is_single_line_delim = (
                (stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4)
                or (stripped.startswith(r"\[") and stripped.endswith(r"\]"))
                or (r"\end{" in stripped)
            )
            i += 1
            if not is_single_line_delim:
                while i < n:
                    cur = lines[i]
                    block_lines.append(cur)
                    cur_s = cur.strip()
                    i += 1
                    if cur_s.endswith("$$") or cur_s.endswith(r"\]") or cur_s.startswith(r"\end{"):
                        break
            blocks.append({"type": "math", "lines": block_lines, "text": "\n".join(block_lines)})
            continue

        # 3. Indented code block (2+ non-empty indented lines or clearly code line)
        if (line.startswith("    ") or line.startswith("\t")) and not _LIST_ITEM_RE.match(line) and not _looks_like_aligned_row(line):
            block_lines = [line]
            j = i + 1
            while j < n:
                nxt = lines[j]
                if not nxt.strip():
                    # Look ahead past single blank line if code block continues indented
                    if j + 1 < n and (lines[j + 1].startswith("    ") or lines[j + 1].startswith("\t")) and not _LIST_ITEM_RE.match(lines[j + 1]):
                        block_lines.append(nxt)
                        j += 1
                        continue
                    break
                if (nxt.startswith("    ") or nxt.startswith("\t")) and not _LIST_ITEM_RE.match(nxt):
                    block_lines.append(nxt)
                    j += 1
                else:
                    break
            i = j
            blocks.append({"type": "code", "lines": block_lines, "text": "\n".join(block_lines)})
            continue

        # 4. Table block (pipe table, ASCII grid table, or consecutive aligned/TSV rows)
        is_table_start = False
        if _ASCII_BORDER_RE.match(stripped) or _PIPE_SEPARATOR_RE.match(stripped):
            is_table_start = True
        elif "|" in stripped and len([c for c in stripped.strip("|").split("|") if c.strip()]) >= 2:
            if i + 1 < n and ("|" in lines[i + 1] or _PIPE_SEPARATOR_RE.match(lines[i + 1].strip())):
                is_table_start = True
        elif _looks_like_aligned_row(line) and i + 1 < n and _looks_like_aligned_row(lines[i + 1]):
            is_table_start = True

        if is_table_start:
            block_lines = [line]
            i += 1
            while i < n:
                cur = lines[i]
                cur_s = cur.strip()
                if not cur_s:
                    break
                if _ASCII_BORDER_RE.match(cur_s) or _PIPE_SEPARATOR_RE.match(cur_s) or "|" in cur_s or _looks_like_aligned_row(cur):
                    block_lines.append(cur)
                    i += 1
                else:
                    break
            header_lines, data_rows = _extract_table_parts(block_lines)
            blocks.append({
                "type": "table",
                "lines": block_lines,
                "header_lines": header_lines,
                "data_rows": data_rows,
                "text": "\n".join(block_lines),
            })
            continue

        # 5. Standalone math line(s)
        if _is_math_line(line):
            block_lines = [line]
            i += 1
            while i < n and lines[i].strip() and _is_math_line(lines[i]):
                block_lines.append(lines[i])
                i += 1
            blocks.append({"type": "math", "lines": block_lines, "text": "\n".join(block_lines)})
            continue

        # 6. Heading line
        prev_blank = (i == 0) or (not lines[i - 1].strip())
        next_line = lines[i + 1] if i + 1 < n else None
        next_blank = (next_line is None) or (not next_line.strip())
        if _is_heading_line(line, prev_blank, next_blank, next_line):
            blocks.append({
                "type": "heading",
                "lines": [line],
                "heading": _normalize_heading_text(line),
                "text": stripped,
            })
            i += 1
            continue

        # 7. List block (bullets / numbered items + wrapped continuation lines)
        if _LIST_ITEM_RE.match(line):
            items: list[str] = []
            cur_item = [line]
            i += 1
            while i < n:
                cur = lines[i]
                cur_s = cur.strip()
                if not cur_s:
                    # End list on blank line unless next non-blank line continues list immediately
                    if i + 1 < n and _LIST_ITEM_RE.match(lines[i + 1]):
                        i += 1
                        continue
                    break
                if _LIST_ITEM_RE.match(cur):
                    items.append("\n".join(cur_item))
                    cur_item = [cur]
                    i += 1
                elif _looks_like_aligned_row(cur) or _FENCE_OPEN_RE.match(cur) or _MATH_DELIM_OPEN_RE.match(cur_s):
                    break
                else:
                    # Indented continuation line or soft wrap of same list item
                    cur_item.append(cur)
                    i += 1
            items.append("\n".join(cur_item))
            blocks.append({"type": "list", "items": items, "lines": items, "text": "\n".join(items)})
            continue

        # 8. Prose paragraph (stop before blank lines, headings, lists, tables, code, or math)
        para_lines = [line]
        i += 1
        while i < n:
            cur = lines[i]
            cur_s = cur.strip()
            if not cur_s:
                break
            if (
                _FENCE_OPEN_RE.match(cur)
                or _MATH_DELIM_OPEN_RE.match(cur_s)
                or _LIST_ITEM_RE.match(cur)
                or _is_math_line(cur)
                or _ASCII_BORDER_RE.match(cur_s)
                or _PIPE_SEPARATOR_RE.match(cur_s)
                or (_looks_like_aligned_row(cur) and i + 1 < n and _looks_like_aligned_row(lines[i + 1]))
                or _is_heading_line(cur, False, i + 1 >= n or not lines[i + 1].strip(), lines[i + 1] if i + 1 < n else None)
            ):
                break
            para_lines.append(cur)
            i += 1
        blocks.append({"type": "prose", "lines": para_lines, "text": " ".join(ln.strip() for ln in para_lines)})

    return blocks


def _word_count(text: str) -> int:
    return len((text or "").split())


def _trailing_overlap_units(units: list[tuple[str, str]], overlap: int) -> list[tuple[str, str]]:
    """Select trailing complete sentences or list items totaling up to `overlap` words."""
    if overlap <= 0 or not units:
        return []
    kept: list[tuple[str, str]] = []
    words = 0
    for kind, unit_text in reversed(units):
        w = _word_count(unit_text)
        if w == 0:
            continue
        if kept and words + w > int(overlap * 1.25):
            break
        kept.append((kind, unit_text))
        words += w
        if words >= overlap:
            break
    kept.reverse()
    if kept:
        return kept
    # Fallback for an abnormally long single sentence: keep trailing word slice
    last_kind, last_txt = units[-1]
    tail_words = last_txt.split()[-overlap:]
    return [(last_kind, " ".join(tail_words))] if tail_words else []


def _format_chunk_units(units: list[tuple[str, str]]) -> tuple[str, str]:
    """Join typed chunk units into formatted text and derive primary `content_type`."""
    if not units:
        return "", "prose"
    rendered_parts: list[str] = []
    seen_types: set[str] = set()
    for kind, txt in units:
        rendered_parts.append(txt.strip())
        if kind != "heading":
            seen_types.add(kind)

    joined = "\n\n".join(part for part in rendered_parts if part)
    if not seen_types:
        ctype = "heading"
    elif len(seen_types) == 1:
        ctype = next(iter(seen_types))
    else:
        ctype = "mixed"
    return joined, ctype


def _split_oversized_prose_or_list(block: dict, chunk_size: int) -> list[tuple[str, str]]:
    """Decompose a prose paragraph or list block into atomic sentence / item units within `chunk_size`."""
    kind = block["type"]
    if kind == "list":
        units: list[tuple[str, str]] = []
        for item in block.get("items", []):
            if _word_count(item) <= chunk_size:
                units.append(("list", item))
            else:
                for sent in _split_sentences(item):
                    if _word_count(sent) <= chunk_size:
                        units.append(("list", sent))
                    else:
                        words = sent.split()
                        for start in range(0, len(words), chunk_size):
                            units.append(("list", " ".join(words[start : start + chunk_size])))
        return units

    # Prose
    text = block["text"]
    if _word_count(text) <= chunk_size:
        return [("prose", text)]
    units = []
    for sent in _split_sentences(text):
        if _word_count(sent) <= chunk_size:
            units.append(("prose", sent))
        else:
            words = sent.split()
            for start in range(0, len(words), chunk_size):
                units.append(("prose", " ".join(words[start : start + chunk_size])))
    return units


def create_chunks(text, chunk_size=180, overlap=40):
    """Create structure-aware text chunks while preserving page numbers and rich metadata."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap.")

    pages = extract_pages(text)
    chunks = []
    active_heading: str | None = None

    def _emit_chunk(page_num: int, units: list[tuple[str, str]], section_heading: str | None, printed_page: str | None) -> None:
        chunk_text, content_type = _format_chunk_units(units)
        if not chunk_text:
            return
        entry = {
            "page": page_num,
            "text": chunk_text,
            "chunk_index": len(chunks),
            "section_heading": section_heading,
            "content_type": content_type,
        }
        if printed_page is not None:
            entry["printed_page"] = printed_page
        chunks.append(entry)

    for page in pages:
        page_num = page["page"]
        page_text = page["text"]
        printed_page = _detect_printed_page(page_text)
        blocks = _parse_structural_blocks(page_text)

        buf_units: list[tuple[str, str]] = []
        buf_words = 0
        buf_heading = active_heading
        pending_heading_text: str | None = None

        def _flush_buf() -> list[tuple[str, str]]:
            nonlocal buf_units, buf_words
            flushed = buf_units
            if buf_units:
                # Avoid dangling orphan heading when another heading isn't present
                _emit_chunk(page_num, buf_units, buf_heading, printed_page)
            buf_units = []
            buf_words = 0
            return flushed

        def _attach_pending_heading() -> None:
            nonlocal pending_heading_text, buf_words, buf_heading
            if pending_heading_text is not None:
                h_txt = pending_heading_text
                pending_heading_text = None
                buf_heading = active_heading
                buf_units.append(("heading", h_txt))
                buf_words += _word_count(h_txt)

        for block in blocks:
            btype = block["type"]

            if btype == "heading":
                # Keep headings attached to what follows, never dangling at chunk tail
                _flush_buf()
                active_heading = block["heading"]
                buf_heading = active_heading
                pending_heading_text = block["text"]
                continue

            if btype == "table":
                header_lines = block.get("header_lines", [])
                data_rows = block.get("data_rows", [])
                full_table = block["text"]
                table_words = _word_count(full_table)
                heading_words = _word_count(pending_heading_text or "")

                # Keep small/medium tables together inside current chunk if room exists
                if table_words <= max(chunk_size, int(chunk_size * 1.15)):
                    if buf_units and buf_words + heading_words + table_words > chunk_size:
                        _flush_buf()
                    _attach_pending_heading()
                    buf_heading = active_heading
                    buf_units.append(("table", full_table))
                    buf_words += table_words
                    continue

                # Large table spanning multiple chunks: flush prior prose and repeat table headers on every table chunk
                _flush_buf()
                header_text = "\n".join(header_lines).strip()
                header_words = _word_count(header_text)
                table_budget = max(chunk_size, header_words + 20)
                cur_rows: list[str] = []
                cur_row_words = 0
                first_table_chunk = True

                for row in data_rows:
                    rw = _word_count(row)
                    lead_h_words = _word_count(pending_heading_text or "") if first_table_chunk else 0
                    if cur_rows and (lead_h_words + header_words + cur_row_words + rw > table_budget):
                        t_chunk = f"{header_text}\n" + "\n".join(cur_rows) if header_text else "\n".join(cur_rows)
                        units_out = []
                        if first_table_chunk and pending_heading_text is not None:
                            units_out.append(("heading", pending_heading_text))
                            pending_heading_text = None
                        units_out.append(("table", t_chunk))
                        _emit_chunk(page_num, units_out, active_heading, printed_page)
                        first_table_chunk = False
                        cur_rows = [row]
                        cur_row_words = rw
                    else:
                        cur_rows.append(row)
                        cur_row_words += rw

                if cur_rows or first_table_chunk:
                    t_chunk = (
                        (f"{header_text}\n" + "\n".join(cur_rows) if cur_rows else header_text)
                        if header_text
                        else "\n".join(cur_rows)
                    )
                    units_out = []
                    if first_table_chunk and pending_heading_text is not None:
                        units_out.append(("heading", pending_heading_text))
                        pending_heading_text = None
                    units_out.append(("table", t_chunk))
                    _emit_chunk(page_num, units_out, active_heading, printed_page)
                buf_heading = active_heading
                continue

            if btype in ("code", "math"):
                btext = block["text"]
                bw = _word_count(btext)
                atomic_limit = max(chunk_size, int(chunk_size * 1.45))
                if bw <= atomic_limit:
                    heading_words = _word_count(pending_heading_text or "")
                    if buf_units and buf_words + heading_words + bw > chunk_size:
                        _flush_buf()
                    _attach_pending_heading()
                    buf_heading = active_heading
                    buf_units.append((btype, btext))
                    buf_words += bw
                    continue

                # Oversized code or multi-equation math block: split cleanly between lines
                _flush_buf()
                line_buf: list[str] = []
                line_words = 0
                first_sub = True
                for raw_ln in block.get("lines", btext.splitlines()):
                    lw = _word_count(raw_ln)
                    lead_h_words = _word_count(pending_heading_text or "") if first_sub else 0
                    if line_buf and (lead_h_words + line_words + lw > chunk_size):
                        units_out = []
                        if first_sub and pending_heading_text is not None:
                            units_out.append(("heading", pending_heading_text))
                            pending_heading_text = None
                        units_out.append((btype, "\n".join(line_buf)))
                        _emit_chunk(page_num, units_out, active_heading, printed_page)
                        first_sub = False
                        line_buf = [raw_ln]
                        line_words = lw
                    else:
                        line_buf.append(raw_ln)
                        line_words += lw
                if line_buf:
                    units_out = []
                    if first_sub and pending_heading_text is not None:
                        units_out.append(("heading", pending_heading_text))
                        pending_heading_text = None
                    units_out.append((btype, "\n".join(line_buf)))
                    _emit_chunk(page_num, units_out, active_heading, printed_page)
                buf_heading = active_heading
                continue

            # Prose paragraph or list block: pack paragraph/item units cleanly with sentence-safe overlap
            sub_units = _split_oversized_prose_or_list(block, chunk_size)
            para_words = sum(_word_count(u_txt) for _, u_txt in sub_units)

            # Try keeping a short/medium paragraph or list intact on the current chunk before splitting
            heading_words = _word_count(pending_heading_text or "")
            if buf_units and para_words <= chunk_size and buf_words + heading_words + para_words > chunk_size:
                prev_units = _flush_buf()
                if pending_heading_text is None and overlap > 0:
                    carry = _trailing_overlap_units(prev_units, overlap)
                    # Only carry overlap if paragraph + overlap stays inside chunk_size
                    carry_w = sum(_word_count(t) for _, t in carry)
                    if carry and carry_w + para_words <= chunk_size:
                        buf_units = list(carry)
                        buf_words = carry_w
                        buf_heading = active_heading

            for u_kind, u_txt in sub_units:
                uw = _word_count(u_txt)
                lead_w = _word_count(pending_heading_text or "") if not buf_units else 0
                if buf_units and buf_words + lead_w + uw > chunk_size:
                    prev_units = _flush_buf()
                    if pending_heading_text is None and overlap > 0:
                        carry = _trailing_overlap_units(prev_units, overlap)
                        carry_w = sum(_word_count(t) for _, t in carry)
                        if carry and carry_w + uw <= max(chunk_size, overlap + uw):
                            # Respect chunk_size tightly when carry fits cleanly
                            if carry_w + uw <= chunk_size:
                                buf_units = list(carry)
                                buf_words = carry_w
                                buf_heading = active_heading
                _attach_pending_heading()
                buf_heading = active_heading
                buf_units.append((u_kind, u_txt))
                buf_words += uw

        if buf_units:
            _flush_buf()
        elif pending_heading_text is not None:
            # Trailing heading at the very end of a page with no following content on this page
            _emit_chunk(page_num, [("heading", pending_heading_text)], active_heading, printed_page)

    return chunks
