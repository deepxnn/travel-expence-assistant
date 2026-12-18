"""Policy table lookups that read the knowledge base at call time.

The tables are parsed from the markdown documents on every call, so knowledge_base/
stays the single source of truth: no policy number is hard-coded here. Tables are
located by section heading (e.g. "## 3. City Tiers"), not by line position.
"""

import re
from dataclasses import dataclass

from langchain.tools import tool

from expense_agent.paths import KNOWLEDGE_BASE_DIR

TRAVEL_POLICY_FILE = "travel_policy.md"
LIMITS_FILE = "food_and_accommodation_limits.md"

_HEADING = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$", re.MULTILINE)
_DOC_ID = re.compile(r"^\|\s*Document ID\s*\|\s*(\S+)\s*\|", re.MULTILINE)
_TIER = re.compile(r"Tier\s*(\d+)", re.IGNORECASE)
_SEPARATOR_CELL = re.compile(r":?-+:?")
# Matches the policy's catch-all row, e.g. "All other cities and towns".
_CATCH_ALL = re.compile(r"\ball other\b", re.IGNORECASE)


class PolicyParseError(Exception):
    """A policy document is missing or not in the expected format."""


@dataclass
class _LimitTable:
    bands: list[str]
    by_tier: dict[str, dict[str, float | str]]
    reference: str


@dataclass
class _CityTiers:
    listed: dict[str, tuple[str, str]]  # casefolded city -> (city as written, tier)
    catch_all: tuple[str, str] | None  # (tier, row text) for unlisted cities
    reference: str


def _read(file_name: str) -> str:
    try:
        return (KNOWLEDGE_BASE_DIR / file_name).read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyParseError(f"cannot read {file_name}: {exc}") from exc


def _document_id(text: str, file_name: str) -> str:
    match = _DOC_ID.search(text)
    if not match:
        raise PolicyParseError(f"no Document ID in {file_name}")
    return match.group(1)


def _section(text: str, title_word: str, file_name: str) -> tuple[str, str]:
    """Return (section number, body) of the first "## N. Title" heading containing title_word."""
    headings = list(_HEADING.finditer(text))
    for index, heading in enumerate(headings):
        if title_word.casefold() in heading.group(2).casefold():
            end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            return heading.group(1), text[heading.end():end]
    raise PolicyParseError(f'no "{title_word}" section in {file_name}')


def _first_table(body: str, description: str) -> list[list[str]]:
    """Rows of the first markdown table in body, header row first, separator row dropped."""
    rows: list[list[str]] = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if not all(_SEPARATOR_CELL.fullmatch(cell) for cell in cells):
                rows.append(cells)
        elif rows:
            break
    if len(rows) < 2:
        raise PolicyParseError(f"no {description} table found")
    return rows


def _tier_key(label: str) -> str:
    match = _TIER.search(label)
    if not match:
        raise PolicyParseError(f'cannot read a tier from "{label}"')
    return f"Tier {match.group(1)}"


def _amount(cell: str) -> float | str:
    """Parse a cell such as ₹4,500 to 4500; keep non-numeric entries ("Actuals") as written."""
    try:
        value = float(cell.replace("₹", "").replace(",", "").strip())
    except ValueError:
        return cell
    return int(value) if value.is_integer() else value


def _display(value: float | str) -> str:
    return f"₹{value:,}" if isinstance(value, (int, float)) else str(value)


def _load_city_tiers() -> _CityTiers:
    text = _read(TRAVEL_POLICY_FILE)
    number, body = _section(text, "City Tiers", TRAVEL_POLICY_FILE)
    listed: dict[str, tuple[str, str]] = {}
    catch_all = None
    for row in _first_table(body, "city tier")[1:]:
        if len(row) < 2:
            raise PolicyParseError(f"unexpected city tier row: {row}")
        tier = _tier_key(row[0])
        if _CATCH_ALL.search(row[1]):
            catch_all = (tier, row[1])
            continue
        for city in row[1].split(","):
            listed[city.strip().casefold()] = (city.strip(), tier)
    reference = f"{_document_id(text, TRAVEL_POLICY_FILE)} §{number}"
    return _CityTiers(listed, catch_all, reference)


def _load_limit_table(text: str, title_word: str) -> _LimitTable:
    number, body = _section(text, title_word, LIMITS_FILE)
    header, *data = _first_table(body, title_word)
    bands = [band.upper() for band in header[1:]]
    by_tier = {}
    for row in data:
        if len(row) != len(header):
            raise PolicyParseError(f"unexpected {title_word} row: {row}")
        by_tier[_tier_key(row[0])] = {
            band: _amount(cell) for band, cell in zip(bands, row[1:], strict=True)
        }
    reference = f"{_document_id(text, LIMITS_FILE)} §{number}"
    return _LimitTable(bands, by_tier, reference)


def _match_city(query: str, listed: dict[str, tuple[str, str]]) -> tuple[str, str] | None:
    key = " ".join(query.split()).casefold()
    if key in listed:
        return listed[key]
    # Allow a unique leading-word match, e.g. "Delhi" for "Delhi NCR".
    candidates = [value for name, value in listed.items() if name.startswith(key + " ")]
    return candidates[0] if len(candidates) == 1 else None


@dataclass(frozen=True)
class PolicyDocument:
    document_id: str
    title: str
    file_name: str


_TITLE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def list_policy_documents() -> list[PolicyDocument]:
    """Every knowledge-base document that has a Document ID, in Document ID number order.

    Files without a Document ID (the knowledge base README) are left out.
    """
    documents = []
    for path in KNOWLEDGE_BASE_DIR.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        doc_id, title = _DOC_ID.search(text), _TITLE.search(text)
        if doc_id:
            documents.append(
                PolicyDocument(doc_id.group(1), title.group(1) if title else path.stem, path.name)
            )
    # IDs are "POL-<area>-<number>": the number gives the documents' intended order.
    return sorted(documents, key=lambda doc: doc.document_id.rsplit("-", 1)[-1])


def find_policy_document(document_id: str) -> PolicyDocument:
    """The policy document with this Document ID, e.g. "POL-TRV-001".

    Only documents found by `list_policy_documents` can be returned, so the ID can
    never select the README or a path outside the knowledge base.

    Raises:
        PolicyParseError: If no policy document has this ID.
    """
    wanted = document_id.strip().upper()
    for document in list_policy_documents():
        if document.document_id.upper() == wanted:
            return document
    raise PolicyParseError(f"no policy document with Document ID '{document_id}'")


def read_policy_document(document_id: str) -> str:
    """The markdown of a policy document, without its "# Title" line.

    Read from disk on every call, so the current version is always shown.

    Raises:
        PolicyParseError: If no policy document has this ID.
    """
    document = find_policy_document(document_id)
    text = _read(document.file_name)
    # The caller shows the title itself, so the document's own heading would repeat it.
    return _TITLE.sub("", text, count=1).lstrip()


_SECTION = re.compile(r"§\s*(\d+(?:\.\d+)*)")


@dataclass(frozen=True)
class SourceGroup:
    """One cited policy document with every section cited from it."""

    document: PolicyDocument
    sections: tuple[str, ...]  # e.g. ("§3", "§3.2", "§10")

    @property
    def label(self) -> str:
        """E.g. "POL-TRV-001 (Domestic Travel Policy): §3, §4"."""
        name = f"{self.document.document_id} ({self.document.title})"
        return f"{name}: {', '.join(self.sections)}" if self.sections else name


def group_sources(sources: list[str]) -> tuple[list[SourceGroup], list[str]]:
    """Group source strings such as "POL-EXP-002 §2, §5" by policy document.

    The sections after each Document ID, up to the next ID, belong to that document.
    Sections are deduplicated and sorted numerically (§3 < §3.2 < §10).

    Returns:
        The groups, in Document ID number order, and the source strings that name no
        policy document, unchanged.
    """
    documents = {doc.document_id: doc for doc in list_policy_documents()}
    sections: dict[str, set[str]] = {}
    unmatched: list[str] = []
    id_pattern = re.compile("|".join(re.escape(doc_id) for doc_id in documents))

    for source in sources:
        matches = list(id_pattern.finditer(source)) if documents else []
        if not matches:
            unmatched.append(source)
            continue
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
            found = sections.setdefault(match.group(), set())
            found.update(_SECTION.findall(source[match.end():end]))

    groups = [
        SourceGroup(
            documents[doc_id],
            tuple(f"§{s}" for s in sorted(found, key=lambda s: tuple(map(int, s.split("."))))),
        )
        for doc_id, found in sections.items()
    ]
    order = list(documents)
    groups.sort(key=lambda group: order.index(group.document.document_id))
    return groups, unmatched


@tool
def get_trip_limits(destination_city: str, band: str) -> dict:
    """Look up the destination city's tier and the hotel and food limits for a band.

    Reads the current policy documents. Always use this tool for the tier and the limits;
    never read them from the tables yourself.

    Args:
        destination_city: City where the employee stays (never the origin), e.g. "Chennai".
        band: Employee band, e.g. "L2".
    """
    try:
        cities = _load_city_tiers()
        limits_text = _read(LIMITS_FILE)
        hotel = _load_limit_table(limits_text, "Hotel Limits")
        food = _load_limit_table(limits_text, "Food Allowance")
    except PolicyParseError as exc:
        return {
            "error": f"Could not read the policy tables ({exc}). Tell the employee the "
            "limits could not be looked up; do not read or guess them."
        }

    band_key = band.strip().upper()
    if band_key not in hotel.bands or band_key not in food.bands:
        return {
            "error": f"Unknown band '{band}'. Valid bands: {', '.join(hotel.bands)}. "
            "If the employee's band is not known, assume one, say so, and call again."
        }

    note = None
    match = _match_city(destination_city, cities.listed)
    if match:
        city, tier = match
    elif cities.catch_all:
        city, tier = destination_city.strip(), cities.catch_all[0]
        note = (
            f"{city} is not listed by name, so {tier} applies ('{cities.catch_all[1]}', "
            f"{cities.reference}). If the city should be listed, check its spelling."
        )
    else:
        return {
            "error": f"'{destination_city}' is not in the city tier table ({cities.reference}) "
            "and the policy has no rule for unlisted cities. Check the spelling, or ask the "
            "employee which tier applies."
        }

    if tier not in hotel.by_tier or tier not in food.by_tier:
        return {
            "error": f"No limits found for {tier} in {LIMITS_FILE}. Tell the employee the "
            "limits could not be looked up; do not read or guess them."
        }

    hotel_limit = hotel.by_tier[tier][band_key]
    food_limit = food.by_tier[tier][band_key]
    other_bands = {b: v for b, v in hotel.by_tier[tier].items() if b != band_key}
    other_bands_line = (
        "; ".join(
            f"{b}: {_display(v)}/night" if isinstance(v, (int, float)) else f"{b}: {v}"
            for b, v in other_bands.items()
        )
        + ". Tell me your band for an exact calculation."
    )

    result = {
        "destination_city": city,
        "tier": tier,
        "band": band_key,
        "hotel_limit_per_night": hotel_limit,
        "food_limit_per_day": food_limit,
        "other_bands_hotel_limits": other_bands,
        "other_bands_line": other_bands_line,
        "sources": {
            "tier": cities.reference,
            "hotel_limit": hotel.reference,
            "food_limit": food.reference,
        },
        "explanation": (
            f"{city} is {tier} ({cities.reference}). {band_key} limits: hotel "
            f"{_display(hotel_limit)} per night ({hotel.reference}), food "
            f"{_display(food_limit)} per day ({food.reference})."
        ),
    }
    if note:
        result["note"] = note
    return result
