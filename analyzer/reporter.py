"""
reporter.py
-----------
Output Formatter stage in the document analysis pipeline.

Supported output formats:
  - Rich terminal UI  (default, requires the `rich` library)
  - JSON              (--json flag)
  - CSV               (--csv flag)
  - Timeline view     (--timeline flag)

Falls back to plain text terminal output if Rich is not installed.
"""

import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from .extractor import ExtractionResult

# Always write through a UTF-8 stream on Windows to avoid cp1252 errors.
if sys.platform == "win32":
    _out = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )
else:
    _out = sys.stdout

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich import box as rich_box

    _console = Console(file=_out, highlight=False)
    _RICH = True
except ImportError:
    _RICH = False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def print_report(
    path: str,
    meta: dict,
    result: ExtractionResult,
    output_json: bool = False,
    output_csv: bool = False,
    output_timeline: bool = False,
) -> None:
    """
    Format and print the extraction result.

    Priority: JSON > CSV > Timeline > Rich terminal > plain text.
    """
    if output_json:
        _print_json(path, meta, result)
        return
    if output_csv:
        _print_csv(result)
        return
    if output_timeline:
        _print_timeline(path, meta, result)
        return

    if _RICH:
        _print_rich(path, meta, result)
    else:
        _print_plain(path, meta, result)


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------

def _print_json(path: str, meta: dict, result: ExtractionResult) -> None:
    payload = {
        "file": path,
        "meta": meta,
        **result.as_dict(),
    }
    _out.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    _out.flush()


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def _print_csv(result: ExtractionResult) -> None:
    """
    Write events as CSV with columns: category, text.

    category  text
    milestone  We completed the platform migration in Q4.
    catalyst   Revenue guidance raised to $2.4B for FY2025.
    """
    writer = csv.writer(_out, lineterminator="\n")
    writer.writerow(["category", "text"])
    for item in result.milestones:
        writer.writerow(["milestone", item])
    for item in result.catalysts:
        writer.writerow(["catalyst", item])
    _out.flush()


# ---------------------------------------------------------------------------
# Timeline output
# ---------------------------------------------------------------------------

# Patterns to extract temporal markers from event text
_QUARTER_RE  = re.compile(r"\bQ([1-4])\s*(20[2-9]\d)\b", re.IGNORECASE)
_HALF_RE     = re.compile(r"\bH([12])\s*(20[2-9]\d)\b", re.IGNORECASE)
_YEAR_RE     = re.compile(r"\b(20[2-9]\d)\b")
_NEXT_QTR_RE = re.compile(r"\bnext\s+quarter\b", re.IGNORECASE)
_NEXT_YR_RE  = re.compile(r"\bnext\s+year\b", re.IGNORECASE)


def _extract_sort_key(text: str) -> Tuple:
    """
    Return a sortable tuple (year, quarter_or_half) for a given text.
    Past milestones with no date get (0, 0) so they sort first.
    Undated future catalysts get (9999, 99) so they sort last.
    """
    m = _QUARTER_RE.search(text)
    if m:
        return (int(m.group(2)), int(m.group(1)))
    m = _HALF_RE.search(text)
    if m:
        half = int(m.group(1))
        return (int(m.group(2)), half * 2 - 1)  # H1→1, H2→3
    m = _YEAR_RE.search(text)
    if m:
        return (int(m.group(1)), 50)
    if _NEXT_QTR_RE.search(text) or _NEXT_YR_RE.search(text):
        return (9998, 99)
    return (9999, 99)


def _date_label(text: str) -> str:
    """Extract a human-readable date label from event text."""
    m = _QUARTER_RE.search(text)
    if m:
        return f"Q{m.group(1)} {m.group(2)}"
    m = _HALF_RE.search(text)
    if m:
        return f"H{m.group(1)} {m.group(2)}"
    m = _YEAR_RE.search(text)
    if m:
        return m.group(1)
    if _NEXT_QTR_RE.search(text):
        return "Next Quarter"
    if _NEXT_YR_RE.search(text):
        return "Next Year"
    return "Undated"


def _print_timeline(path: str, meta: dict, result: ExtractionResult) -> None:
    """
    Display events in chronological order.

    Past milestones are shown first (they are historical), followed by
    upcoming catalysts sorted by their extracted calendar reference.
    """
    filename = Path(path).name

    # Build unified event list: (sort_key, category, date_label, text)
    events: List[Tuple] = []

    for item in result.milestones:
        events.append((_extract_sort_key(item), "milestone", _date_label(item), item))

    for item in result.catalysts:
        key = _extract_sort_key(item)
        # Push undated catalysts after dated ones but still after milestones
        if key == (9999, 99):
            key = (9997, 99)
        events.append((key, "catalyst", _date_label(item), item))

    events.sort(key=lambda e: e[0])

    if _RICH:
        _print_timeline_rich(filename, meta, events)
    else:
        _print_timeline_plain(filename, meta, events)


def _print_timeline_rich(filename: str, meta: dict, events: list) -> None:
    _console.print()
    _console.print(f"[bold white]Event Timeline[/bold white]  [dim]{filename}[/dim]")
    _console.print()

    if not events:
        _console.print("\n[yellow]No events detected.[/yellow]\n")
        return

    table = Table(box=rich_box.SIMPLE, show_header=True, header_style="bold white")
    table.add_column("Date",     style="cyan",    width=14, no_wrap=True)
    table.add_column("Category", style="bold",    width=12, no_wrap=True)
    table.add_column("Event",    style="default", ratio=1)

    for _, category, date_label, text in events:
        cat_color = "green" if category == "milestone" else "yellow"
        cat_label = f"[{cat_color}]{'Milestone' if category == 'milestone' else 'Catalyst'}[/{cat_color}]"
        table.add_row(date_label, cat_label, text)

    _console.print(table)
    _console.print()


def _print_timeline_plain(filename: str, meta: dict, events: list) -> None:
    def p(s: str = "") -> None:
        _out.write(s + "\n")

    p(f"\nEvent Timeline  {filename}")

    if not events:
        p("\nNo events detected.\n")
        _out.flush()
        return

    for _, category, date_label, text in events:
        label = "MILESTONE" if category == "milestone" else "CATALYST "
        p(f"  [{date_label:<14}] {label}  {text}")

    p()
    _out.flush()


# ---------------------------------------------------------------------------
# Rich (pretty) terminal output
# ---------------------------------------------------------------------------

def _print_rich(path: str, meta: dict, result: ExtractionResult) -> None:
    filename = Path(path).name

    _console.print()
    _console.print(f"[bold white]Document Analysis[/bold white]  [dim]{filename}[/dim]")
    _console.print()

    if result.total() == 0:
        _console.print("[yellow]No events detected.[/yellow]\n")
        return

    if result.milestones:
        _console.print(f"[bold green]Past Milestones[/bold green]  [dim]({len(result.milestones)})[/dim]")
        for item in result.milestones:
            _console.print(f"  [green]•[/green] {item}")
        _console.print()

    if result.catalysts:
        _console.print(f"[bold yellow]Upcoming Catalysts[/bold yellow]  [dim]({len(result.catalysts)})[/dim]")
        for item in result.catalysts:
            _console.print(f"  [yellow]•[/yellow] {item}")
        _console.print()


# ---------------------------------------------------------------------------
# Plain-text fallback
# ---------------------------------------------------------------------------

def _print_plain(path: str, meta: dict, result: ExtractionResult) -> None:
    filename = Path(path).name

    def p(s: str = "") -> None:
        _out.write(s + "\n")

    p(f"\nDocument Analysis  {filename}")
    p()

    if result.total() == 0:
        p("No events detected.\n")
        _out.flush()
        return

    if result.milestones:
        p(f"Past Milestones ({len(result.milestones)})")
        for item in result.milestones:
            p(f"  - {item}")
        p()

    if result.catalysts:
        p(f"Upcoming Catalysts ({len(result.catalysts)})")
        for item in result.catalysts:
            p(f"  - {item}")
        p()

    _out.flush()

