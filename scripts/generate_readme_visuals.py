#!/usr/bin/env python3
"""Generate cohesive minimal monochrome ASCII Terminal UI (TUI) SVG visuals for README.md.

Palette: Monochrome black & white with crisp terminal-green accent (#4ade80).

Uses exact monospaced character-cell geometry (`x = pad_x + col * cell_w`,
`y = pad_y + row * line_h`) and bitmask-joined box-drawing vector strokes so
every box corner, right border, table column, and ASCII block bar aligns with
0.0px precision across all OSes, browsers, and GitHub's SVG <img> sanitizer
(zero external fonts, zero @import, zero <script>).

Outputs (under docs/assets/):
  1. architecture.svg         — IPC-PHOTON v1 4-layer system architecture
  2. benchmark-smollm2.svg    — Frozen SmolLM2-135M-Instruct HF validation
  3. benchmark-hybrid-c11.svg — Cloud arbitrage & portable C11 kernel speedups
  4. gateway-tui.svg          — Unified HTTP gateway & live telemetry TUI
  5. benchmark-multimodel.svg — Multi-model Apple M1 validation + MLX 3B + KVA 75%

Usage:
  python3 scripts/generate_readme_visuals.py
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import math
from pathlib import Path
import xml.etree.ElementTree as ET

# ---------------------------------------------------------------------------
# Design Tokens — Monochrome Black / White + Terminal Green Accent
# ---------------------------------------------------------------------------

FONT_FAMILY = (
    "'OpenMono', 'Open Mono', ui-monospace, 'SF Mono', "
    "'JetBrains Mono', Menlo, Consolas, monospace"
)

BG = "#0a0a0a"
SURFACE = "#121212"
SURFACE_ALT = "#0d0d0d"
SURFACE_HI = "#0d1610"

BORDER = "#262626"
BORDER_ACCENT = "#3f3f46"

BRIGHT = "#ffffff"
TEXT = "#d4d4d8"
SOFT = "#a1a1aa"
MUTED = "#71717a"
DIM = "#52525b"

GREEN = "#4ade80"  # Primary phosphor terminal green accent

# Grid geometry:
#   Width : 112 cols * 7.8 + 2 * 23.2 = 920.0 px exact
#   Outer margin to box border:
#     X = 23.2 + 0.5 * 7.8 = 27.1 px
#     Y = 17.0 + 0.5 * 20.0 = 27.0 px (symmetric on all 4 sides)
COLS = 112
FONT_SIZE = 13.0
CELL_W = 7.8
LINE_H = 20.0
PAD_X = 23.2
PAD_Y = 17.0

# Box-drawing 4-bit connectivity bitmask
N_BIT = 1
S_BIT = 2
E_BIT = 4
W_BIT = 8


@dataclass
class TextSpan:
    col: float
    row: int
    text: str
    color: str
    bold: bool = False
    align: str = "left"  # left | right | center
    size: float = FONT_SIZE
    opacity: float = 1.0


@dataclass
class RectFill:
    x: float
    y: float
    w: float
    h: float
    fill: str
    rx: float = 0.0
    opacity: float = 1.0


class TuiCanvas:
    """Character-cell terminal canvas emitting GitHub-safe declarative SVG."""

    def __init__(self, cols: int, rows: int, title: str, desc: str) -> None:
        self.cols = cols
        self.rows = rows
        self.title = title
        self.desc = desc
        self.width = round(PAD_X * 2 + cols * CELL_W, 1)
        self.height = round(PAD_Y * 2 + rows * LINE_H, 1)

        self._fills: list[RectFill] = []
        self._box: dict[tuple[int, int], tuple[int, str, int]] = {}
        self._vectors: list[str] = []
        self._texts: list[TextSpan] = []
        self._row_occupancy: dict[int, list[tuple[float, float, str]]] = {}
        self._med_patterns: set[str] = set()
        self._light_patterns: set[str] = set()

    # -- Coordinate helpers --------------------------------------------------

    def x0(self, col: float) -> float:
        return PAD_X + col * CELL_W

    def cx(self, col: float) -> float:
        return PAD_X + (col + 0.5) * CELL_W

    def y0(self, row: float) -> float:
        return PAD_Y + row * LINE_H

    def cy(self, row: float) -> float:
        return PAD_Y + (row + 0.5) * LINE_H

    def baseline(self, row: float, size: float = FONT_SIZE) -> float:
        return self.cy(row) + size * 0.34

    # -- Box-drawing grid primitives ----------------------------------------

    def _add_bits(self, col: int, row: int, bits: int, color: str, priority: int = 1) -> None:
        key = (row, col)
        prev = self._box.get(key)
        if prev is None:
            self._box[key] = (bits, color, priority)
        else:
            p_bits, p_color, p_prio = prev
            new_color = color if priority >= p_prio else p_color
            new_prio = max(priority, p_prio)
            self._box[key] = (p_bits | bits, new_color, new_prio)

    def _clear_bits(self, col: int, row: int, bits: int) -> None:
        key = (row, col)
        prev = self._box.get(key)
        if prev is None:
            return
        p_bits, p_color, p_prio = prev
        rem = p_bits & ~bits
        if rem == 0:
            del self._box[key]
        else:
            self._box[key] = (rem, p_color, p_prio)

    def _carve_hspan(self, row: int, c_start: int, c_end: int) -> None:
        """Open a horizontal border gap across cells [c_start..c_end]."""
        for c in range(c_start, c_end + 1):
            if c == c_start:
                self._clear_bits(c, row, E_BIT)
            elif c == c_end:
                self._clear_bits(c, row, W_BIT)
            else:
                self._clear_bits(c, row, E_BIT | W_BIT)

    def hline(self, c0: int, c1: int, row: int, color: str = BORDER, priority: int = 1) -> None:
        if c1 <= c0:
            return
        self._add_bits(c0, row, E_BIT, color, priority)
        for c in range(c0 + 1, c1):
            self._add_bits(c, row, W_BIT | E_BIT, color, priority)
        self._add_bits(c1, row, W_BIT, color, priority)

    def vline(self, col: int, r0: int, r1: int, color: str = BORDER, priority: int = 1) -> None:
        if r1 <= r0:
            return
        self._add_bits(col, r0, S_BIT, color, priority)
        for r in range(r0 + 1, r1):
            self._add_bits(col, r, N_BIT | S_BIT, color, priority)
        self._add_bits(col, r1, N_BIT, color, priority)

    def fill_box(self, c0: float, r0: float, c1: float, r1: float, fill: str = SURFACE, opacity: float = 1.0) -> None:
        x = self.cx(c0)
        y = self.cy(r0)
        w = self.cx(c1) - x
        h = self.cy(r1) - y
        self._fills.append(RectFill(x=x, y=y, w=w, h=h, fill=fill, opacity=opacity))

    def box(
        self,
        c0: int,
        r0: int,
        c1: int,
        r1: int,
        *,
        border: str = BORDER,
        priority: int = 1,
        fill: str | None = None,
        tag: str | None = None,
        tag_color: str = GREEN,
        title: str | None = None,
        title_color: str = BRIGHT,
        right_label: str | None = None,
        right_color: str = MUTED,
        title_size: float = FONT_SIZE,
    ) -> None:
        if fill is not None:
            self.fill_box(c0, r0, c1, r1, fill=fill)

        self.hline(c0, c1, r0, color=border, priority=priority)
        self.hline(c0, c1, r1, color=border, priority=priority)
        self.vline(c0, r0, r1, color=border, priority=priority)
        self.vline(c1, r0, r1, color=border, priority=priority)

        if tag or title:
            cursor = float(c0 + 2)
            start_col = cursor
            scale = title_size / FONT_SIZE
            if tag:
                self.text(cursor, r0, tag, color=tag_color, bold=True, size=title_size)
                cursor += len(tag) * scale * 1.03 + 1.0
            if title:
                self.text(cursor, r0, title, color=title_color, bold=True, size=title_size)
                cursor += len(title) * scale * 1.03

            clear_start = max(c0 + 1, int(math.floor(start_col)) - 1)
            clear_end = min(c1 - 1, int(math.ceil(cursor)) + 1)
            self._carve_hspan(r0, clear_start, clear_end)

        if right_label:
            r_size = 11.5
            r_cols = len(right_label) * (r_size / FONT_SIZE) * 1.04
            r_anchor = c1 - 2
            clear_start = max(c0 + 1, int(math.floor(r_anchor - r_cols)) - 1)
            clear_end = c1 - 1
            self._carve_hspan(r0, clear_start, clear_end)
            self.text(r_anchor, r0, right_label, color=right_color, align="right", size=r_size)

    def divider(self, c0: int, c1: int, row: int, color: str = BORDER, priority: int = 1) -> None:
        self.hline(c0, c1, row, color=color, priority=priority)

    # -- Crisp geometric connectors & status glyphs --------------------------

    def arrow_down(self, col: int, r_start: int, r_end: int, color: str = BORDER_ACCENT) -> None:
        x = self.cx(col)
        y_top = self.cy(r_start)
        y_tip = self.cy(r_end) - 1.5
        y_shaft_end = y_tip - 5.2
        self._vectors.append(
            f'<line x1="{x:.2f}" y1="{y_top:.2f}" x2="{x:.2f}" y2="{y_shaft_end:.2f}" '
            f'stroke="{color}" stroke-width="1.2"/>'
        )
        self._vectors.append(
            f'<polygon points="{x:.2f},{y_tip:.2f} {x - 3.5:.2f},{y_tip - 5.8:.2f} '
            f'{x + 3.5:.2f},{y_tip - 5.8:.2f}" fill="{color}"/>'
        )

    def arrow_right(self, c_start: int, c_end: int, row: int, color: str = BORDER_ACCENT) -> None:
        y = self.cy(row)
        x_left = self.cx(c_start)
        x_tip = self.cx(c_end) - 1.5
        x_shaft_end = x_tip - 5.0
        if x_shaft_end > x_left:
            self._vectors.append(
                f'<line x1="{x_left:.2f}" y1="{y:.2f}" x2="{x_shaft_end:.2f}" y2="{y:.2f}" '
                f'stroke="{color}" stroke-width="1.2"/>'
            )
        self._vectors.append(
            f'<polygon points="{x_tip:.2f},{y:.2f} {x_tip - 5.6:.2f},{y - 3.3:.2f} '
            f'{x_tip - 5.6:.2f},{y + 3.3:.2f}" fill="{color}"/>'
        )

    def glyph(self, col: int, row: int, kind: str, color: str) -> None:
        """Draw a crisp cell-centered status glyph (●, ○, ▸, ✓) without font fallback drift."""
        cx = self.cx(col)
        cy = self.cy(row)
        if kind == "dot":
            self._vectors.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3.1" fill="{color}"/>')
        elif kind == "ring":
            self._vectors.append(
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="2.8" fill="none" stroke="{color}" stroke-width="1.35"/>'
            )
        elif kind == "tri":
            self._vectors.append(
                f'<polygon points="{cx - 2.3:.2f},{cy - 3.5:.2f} {cx + 3.2:.2f},{cy:.2f} '
                f'{cx - 2.3:.2f},{cy + 3.5:.2f}" fill="{color}"/>'
            )
        elif kind == "check":
            self._vectors.append(
                f'<polyline points="{cx - 3.2:.2f},{cy + 0.2:.2f} {cx - 0.8:.2f},{cy + 2.8:.2f} '
                f'{cx + 3.6:.2f},{cy - 3.0:.2f}" fill="none" stroke="{color}" '
                f'stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        else:
            raise ValueError(f"Unknown glyph kind: {kind}")
        self._record_occupancy(row, float(col), float(col + 1), f"glyph:{kind}")

    # -- ASCII block bars (█ ▓ ░) on exact cell grid -------------------------

    def _pat_id(self, kind: str, color: str) -> str:
        return f"p-{kind}-{color.lstrip('#')}"

    def bar(
        self,
        col: int,
        row: int,
        width_cells: int,
        ratio: float,
        color: str,
        *,
        track_color: str = BORDER,
        force_min_sliver: bool = True,
    ) -> None:
        """Render an exact-cell ASCII block bar using █ (solid), ▓ (medium dither), ░ (light dither)."""
        clamped = max(0.0, min(1.0, ratio))
        exact = clamped * width_cells
        full = int(exact)
        frac = exact - full
        has_med = False
        if full < width_cells and (frac >= 0.22 or (force_min_sliver and clamped > 0.0 and full == 0)):
            has_med = True

        self._light_patterns.add(track_color)
        if has_med:
            self._med_patterns.add(color)

        bar_h = 10.6
        y = self.cy(row) - bar_h / 2.0
        x_start = self.x0(col)

        if full > 0:
            w_full = full * CELL_W
            self._vectors.append(
                f'<rect x="{x_start:.2f}" y="{y:.2f}" width="{w_full:.2f}" height="{bar_h:.2f}" '
                f'fill="{color}" opacity="0.94"/>'
            )

        med_end = full
        if has_med:
            x_med = self.x0(col + full)
            self._vectors.append(
                f'<rect x="{x_med:.2f}" y="{y:.2f}" width="{CELL_W:.2f}" height="{bar_h:.2f}" '
                f'fill="url(#{self._pat_id("med", color)})"/>'
            )
            med_end = full + 1

        rem = width_cells - med_end
        if rem > 0:
            x_rem = self.x0(col + med_end)
            w_rem = rem * CELL_W
            self._vectors.append(
                f'<rect x="{x_rem:.2f}" y="{y:.2f}" width="{w_rem:.2f}" height="{bar_h:.2f}" '
                f'fill="url(#{self._pat_id("light", track_color)})"/>'
            )

        self._record_occupancy(row, float(col), float(col + width_cells), f"bar:{ratio:.2f}")

    # -- Cell-aligned text with collision checking ---------------------------

    def _record_occupancy(self, row: int, c_start: float, c_end: float, label: str) -> None:
        spans = self._row_occupancy.setdefault(row, [])
        for s0, s1, prev in spans:
            if c_start < s1 - 0.05 and c_end > s0 + 0.05:
                raise AssertionError(
                    f"[{self.title}] Row {row} collision: '{label}' [{c_start:.1f},{c_end:.1f}] "
                    f"overlaps '{prev}' [{s0:.1f},{s1:.1f}]"
                )
        spans.append((c_start, c_end, label))

    def text(
        self,
        col: float,
        row: int,
        s: str,
        *,
        color: str = TEXT,
        bold: bool = False,
        align: str = "left",
        size: float = FONT_SIZE,
        opacity: float = 1.0,
    ) -> None:
        if not s:
            return
        scale = size / FONT_SIZE
        span_cols = len(s) * scale
        if align == "left":
            c0, c1 = col, col + span_cols
        elif align == "right":
            c0, c1 = col - span_cols, col
        elif align == "center":
            c0, c1 = col - span_cols / 2.0, col + span_cols / 2.0
        else:
            raise ValueError(f"Unknown align: {align}")

        if c0 < -0.5 or c1 > self.cols + 0.5:
            raise AssertionError(
                f"[{self.title}] Row {row} text '{s}' [{c0:.1f},{c1:.1f}] exceeds canvas [0,{self.cols}]"
            )
        self._record_occupancy(row, c0, c1, s)
        self._texts.append(
            TextSpan(
                col=col,
                row=row,
                text=s,
                color=color,
                bold=bold,
                align=align,
                size=size,
                opacity=opacity,
            )
        )

    # -- SVG serialization ---------------------------------------------------

    def _render_box_paths(self) -> list[str]:
        h_segs: dict[str, list[tuple[float, float, float]]] = {}
        v_segs: dict[str, list[tuple[float, float, float]]] = {}

        for r in range(self.rows):
            y = self.cy(r)
            c = 0
            while c < self.cols:
                cell = self._box.get((r, c))
                if cell and (cell[0] & (E_BIT | W_BIT)):
                    mask, color, _ = cell
                    x_start = self.x0(c) if (mask & W_BIT) else self.cx(c)
                    x_end = self.x0(c + 1) if (mask & E_BIT) else self.cx(c)
                    while (mask & E_BIT) and c + 1 < self.cols:
                        nxt = self._box.get((r, c + 1))
                        if nxt and (nxt[0] & W_BIT) and nxt[1] == color:
                            c += 1
                            mask = nxt[0]
                            x_end = self.x0(c + 1) if (mask & E_BIT) else self.cx(c)
                        else:
                            break
                    h_segs.setdefault(color, []).append((y, x_start, x_end))
                c += 1

        for c in range(self.cols):
            x = self.cx(c)
            r = 0
            while r < self.rows:
                cell = self._box.get((r, c))
                if cell and (cell[0] & (N_BIT | S_BIT)):
                    mask, color, _ = cell
                    y_start = self.y0(r) if (mask & N_BIT) else self.cy(r)
                    y_end = self.y0(r + 1) if (mask & S_BIT) else self.cy(r)
                    while (mask & S_BIT) and r + 1 < self.rows:
                        nxt = self._box.get((r + 1, c))
                        if nxt and (nxt[0] & N_BIT) and nxt[1] == color:
                            r += 1
                            mask = nxt[0]
                            y_end = self.y0(r + 1) if (mask & S_BIT) else self.cy(r)
                        else:
                            break
                    v_segs.setdefault(color, []).append((x, y_start, y_end))
                r += 1

        paths: list[str] = []
        all_colors = sorted(set(h_segs.keys()) | set(v_segs.keys()))
        for color in all_colors:
            cmds: list[str] = []
            for y, x0, x1 in h_segs.get(color, []):
                cmds.append(f"M{x0:.2f},{y:.2f}H{x1:.2f}")
            for x, y0, y1 in v_segs.get(color, []):
                cmds.append(f"M{x:.2f},{y0:.2f}V{y1:.2f}")
            if cmds:
                paths.append(
                    f'  <path d="{" ".join(cmds)}" fill="none" stroke="{color}" '
                    f'stroke-width="1.15" stroke-linecap="square"/>'
                )
        return paths

    def to_svg(self) -> str:
        lines: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {self.width:.1f} {self.height:.1f}" '
            f'width="{self.width:.0f}" height="{self.height:.0f}" role="img" '
            f'aria-label="{escape(self.title)}">',
            f"  <title>{escape(self.title)}</title>",
            f"  <desc>{escape(self.desc)}</desc>",
        ]

        if self._med_patterns or self._light_patterns:
            lines.append("  <defs>")
            for color in sorted(self._light_patterns):
                pid = self._pat_id("light", color)
                lines.append(
                    f'    <pattern id="{pid}" width="4" height="4" patternUnits="userSpaceOnUse">'
                    f'<rect x="0.5" y="0.5" width="1.2" height="1.2" fill="{color}" opacity="0.90"/>'
                    f'<rect x="2.5" y="2.5" width="1.2" height="1.2" fill="{color}" opacity="0.90"/>'
                    f"</pattern>"
                )
            for color in sorted(self._med_patterns):
                pid = self._pat_id("med", color)
                lines.append(
                    f'    <pattern id="{pid}" width="4" height="4" patternUnits="userSpaceOnUse">'
                    f'<rect x="0" y="0" width="2" height="2" fill="{color}" opacity="0.72"/>'
                    f'<rect x="2" y="2" width="2" height="2" fill="{color}" opacity="0.72"/>'
                    f'<rect x="2" y="0" width="2" height="2" fill="{color}" opacity="0.20"/>'
                    f'<rect x="0" y="2" width="2" height="2" fill="{color}" opacity="0.20"/>'
                    f"</pattern>"
                )
            lines.append("  </defs>")

        lines.append(
            f'  <rect x="0.5" y="0.5" width="{self.width - 1:.1f}" height="{self.height - 1:.1f}" '
            f'rx="8" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>'
        )

        for rf in self._fills:
            op = f' opacity="{rf.opacity:.2f}"' if rf.opacity < 0.999 else ""
            rx = f' rx="{rf.rx:.1f}"' if rf.rx > 0 else ""
            lines.append(
                f'  <rect x="{rf.x:.2f}" y="{rf.y:.2f}" width="{rf.w:.2f}" '
                f'height="{rf.h:.2f}" fill="{rf.fill}"{rx}{op}/>'
            )

        lines.extend(self._render_box_paths())

        for v in self._vectors:
            lines.append(f"  {v}")

        lines.append(f'  <g font-family="{escape(FONT_FAMILY)}" font-size="{FONT_SIZE:.1f}">')
        for sp in self._texts:
            x = self.x0(sp.col)
            y = self.baseline(sp.row, sp.size)
            attrs = [f'x="{x:.2f}"', f'y="{y:.2f}"', f'fill="{sp.color}"']
            if abs(sp.size - FONT_SIZE) > 0.05:
                attrs.append(f'font-size="{sp.size:.1f}"')
            if sp.bold:
                attrs.append('font-weight="600"')
            if sp.align == "right":
                attrs.append('text-anchor="end"')
            elif sp.align == "center":
                attrs.append('text-anchor="middle"')
            if sp.opacity < 0.999:
                attrs.append(f'opacity="{sp.opacity:.2f}"')
            lines.append(f'    <text {" ".join(attrs)}>{escape(sp.text)}</text>')
        lines.append("  </g>")
        lines.append("</svg>")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Visual 1: docs/assets/architecture.svg
# ---------------------------------------------------------------------------

def build_architecture_svg() -> TuiCanvas:
    c = TuiCanvas(
        cols=COLS,
        rows=32,
        title="photon2 — IPC-PHOTON v1 System Architecture",
        desc=(
            "Four-layer IPC-PHOTON v1 architecture: CanonicalPrefixCompiler, "
            "3-Tier ImplicitRadixCache, Fork-on-Query CoW Scratchpad, and "
            "HybridPHOTONRouter & Gateway."
        ),
    )

    # ── LAYER 1: CanonicalPrefixCompiler (rows 0..7) ────────────────────────
    c.box(
        0, 0, 111, 7,
        border=BORDER_ACCENT,
        fill=SURFACE_ALT,
        tag="[L1]",
        tag_color=GREEN,
        title="CanonicalPrefixCompiler",
        right_label="Static -> Volatile · Gemini 4 Isomorphic",
        right_color=MUTED,
    )

    c.box(2, 2, 22, 5, border=BORDER, fill=SURFACE, tag="Z1", tag_color=SOFT, title="Config", title_size=12.0)
    c.text(4, 3, "thinking_level", color=TEXT, size=12.0)
    c.text(4, 4, "root namespace", color=MUTED, size=11.5)

    c.arrow_right(23, 25, 3, color=BORDER_ACCENT)

    c.box(25, 2, 49, 5, border=BORDER, fill=SURFACE, tag="Z2", tag_color=SOFT, title="Sorted Tools", title_size=12.0)
    c.text(27, 3, "defer_loading + MCP", color=TEXT, size=12.0)
    c.text(27, 4, "pinned uncompressed", color=MUTED, size=11.5)

    c.arrow_right(50, 52, 3, color=BORDER_ACCENT)

    c.box(52, 2, 83, 5, border=BORDER, fill=SURFACE, tag="Z3", tag_color=GREEN, title="Static System + Docs", title_size=12.0)
    c.text(54, 3, "canonical docs + ledger", color=TEXT, size=12.0)
    c.text(54, 4, "append-only, immutable", color=GREEN, size=11.5)

    c.arrow_right(84, 86, 3, color=BORDER_ACCENT)

    c.box(86, 2, 109, 5, border=BORDER, fill=SURFACE, tag="Z4", tag_color=SOFT, title="Volatile Query", title_size=12.0)
    c.text(88, 3, "active query + schema", color=TEXT, size=12.0)
    c.text(88, 4, "recomputed fresh tail", color=SOFT, size=11.5)

    # L1 invariant bar (row 6)
    c.glyph(3, 6, "tri", GREEN)
    c.text(5, 6, "Strict left-aligned chunking (offset 0)", color=TEXT, size=11.5)
    c.text(47, 6, "·", color=DIM, size=11.5)
    c.text(50, 6, "Floor:", color=MUTED, size=11.5)
    c.text(57, 6, "4,096 tok", color=BRIGHT, bold=True, size=11.5)
    c.text(68, 6, "·", color=DIM, size=11.5)
    c.text(71, 6, "Trailing window:", color=MUTED, size=11.5)
    c.text(88, 6, "2,050 tok", color=GREEN, bold=True, size=11.5)

    # Connector L1 -> L2 (row 8)
    c.arrow_down(55, 7, 9, color=GREEN)
    c.text(58, 8, "rolling BLAKE2b-128 block hashes (immutable radix chain)", color=MUTED, size=11.5)

    # ── LAYER 2: 3-Tier ImplicitRadixCache (rows 9..16) ─────────────────────
    c.box(
        0, 9, 111, 16,
        border=BORDER_ACCENT,
        fill=SURFACE_ALT,
        tag="[L2]",
        tag_color=GREEN,
        title="3-Tier ImplicitRadixCache",
        right_label="Read-Only Tree · VRAM -> RAM -> NVMe",
        right_color=MUTED,
    )

    c.box(
        2, 11, 36, 15,
        border=BORDER, fill=SURFACE,
        tag="T0", tag_color=GREEN, title="VRAM Semigroup", title_size=12.0,
        right_label="~300x", right_color=GREEN,
    )
    c.text(4, 12, "Zero-Breaker Convex Hull", color=TEXT, size=11.5)
    c.text(4, 13, "Causal Welford  Δ_DC = 0", color=GREEN, size=11.5)
    c.text(4, 14, "Mass-conserving + pinned sinks", color=MUTED, size=11.5)

    c.arrow_right(37, 39, 13, color=BORDER_ACCENT)

    c.box(
        39, 11, 72, 15,
        border=BORDER, fill=SURFACE,
        tag="T1", tag_color=BRIGHT, title="RAM Hot Tier", title_size=12.0,
        right_label="24h TTL", right_color=SOFT,
    )
    c.text(41, 12, "Evicted compressed prefixes", color=TEXT, size=11.5)
    c.text(41, 13, "64-bit Byte-Engram postings", color=BRIGHT, size=11.5)
    c.text(41, 14, "Seekable recurrent milestones", color=MUTED, size=11.5)

    c.arrow_right(73, 75, 13, color=BORDER_ACCENT)

    c.box(
        75, 11, 109, 15,
        border=BORDER, fill=SURFACE,
        tag="T2", tag_color=SOFT, title="NVMe SSD Cold", title_size=12.0,
        right_label="2.46x", right_color=GREEN,
    )
    c.text(77, 12, "AES-256-GCM encrypted blocks", color=TEXT, size=11.5)
    c.text(77, 13, "Asymmetric k8v4 (INT8-K/INT4-V)", color=BRIGHT, size=11.5)
    c.text(77, 14, "Pre-RoPE order-free reuse", color=MUTED, size=11.5)

    # Connector L2 -> L3 (row 17)
    c.arrow_down(55, 16, 18, color=GREEN)
    c.text(58, 17, "Copy-on-Write QueryScratchpad (0 shared-prefix mutation)", color=MUTED, size=11.5)

    # ── LAYER 3: Fork-on-Query CoW Scratchpad (rows 18..24) ─────────────────
    c.box(
        0, 18, 111, 24,
        border=BORDER_ACCENT,
        fill=SURFACE_ALT,
        tag="[L3]",
        tag_color=GREEN,
        title="Fork-on-Query CoW Scratchpad",
        right_label="Dynamic Raw Restore · 0 Weight Mutations",
        right_color=GREEN,
    )

    c.box(2, 20, 26, 23, border=BORDER, fill=SURFACE, tag="1", tag_color=SOFT, title="Byte-Engram 2-Hop", title_size=12.0)
    c.text(4, 21, "64-bit UTF-8 n-grams", color=TEXT, size=11.5)
    c.text(4, 22, "IDF + proximity boost", color=MUTED, size=11.5)

    c.arrow_right(27, 29, 21, color=BORDER_ACCENT)

    c.box(29, 20, 53, 23, border=BORDER, fill=SURFACE, tag="2", tag_color=SOFT, title="Boundary Guards", title_size=12.0)
    c.text(31, 21, "Block-0 sink pin", color=TEXT, size=11.5)
    c.text(31, 22, "+ right-neighbor guard", color=MUTED, size=11.5)

    c.arrow_right(54, 56, 21, color=BORDER_ACCENT)

    c.box(56, 20, 81, 23, border=BORDER, fill=SURFACE, tag="3", tag_color=SOFT, title="Inclusion-Exclusion", title_size=12.0)
    c.text(58, 21, "Exact mass subtraction", color=TEXT, size=11.5)
    c.text(58, 22, "async k8v4 raw restore", color=MUTED, size=11.5)

    c.arrow_right(82, 84, 21, color=GREEN)

    c.box(84, 20, 109, 23, border=BORDER, fill=SURFACE, tag="4", tag_color=GREEN, title="Joint SDPA", title_size=12.0)
    c.text(86, 21, "Restored + Semigroup KV", color=TEXT, size=11.5)
    c.text(86, 22, "over frozen weights", color=GREEN, size=11.5)

    # Connector L3 -> L4 (row 25)
    c.arrow_down(55, 24, 26, color=GREEN)
    c.text(58, 25, "routing gate: turn delta Δ, fan-out graph & privacy guard", color=MUTED, size=11.5)

    # ── LAYER 4: HybridPHOTONRouter & Gateway (rows 26..31) ─────────────────
    c.box(
        0, 26, 111, 31,
        border=BORDER_ACCENT,
        fill=SURFACE_ALT,
        tag="[L4]",
        tag_color=GREEN,
        title="HybridPHOTONRouter & Gateway",
        right_label="Cost & TPM Arbitrage · photon2 serve",
        right_color=MUTED,
    )

    c.glyph(3, 28, "tri", GREEN)
    c.text(5, 28, "Local Deflection", color=BRIGHT, bold=True, size=12.0)
    c.text(5, 29, "< 2,050 tok snap-back · 0 TPM", color=MUTED, size=11.5)

    c.vline(38, 27, 30, color=BORDER)
    c.glyph(40, 28, "tri", GREEN)
    c.text(42, 28, "TPM-Free Parallel Fan-Out", color=BRIGHT, bold=True, size=12.0)
    c.text(42, 29, "N local workers -> ledger append", color=MUTED, size=11.5)

    c.vline(75, 27, 30, color=BORDER)
    c.glyph(77, 28, "tri", GREEN)
    c.text(79, 28, "Gemini 4 Cloud Escalation", color=BRIGHT, bold=True, size=12.0)
    c.text(79, 29, "frontier synthesis @ ", color=MUTED, size=11.5)
    c.text(97.8, 29, "95% cached", color=GREEN, size=11.5)

    return c


# ---------------------------------------------------------------------------
# Visual 2: docs/assets/benchmark-smollm2.svg
# ---------------------------------------------------------------------------

def build_benchmark_smollm2_svg() -> TuiCanvas:
    c = TuiCanvas(
        cols=COLS,
        rows=19,
        title="photon2 — Real Pretrained HF Validation (SmolLM2-135M-Instruct)",
        desc=(
            "Measured validation on frozen SmolLM2-135M-Instruct (30L GQA, bfloat16, Apple M1 CPU): "
            "metrics table plus Warm TTFT and KL divergence ASCII bar charts."
        ),
    )

    # ── Table Box (rows 0..7) ───────────────────────────────────────────────
    c.box(
        0, 0, 111, 7,
        border=BORDER_ACCENT,
        fill=SURFACE_ALT,
        tag="[SmolLM2-135M-Instruct]",
        tag_color=GREEN,
        title="Frozen HF Validation",
        right_label="30L GQA · bfloat16 · Apple M1 CPU",
        right_color=MUTED,
        title_size=12.5,
    )
    c.fill_box(0, 0, 111, 2, fill=SURFACE)
    c.divider(0, 111, 2, color=BORDER_ACCENT)

    headers = [
        (2, "Arm", "left"),
        (33, "BlkRec", "right"),
        (44, "Cos", "right"),
        (54, "KL(nats)", "right"),
        (62, "Top-1", "right"),
        (71, "GenAgr", "right"),
        (78, "Ans", "right"),
        (92, "Warm TTFT", "right"),
        (100, "Skip", "right"),
        (110, "Zero-Brk", "right"),
    ]
    for col_x, label, align in headers:
        c.text(col_x, 1, label, color=MUTED, bold=True, align=align, size=12.0)

    table_rows = [
        (
            "full_kv_exact", SOFT, False,
            ("1.00", SOFT), ("1.00000", SOFT), ("0.0000", SOFT), ("1.00", SOFT),
            ("1.00", SOFT), ("3/3", TEXT), ("14,315.5 ms", MUTED), ("0.0%", DIM), ("—", DIM),
        ),
        (
            "compressed_only (k=0)", MUTED, False,
            ("0.00", DIM), ("0.99207", MUTED), ("1.2259", MUTED), ("0.00", DIM),
            ("0.02", DIM), ("0/3", DIM), ("935.2 ms", SOFT), ("91.8%", SOFT), ("0/23,040", SOFT),
        ),
        (
            "fork_on_query_k4", BRIGHT, True,
            ("1.00", GREEN), ("0.99831", TEXT), ("0.4943", TEXT), ("1.00", GREEN),
            ("0.92", TEXT), ("2/3", TEXT), ("892.2 ms", GREEN), ("91.8%", GREEN), ("0/23,040", GREEN),
        ),
        (
            "fork_on_query_k8", GREEN, True,
            ("1.00", GREEN), ("0.99920", GREEN), ("0.0666", GREEN), ("1.00", GREEN),
            ("0.92", BRIGHT), ("2/3", BRIGHT), ("1,541.7 ms", BRIGHT), ("91.8%", GREEN), ("0/23,040", GREEN),
        ),
    ]

    # Subtle monochrome-green wash cleanly framing only the winning k8 row (row 6)
    c.fill_box(0, 5.5, 111, 7, fill=SURFACE_HI, opacity=0.95)

    for idx, row_data in enumerate(table_rows):
        r = 3 + idx
        arm_name, arm_col, arm_bold, *vals = row_data
        c.text(2, r, arm_name, color=arm_col, bold=arm_bold, size=12.0)
        col_positions = [33, 44, 54, 62, 71, 78, 92, 100, 110]
        for (val_txt, val_col), cx_right in zip(vals, col_positions):
            is_hi = arm_bold and val_col in (GREEN, BRIGHT)
            c.text(cx_right, r, val_txt, color=val_col, bold=is_hi, align="right", size=12.0)

    # ── Side-by-side Bar Charts (rows 9..18) ────────────────────────────────
    c.box(
        0, 9, 54, 18,
        border=BORDER,
        fill=SURFACE_ALT,
        tag="[TTFT]",
        tag_color=GREEN,
        title="Warm Latency (ms)",
        right_label="lower is faster",
        right_color=MUTED,
        title_size=12.5,
    )

    ttft_bars = [
        ("full_kv_exact",    14315.5 / 14315.5, DIM,   "14,315.5", " 1.0x", MUTED),
        ("fork_on_query_k8",  1541.7 / 14315.5, TEXT,  " 1,541.7", " 9.3x", BRIGHT),
        ("compressed_only",    935.2 / 14315.5, DIM,   "   935.2", "15.3x", MUTED),
        ("fork_on_query_k4",   892.2 / 14315.5, GREEN, "   892.2", "16.0x", GREEN),
    ]
    for i, (label, ratio, bar_col, ms_str, mult_str, txt_col) in enumerate(ttft_bars):
        r = 11 + i
        is_win = bar_col == GREEN
        c.text(2, r, label, color=BRIGHT if is_win else (TEXT if bar_col == TEXT else MUTED), size=11.5, bold=is_win)
        c.bar(19, r, 18, ratio, bar_col)
        c.text(46, r, ms_str, color=txt_col, align="right", size=11.5, bold=is_win)
        c.text(53, r, mult_str, color=txt_col, align="right", size=11.5, bold=(bar_col in (GREEN, TEXT)))

    c.hline(1, 53, 16, color=BORDER)
    c.glyph(2, 17, "tri", GREEN)
    c.text(4, 17, "91.8% prefix skipped · 16.0x faster warm TTFT at k4", color=MUTED, size=11.5)

    c.box(
        57, 9, 111, 18,
        border=BORDER,
        fill=SURFACE_ALT,
        tag="[KL]",
        tag_color=GREEN,
        title="Divergence (nats)",
        right_label="lower is closer",
        right_color=MUTED,
        title_size=12.5,
    )

    kl_bars = [
        ("compressed_only",  1.2259 / 1.2259, DIM,   "1.2259", " miss", MUTED),
        ("fork_on_query_k4", 0.4943 / 1.2259, SOFT,  "0.4943", " 2.5x", TEXT),
        ("fork_on_query_k8", 0.0666 / 1.2259, GREEN, "0.0666", "18.4x", GREEN),
        ("full_kv_exact",    0.0000 / 1.2259, DIM,   "0.0000", "exact", SOFT),
    ]
    for i, (label, ratio, bar_col, kl_str, mult_str, txt_col) in enumerate(kl_bars):
        r = 11 + i
        is_win = bar_col == GREEN
        c.text(59, r, label, color=BRIGHT if is_win else (TEXT if bar_col == SOFT else MUTED), size=11.5, bold=is_win)
        c.bar(76, r, 18, ratio, bar_col, force_min_sliver=(ratio > 0))
        c.text(102, r, kl_str, color=txt_col, align="right", size=11.5, bold=is_win)
        c.text(110, r, mult_str, color=txt_col, align="right", size=11.5, bold=is_win)

    c.hline(58, 110, 16, color=BORDER)
    c.glyph(59, 17, "check", GREEN)
    c.text(61, 17, "18.4x lower KL at k8 · 0 / 23,040 Zero-Breaker checks", color=MUTED, size=11.5)

    return c


# ---------------------------------------------------------------------------
# Visual 3: docs/assets/benchmark-hybrid-c11.svg
# ---------------------------------------------------------------------------

def build_benchmark_hybrid_c11_svg() -> TuiCanvas:
    c = TuiCanvas(
        cols=COLS,
        rows=20,
        title="photon2 — Cloud Arbitrage & Portable C11 Kernel Benchmarks",
        desc=(
            "Side-by-side TUI benchmark comparison: Cloud Caching & TPM Arbitrage "
            "(photon2 eval + live Gemini/OpenRouter runs) and Portable C11 vs NumPy kernels."
        ),
    )

    # ── LEFT PANE: Cloud Caching & TPM Arbitrage (cols 0..54, rows 0..19) ──
    c.box(
        0, 0, 54, 19,
        border=BORDER_ACCENT,
        fill=SURFACE_ALT,
        tag="[CLOUD]",
        tag_color=GREEN,
        title="Caching & TPM Arbitrage",
    )

    c.glyph(2, 2, "ring", MUTED)
    c.text(4, 2, "Naive RAG (cloud-only)", color=SOFT, bold=True, size=12.0)
    c.text(53, 2, "8 cloud · 0 local", color=MUTED, align="right", size=11.5)

    c.text(4, 3, "Cache Hit", color=MUTED, size=11.5)
    c.bar(15, 3, 20, 0.0, DIM, force_min_sliver=False)
    c.text(53, 3, "0.0%", color=MUTED, align="right", size=11.5)

    c.text(4, 4, "TPM Bill", color=MUTED, size=11.5)
    c.bar(15, 4, 20, 1.0, DIM)
    c.text(53, 4, "52,475 tok", color=SOFT, align="right", size=11.5)

    c.text(4, 5, "Est Cost", color=MUTED, size=11.5)
    c.bar(15, 5, 20, 1.0, DIM)
    c.text(53, 5, "$0.1312", color=SOFT, align="right", size=11.5)

    c.glyph(2, 7, "dot", GREEN)
    c.text(4, 7, "PHOTON2 Hybrid Ledger", color=BRIGHT, bold=True, size=12.0)
    c.text(53, 7, "3 cloud + 5 local", color=TEXT, align="right", size=11.5)

    c.text(4, 8, "Cache Hit", color=MUTED, size=11.5)
    c.bar(15, 8, 20, 0.521, GREEN)
    c.text(53, 8, "52.1%", color=GREEN, bold=True, align="right", size=11.5)

    c.text(4, 9, "TPM Bill", color=MUTED, size=11.5)
    c.bar(15, 9, 20, 22487 / 52475, GREEN)
    c.text(45, 9, "22,487", color=TEXT, align="right", size=11.5)
    c.text(53, 9, "-57.2%", color=GREEN, bold=True, align="right", size=11.5)

    c.text(4, 10, "Est Cost", color=MUTED, size=11.5)
    c.bar(15, 10, 20, 0.0284 / 0.1312, GREEN)
    c.text(45, 10, "$0.0284", color=TEXT, align="right", size=11.5)
    c.text(53, 10, "-78.3%", color=GREEN, bold=True, align="right", size=11.5)

    c.divider(0, 54, 12, color=BORDER)
    c.text(2, 13, "LIVE VERIFIED CLOUD CACHE RUNS", color=SOFT, bold=True, size=11.5)

    c.glyph(2, 14, "tri", GREEN)
    c.text(4, 14, "Gemini 3.5 Flash-Lite", color=BRIGHT, size=11.5)
    c.text(53, 14, "10,202 / 12,880 tok", color=MUTED, align="right", size=11.5)
    c.bar(4, 15, 36, 0.792, GREEN)
    c.text(53, 15, "79.2% hit", color=GREEN, bold=True, align="right", size=11.5)

    c.glyph(2, 17, "tri", GREEN)
    c.text(4, 17, "OpenRouter Nemotron", color=BRIGHT, size=11.5)
    c.text(53, 17, "2.2x faster TTFT", color=TEXT, align="right", size=11.5)
    c.bar(4, 18, 36, 0.894, GREEN)
    c.text(53, 18, "89.4% hit", color=GREEN, bold=True, align="right", size=11.5)

    # ── RIGHT PANE: Portable C11 vs NumPy Kernels (cols 57..111, rows 0..19) ─
    c.box(
        57, 0, 111, 19,
        border=BORDER_ACCENT,
        fill=SURFACE_ALT,
        tag="[C11]",
        tag_color=GREEN,
        title="Portable Native Kernels",
        right_label="8 x 256 x 128",
        right_color=MUTED,
    )

    c.glyph(59, 2, "tri", GREEN)
    c.text(61, 2, "k8v4 + Pre-RoPE Codec", color=BRIGHT, bold=True, size=12.0)
    c.text(110, 2, "2.36x faster", color=GREEN, bold=True, align="right", size=12.0)

    c.text(61, 3, "NumPy", color=MUTED, size=11.5)
    c.bar(68, 3, 30, 1.0, DIM)
    c.text(110, 3, "2.96 ms", color=SOFT, align="right", size=11.5)

    c.text(61, 4, "C11", color=BRIGHT, bold=True, size=11.5)
    c.bar(68, 4, 30, 1.26 / 2.96, GREEN)
    c.text(110, 4, "1.26 ms", color=GREEN, bold=True, align="right", size=11.5)

    c.glyph(59, 6, "tri", GREEN)
    c.text(61, 6, "Semigroup Compact", color=BRIGHT, bold=True, size=12.0)
    c.text(110, 6, "7.38x faster", color=GREEN, bold=True, align="right", size=12.0)

    c.text(61, 7, "NumPy", color=MUTED, size=11.5)
    c.bar(68, 7, 30, 1.0, DIM)
    c.text(110, 7, "1.64 ms", color=SOFT, align="right", size=11.5)

    c.text(61, 8, "C11", color=BRIGHT, bold=True, size=11.5)
    c.bar(68, 8, 30, 0.22 / 1.64, GREEN)
    c.text(110, 8, "0.22 ms", color=GREEN, bold=True, align="right", size=11.5)

    c.divider(57, 111, 10, color=BORDER)
    c.text(59, 11, "FIDELITY, DENSITY & RETRIEVAL (photon2 bench)", color=SOFT, bold=True, size=11.5)

    c.glyph(59, 13, "check", GREEN)
    c.text(61, 13, "k8v4 vs BF16", color=BRIGHT, bold=True, size=11.5)
    c.text(79, 13, "2.462x", color=GREEN, bold=True, size=11.5)
    c.text(110, 13, "K cos=0.99999", color=TEXT, align="right", size=11.5)
    c.text(110, 14, "V cos=0.99528", color=MUTED, align="right", size=11.5)

    c.glyph(59, 15, "check", GREEN)
    c.text(61, 15, "Semigroup 512tok", color=BRIGHT, bold=True, size=11.5)
    c.text(79, 15, "504.1x", color=GREEN, bold=True, size=11.5)
    c.text(110, 15, "vs BF16 Full-KV", color=MUTED, align="right", size=11.5)
    c.text(110, 16, "0 / 4,096 Zero-Brk", color=GREEN, align="right", size=11.5)

    c.glyph(59, 17, "check", GREEN)
    c.text(61, 17, "Byte-Engram 128K", color=BRIGHT, bold=True, size=11.5)
    c.text(79, 17, "0.16 ms", color=GREEN, bold=True, size=11.5)
    c.text(110, 17, "query latency", color=MUTED, align="right", size=11.5)
    c.text(110, 18, "Top-1 needle hit", color=TEXT, align="right", size=11.5)

    return c


# ---------------------------------------------------------------------------
# Visual 4: docs/assets/gateway-tui.svg
# ---------------------------------------------------------------------------

def build_gateway_tui_svg() -> TuiCanvas:
    c = TuiCanvas(
        cols=COLS,
        rows=23,
        title="photon2 serve — Unified Gateway & Live Telemetry Console",
        desc=(
            "Minimal monochrome ASCII TUI console for photon2 serve showing KPI counters, "
            "drop-in HTTP API surface, 3-tier cache residency, and live routing readout."
        ),
    )

    # Top KPI Strip (4 equal cards, rows 0..4)
    kpis = [
        (0, 26, "LOCAL PREFIX HIT", "91.8%", "3-tier radix cache", GREEN),
        (28, 54, "CLOUD IMPLICIT HIT", "79.2%", "Gemini 4 Interactions", BRIGHT),
        (56, 83, "CLOUD TPM SAVED", "29,988", "-57.2% billed locally", BRIGHT),
        (85, 111, "COST ARBITRAGE", "-78.3%", "$0.0284 vs $0.1312", GREEN),
    ]
    for c0, c1, label, value, sub, accent in kpis:
        c.box(c0, 0, c1, 4, border=BORDER, fill=SURFACE)
        c.text(c0 + 2, 1, label, color=MUTED, size=11.0, bold=True)
        c.text(c0 + 2, 2, value, color=accent, size=16.0, bold=True)
        c.text(c0 + 2, 3, sub, color=MUTED, size=11.0)

    # Left pane: Drop-In HTTP Gateway Surface (rows 6..15)
    c.box(
        0, 6, 58, 15,
        border=BORDER_ACCENT,
        fill=SURFACE_ALT,
        tag="[API]",
        tag_color=GREEN,
        title="Unified Gateway Surface",
        right_label="SSE + JSON",
        right_color=MUTED,
    )

    routes = [
        ("GET",  GREEN, "/",                     "Live Telemetry Dashboard"),
        ("POST", SOFT,  "/v1beta/interactions",  "Gemini 4 Implicit + SSE"),
        ("POST", SOFT,  "/v1/chat/completions",  "OpenAI Drop-In + SSE"),
        ("POST", SOFT,  "/v1/fanout",            "TPM-Free N-Agent Fan-Out"),
        ("POST", SOFT,  "/v1/audit",             "4-Zone Cache-Bust Auditor"),
        ("GET",  GREEN, "/v1/cache/stats",       "JSON Cache & TPM Stats"),
        ("GET",  GREEN, "/metrics",              "Prometheus Exposition"),
    ]
    for idx, (method, m_col, path, role) in enumerate(routes):
        r = 8 + idx
        c.text(2, r, method, color=m_col, bold=True, size=11.5)
        c.text(8, r, path, color=BRIGHT, size=11.5)
        c.text(57, r, role, color=MUTED, align="right", size=11.5)

    # Right pane: 3-Tier Cache Residency & Active Backends (rows 6..15)
    c.box(
        60, 6, 111, 15,
        border=BORDER_ACCENT,
        fill=SURFACE_ALT,
        tag="[CACHE]",
        tag_color=GREEN,
        title="3-Tier Residency",
        right_label="Zero-Brk: 0",
        right_color=GREEN,
    )

    tiers = [
        ("T0 VRAM", "Semigroup", 0.80, GREEN, "~300x", GREEN),
        ("T1 RAM ", "Engram+MS", 0.50, TEXT,  "24h  ", BRIGHT),
        ("T2 NVMe", "k8v4 AES ", 0.30, SOFT,  "2.46x", SOFT),
    ]
    for idx, (t_name, t_sub, ratio, bar_col, badge, lbl_col) in enumerate(tiers):
        r = 8 + idx
        c.text(62, r, t_name, color=lbl_col, bold=True, size=11.5)
        c.text(71, r, t_sub, color=MUTED, size=11.0)
        c.bar(82, r, 19, ratio, bar_col)
        c.text(110, r, badge, color=lbl_col, bold=True, align="right", size=11.5)

    c.divider(60, 111, 11, color=BORDER)
    c.glyph(62, 12, "tri", GREEN)
    c.text(64, 12, "Local :", color=MUTED, size=11.5)
    c.text(72, 12, "llama.cpp · Ollama · MLX · vLLM · HF", color=TEXT, size=11.5)

    c.glyph(62, 13, "tri", SOFT)
    c.text(64, 13, "Cloud :", color=MUTED, size=11.5)
    c.text(72, 13, "Gemini 4 Interactions (95% cached)", color=TEXT, size=11.5)

    c.glyph(62, 14, "check", GREEN)
    c.text(64, 14, "State :", color=MUTED, size=11.5)
    c.text(72, 14, "Frozen weights · CoW Fork-on-Query", color=GREEN, size=11.5)

    # Bottom Pane: Sample Live Routing & Telemetry Feed (rows 17..22)
    c.box(
        0, 17, 111, 22,
        border=BORDER,
        fill=SURFACE_ALT,
        tag="[FEED]",
        tag_color=GREEN,
        title="Live Routing & Cache Readout",
        right_label="last 3 turns (sample)",
        right_color=MUTED,
    )

    feed_rows = [
        ("14:02:11", "POST /v1/chat/completions", "LOCAL ", GREEN,  "<2050 deflect ", "hit=91.8%", "tier=vram ", "0 cloud TPM"),
        ("14:02:14", "POST /v1/fanout",           "FANOUT", BRIGHT, "3x local -> 1x", "hit=89.4%", "tier=ram  ", "ledger +3  "),
        ("14:02:19", "POST /v1beta/interactions", "CLOUD ", TEXT,   "Gemini 4 synth", "hit=79.2%", "tier=cloud", "95% cached "),
    ]
    for idx, (ts, ep, mode, m_col, note, hit, tier, extra) in enumerate(feed_rows):
        r = 19 + idx
        c.text(2, r, ts, color=MUTED, size=11.5)
        c.text(12, r, ep, color=TEXT, size=11.5)
        c.glyph(39, r, "tri", GREEN if m_col == GREEN else SOFT)
        c.text(41, r, mode, color=m_col, bold=True, size=11.5)
        c.text(49, r, note, color=MUTED, size=11.5)
        c.text(66, r, hit, color=GREEN, bold=True, size=11.5)
        c.text(78, r, tier, color=SOFT, size=11.5)
        c.text(91, r, extra, color=TEXT, size=11.5)
        c.glyph(109, r, "check", GREEN)

    return c


# ---------------------------------------------------------------------------
# Visual 5: docs/assets/benchmark-multimodel.svg
# ---------------------------------------------------------------------------

def build_benchmark_multimodel_svg() -> TuiCanvas:
    c = TuiCanvas(
        cols=COLS,
        rows=19,
        title="photon2 — Multi-Model Apple M1 Validation, MLX 3B Proxy & KVA 75% Split Prefill",
        desc=(
            "Multi-model real pretrained validation on Apple M1 (Qwen2.5-0.5B MPS, "
            "Qwen3-0.6B MPS, SmolLM2-135M CPU), Path-B MLX-LM 3B Metal Proxy caching, "
            "and KVA 75% split cold prefill speedup."
        ),
    )

    # ── Top Box: Multi-Model Real Validation Table (rows 0..7) ──────────────
    c.box(
        0, 0, 111, 7,
        border=BORDER_ACCENT,
        fill=SURFACE_ALT,
        tag="[MULTI-MODEL]",
        tag_color=GREEN,
        title="Apple M1 Real Validation",
        right_label="bfloat16 · AES k8v4 · 0 Weight Drift",
        right_color=MUTED,
        title_size=12.5,
    )
    c.fill_box(0, 0, 111, 2, fill=SURFACE)
    c.divider(0, 111, 2, color=BORDER_ACCENT)

    headers = [
        (2, "Model", "left"),
        (20, "Arm", "left"),
        (34.0, "BlkRec", "right"),
        (42.0, "Cos", "right"),
        (59.8, "KL (vs comp)", "right"),
        (68.5, "Top-1", "right"),
        (80.5, "Needles", "right"),
        (98.8, "Warm TTFT", "right"),
        (110.0, "Zero-Brk", "right"),
    ]
    for col_x, label, align in headers:
        c.text(col_x, 1, label, color=MUTED, bold=True, align=align, size=11.5)

    # Highlight winning Qwen2.5-0.5B fork_k4 row cleanly below divider (row 3)
    c.fill_box(0, 2.0, 111, 3.5, fill=SURFACE_HI, opacity=0.95)

    rows_data = [
        (
            "Qwen2.5-0.5B (MPS)", GREEN, True,
            "fork_k4", GREEN, True,
            "1.00", "0.9913",
            "0.0357", GREEN, "(vs 11.06)",
            "1.00",
            "3/3", GREEN, True,
            "598 ms", GREEN, "5.0x", GREEN,
            "0/12,288",
        ),
        (
            "Qwen3-0.6B (MPS)", BRIGHT, True,
            "fork_k8", TEXT, False,
            "1.00", "0.9991",
            "0.0000", GREEN, "(vs 4.38)",
            "1.00",
            "2/3 (>1/3)", GREEN, False,
            "1,380 ms", TEXT, "2.7x", BRIGHT,
            "0/57,344",
        ),
        (
            "Qwen3-0.6B (MPS)", TEXT, False,
            "all_k8v4", SOFT, False,
            "1.00", "0.9996",
            "0.0000", GREEN, "",
            "1.00",
            "GenAgr 1.00", BRIGHT, False,
            "2,319 ms", SOFT, "1.6x", SOFT,
            "0/57,344",
        ),
        (
            "SmolLM2-135M (CPU)", BRIGHT, False,
            "fork_k4", TEXT, False,
            "1.00", "0.9983",
            "0.4943", TEXT, "(k8: 0.0666)",
            "1.00",
            "2/3", TEXT, False,
            "892 ms", GREEN, "16.0x", GREEN,
            "0/23,040",
        ),
    ]

    for idx, rdata in enumerate(rows_data):
        r = 3 + idx
        (
            model, m_col, m_bold,
            arm, a_col, a_bold,
            blk, cos,
            kl, kl_col, kl_note,
            top1,
            needles, n_col, n_bold,
            warm_ms, ms_col, mult, mult_col,
            zb,
        ) = rdata
        c.text(2, r, model, color=m_col, bold=m_bold, size=11.5)
        c.text(20, r, arm, color=a_col, bold=a_bold, size=11.5)
        c.text(34.0, r, blk, color=GREEN, bold=m_bold, align="right", size=11.5)
        c.text(42.0, r, cos, color=BRIGHT if m_bold else TEXT, bold=m_bold, align="right", size=11.5)
        c.text(50.5, r, kl, color=kl_col, bold=(kl_col == GREEN), align="right", size=11.5)
        if kl_note:
            c.text(51.3, r, kl_note, color=MUTED, size=10.5)
        c.text(68.5, r, top1, color=GREEN, bold=m_bold, align="right", size=11.5)
        c.text(80.5, r, needles, color=n_col, bold=n_bold, align="right", size=11.0)
        c.text(92.0, r, warm_ms, color=ms_col, bold=(ms_col == GREEN), align="right", size=11.5)
        c.text(98.8, r, mult, color=mult_col, bold=(mult_col == GREEN), align="right", size=11.5)
        c.text(110.0, r, zb, color=GREEN, align="right", size=11.5)

    # ── Bottom-Left Pane: MLX-LM 3B Metal Proxy (cols 0..54, rows 9..18) ───
    c.box(
        0, 9, 54, 18,
        border=BORDER,
        fill=SURFACE_ALT,
        tag="[PATH B]",
        tag_color=GREEN,
        title="MLX-LM 3B Metal Proxy",
        right_label="0 MB dl",
        right_color=MUTED,
        title_size=12.5,
    )

    c.glyph(2, 11, "tri", GREEN)
    c.text(4, 11, "Qwen2.5-Coder-3B-4bit", color=BRIGHT, bold=True, size=11.5)
    c.text(53, 11, "mlx_lm.server", color=MUTED, align="right", size=11.0)

    mlx_bars = [
        ("Turn 1 cold", 5846 / 5846, DIM,   "5,846 ms", "0.0%",  MUTED,  MUTED, False),
        ("Turn 2 warm",  557 / 5846, TEXT,  "  557 ms", "98.4%", BRIGHT, GREEN, False),
        ("Turn 3 warm",  388 / 5846, GREEN, "  388 ms", "98.8%", GREEN,  GREEN, True),
    ]
    for i, (label, ratio, bar_col, ms_str, hit_str, ms_col, hit_col, is_win) in enumerate(mlx_bars):
        r = 12 + i
        c.text(2, r, label, color=BRIGHT if is_win else (TEXT if bar_col == TEXT else MUTED), bold=is_win, size=11.5)
        c.bar(14, r, 19, ratio, bar_col)
        c.text(44.5, r, ms_str, color=ms_col, bold=is_win, align="right", size=11.5)
        c.text(53.0, r, hit_str, color=hit_col, bold=(hit_col == GREEN), align="right", size=11.5)

    c.hline(1, 53, 16, color=BORDER)
    c.glyph(2, 17, "check", GREEN)
    c.text(4, 17, "98.6% mean cache hit · 12.4x faster on Metal", color=MUTED, size=11.5)

    # ── Bottom-Right Pane: KVA 75% Split Cold Prefill (cols 57..111, 9..18) ─
    c.box(
        57, 9, 111, 18,
        border=BORDER,
        fill=SURFACE_ALT,
        tag="[KVA 75%]",
        tag_color=GREEN,
        title="Split Cold Prefill",
        right_label="2,807 tok",
        right_color=MUTED,
        title_size=12.5,
    )

    c.glyph(59, 11, "tri", GREEN)
    c.text(61, 11, "Qwen2.5-0.5B-Instruct", color=BRIGHT, bold=True, size=11.5)
    c.text(110, 11, "Apple MPS", color=MUTED, align="right", size=11.0)

    kva_bars = [
        ("Full cold",  7688 / 7688, DIM,   "7,688 ms", "1.0x",          SOFT,   MUTED, False),
        ("KVA75 cold", 5557 / 7688, TEXT,  "5,557 ms", "1.38x (-27.7%)", BRIGHT, GREEN, False),
        ("Turn2 warm",  833 / 7688, GREEN, "  833 ms", "9.2x (93.5%)",   GREEN,  GREEN, True),
    ]
    for i, (label, ratio, bar_col, ms_str, note_str, ms_col, note_col, is_win) in enumerate(kva_bars):
        r = 12 + i
        c.text(59, r, label, color=BRIGHT if is_win else (TEXT if bar_col == TEXT else MUTED), bold=is_win, size=11.5)
        c.bar(70, r, 15, ratio, bar_col)
        c.text(94.5, r, ms_str, color=ms_col, bold=is_win, align="right", size=11.5)
        c.text(110.0, r, note_str, color=note_col, bold=(note_col == GREEN), align="right", size=11.0)

    c.hline(58, 110, 16, color=BORDER)
    c.glyph(59, 17, "check", GREEN)
    c.text(61, 17, "2,048 tok compacted · KL 0.0179 · 0/3,072 ZB", color=MUTED, size=11.5)

    return c


# ---------------------------------------------------------------------------
# Validation & Entrypoint
# ---------------------------------------------------------------------------

def validate_svg(svg_text: str, name: str) -> tuple[float, float, int]:
    root = ET.fromstring(svg_text)
    if not root.tag.endswith("svg"):
        raise ValueError(f"{name}: root element is not <svg>")
    forbidden = ("<script", "@import", "<foreignobject", 'href="http', "url(http")
    lower = svg_text.lower()
    for token in forbidden:
        if token in lower:
            raise ValueError(f"{name}: forbidden construct '{token}'")
    vb = root.attrib["viewBox"].split()
    w, h = float(vb[2]), float(vb[3])
    size_bytes = len(svg_text.encode("utf-8"))
    if size_bytes > 80_000:
        raise ValueError(f"{name}: SVG size {size_bytes} exceeds 80 KB limit")
    return w, h, size_bytes


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "docs" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    builders = [
        ("architecture.svg", build_architecture_svg),
        ("benchmark-smollm2.svg", build_benchmark_smollm2_svg),
        ("benchmark-hybrid-c11.svg", build_benchmark_hybrid_c11_svg),
        ("gateway-tui.svg", build_gateway_tui_svg),
        ("benchmark-multimodel.svg", build_benchmark_multimodel_svg),
    ]

    for filename, builder in builders:
        canvas = builder()
        svg_text = canvas.to_svg()
        w, h, nbytes = validate_svg(svg_text, filename)
        out_path = out_dir / filename
        out_path.write_text(svg_text, encoding="utf-8")
        print(f"OK  {str(out_path.relative_to(repo_root)):40s}  {w:5.0f}x{h:<4.0f}  {nbytes:6,d} B")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
