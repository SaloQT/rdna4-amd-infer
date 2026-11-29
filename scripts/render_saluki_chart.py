#!/usr/bin/env python3
"""Render docs/saluki-benchmarks.svg (the README Saluki-27B chart) from docs/saluki-ledger.json.

Each block of the ledger is one metric with two or more bars, oldest first. The newest bar is drawn in the
block's colour and bold, the ones before it in grey (the first) and slate blue (the ones in between). Bar
lengths are scaled so the best bar of a block fills 98% of the track: the largest value when higher is
better, and the largest value (the worst) when lower is better.

    python scripts/render_saluki_chart.py [--ledger PATH] [--out PATH]
"""
import argparse
import json
import os
from html import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRACK_X, TRACK_W, LABEL_X, TEXT_X, FULL = 98, 462, 88, 574, 452.9
MONO = "ui-monospace,Consolas,monospace"
SANS = "system-ui,Segoe UI,sans-serif"
ICONS = {
    "bolt": '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
}
DEFS = """  <defs>
    <linearGradient id="radeonBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ed1c24"/>
      <stop offset="55%" stop-color="#ff5733"/>
      <stop offset="100%" stop-color="#ffaa00"/>
    </linearGradient>
    <linearGradient id="g_cyan" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#009ec2"/><stop offset="100%" stop-color="#00e5ff"/></linearGradient>
    <linearGradient id="g_emerald" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#00b377"/><stop offset="100%" stop-color="#00f5a0"/></linearGradient>
    <linearGradient id="g_amber" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d98200"/><stop offset="100%" stop-color="#ffc43d"/></linearGradient>
    <linearGradient id="g_orange" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d94816"/><stop offset="100%" stop-color="#ff7a45"/></linearGradient>
    <linearGradient id="g_crimson" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#c9182b"/><stop offset="100%" stop-color="#ff473d"/></linearGradient>
    <linearGradient id="g_v0" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#2c313d"/><stop offset="100%" stop-color="#3a4152"/></linearGradient>
    <linearGradient id="g_mid" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#4a5770"/><stop offset="100%" stop-color="#617294"/></linearGradient>
  </defs>"""


def bar_widths(block):
    vals = [b["value"] for b in block["bars"]]
    top = max(vals)
    return [round(FULL * v / top, 1) for v in vals]


def render_block(block, y):
    """Returns (svg lines, y of the separator below the block)."""
    out = [
        f'  <text x="34" y="{y}" fill="#f5f7fa" font-size="13.5" font-weight="700" font-family="{SANS}">{escape(block["title"])}</text>',
        f'  <text x="806" y="{y}" fill="{block["badge_color"]}" font-size="12.5" font-weight="700" text-anchor="end" font-family="{MONO}">{escape(block["badge"])}</text>',
    ]
    n = len(block["bars"])
    for i, (b, w) in enumerate(zip(block["bars"], bar_widths(block))):
        by = y + 10 + 20 * i
        newest = i == n - 1
        if newest:
            fill, lab, weight = f'url(#{block["grad"]})', "#f5f7fa", "700"
        elif i == 0:
            fill, lab, weight = "url(#g_v0)", "#7d8799", "500"
        else:
            fill, lab, weight = "url(#g_mid)", "#aab3c5", "500"
        txt = "#f5f7fa" if newest else ("#8c95a6" if i == 0 else "#aab3c5")
        out += [
            f'  <rect x="{TRACK_X}" y="{by}" width="{TRACK_W}" height="12" rx="2" fill="#1a1e28"/>',
            f'  <rect x="{TRACK_X}" y="{by}" width="{w}" height="12" rx="2" fill="{fill}"/>',
            f'  <text x="{LABEL_X}" y="{by + 10.5}" fill="{lab}" font-size="12" font-weight="{weight}" text-anchor="end" font-family="{MONO}">{escape(b["label"])}</text>',
            f'  <text x="{TEXT_X}" y="{by + 10.5}" fill="{txt}" font-size="12" font-weight="{weight}" font-family="{MONO}">{escape(b["text"])}</text>',
        ]
    return out, y + 10 + 20 * (n - 1) + 28


def render_panel(panel, top):
    """One panel box starting at y = top; returns (svg lines, bottom y)."""
    body = []
    y = top + 60  # baseline of the first block title
    for k, block in enumerate(panel["blocks"]):
        lines, sep = render_block(block, y)
        body += lines
        if k < len(panel["blocks"]) - 1:
            body.append(f'  <line x1="34" y1="{sep}" x2="806" y2="{sep}" stroke="#1b1f29" stroke-width="1"/>')
        y = sep + 18
    height = (y - 18) + 12 - top  # 12 below where the last block's separator would be
    head = [
        f'  <rect x="18" y="{top}" width="804" height="{height}" rx="4" fill="#111318" stroke="#232732"/>',
        f'  <rect x="18" y="{top + 10}" width="3" height="18" rx="1" fill="{panel["accent"]}"/>',
        f'  <g transform="translate(34.0,{top + 13}.0) scale(0.6250)" fill="none" stroke="{panel["accent"]}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">{ICONS[panel["icon"]]}</g>',
        f'  <text x="56" y="{top + 26}" fill="#f5f7fa" font-size="13" font-weight="700" font-family="{MONO}">{escape(panel["title"])}</text>',
        f'  <line x1="34" y1="{top + 36}" x2="806" y2="{top + 36}" stroke="#232732" stroke-width="1"/>',
    ]
    return head + body, top + height


def render(ledger):
    panels, top = [], 76
    for panel in ledger["panels"]:
        lines, bottom = render_panel(panel, top)
        panels += lines
        top = bottom + 14
    height = top + 24
    foot_lines = ledger["footer"] if isinstance(ledger["footer"], list) else [ledger["footer"]]
    height += 15 * (len(foot_lines) - 1)
    title, sub = escape(ledger["title"]), escape(ledger["subtitle"])
    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 {height}" width="840" height="{height}" role="img" aria-label="{title}">',
        DEFS,
        f'  <rect width="840" height="{height}" rx="6" fill="#090a0d" stroke="#232732" stroke-width="1"/>',
        '  <rect x="1" y="1" width="838" height="3" rx="1" fill="url(#radeonBar)"/>',
        '  <g transform="translate(24.0,21.0) scale(0.7917)" fill="none" stroke="#ff3b30" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v4M15 1v4M9 19v4M15 19v4M1 9h4M1 15h4M19 9h4M19 15h4"/></g>',
        f'  <text x="50" y="37" fill="#f5f7fa" font-size="18" font-weight="700" font-family="{SANS}">{title}</text>',
        f'  <text x="24" y="58" fill="#8c95a6" font-size="11.5" font-family="{MONO}">{sub}</text>',
    ]
    tail = [
        f'  <text x="24" y="{height - 11 - 15 * (len(foot_lines) - 1 - i)}" fill="#7d8799" font-size="11.5" font-family="{MONO}">{escape(line)}</text>'
        for i, line in enumerate(foot_lines)
    ] + ["</svg>", ""]
    return "\n".join(head + panels + tail)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", default=os.path.join(ROOT, "docs", "saluki-ledger.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "saluki-benchmarks.svg"))
    a = ap.parse_args()
    with open(a.ledger, encoding="utf-8") as f:
        ledger = json.load(f)
    svg = render(ledger)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
