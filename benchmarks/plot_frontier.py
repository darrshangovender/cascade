"""Render .github/assets/frontier.svg from benchmarks/results.json.

    python benchmarks/run.py && python benchmarks/plot_frontier.py

Pure SVG, no plotting dependency. Every number on the chart is read from
results.json, so the image cannot drift from the benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W, H = 1000, 620
X0, X1, Y0, Y1 = 120, 900, 520, 130  # plot box (y grows downward)
COLOURS = {
    "cheap-only": "#64748b",
    "mid-only": "#6366f1",
    "strong-only": "#a855f7",
    "cascade": "#f59e0b",
    "cascade-2tier": "#22c55e",
}


def render(results: dict) -> str:
    rows = results["rows"]
    max_cost = max(r["cost_per_q"] for r in rows.values()) * 1.15
    acc_lo = 0.5

    def x(cost: float) -> float:
        return X0 + (X1 - X0) * cost / max_cost

    def y(acc: float) -> float:
        return Y0 - (Y0 - Y1) * (acc - acc_lo) / (1.0 - acc_lo)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        'font-family="ui-monospace, SFMono-Regular, Menlo, monospace">',
        f'<rect width="{W}" height="{H}" fill="#0d1117"/>',
        '<text x="60" y="54" fill="#e6edf3" font-size="24" font-weight="700">'
        "cascade: accuracy vs cost per query</text>",
        f'<text x="60" y="84" fill="#7d8590" font-size="13">{results["n_test"]}-item synthetic '
        "test set, offline MockLLM, list prices in cascade/llm.py. "
        "Characterises the mechanism, not your traffic.</text>",
        f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" stroke="#30363d"/>',
        f'<line x1="{X0}" y1="{Y0}" x2="{X0}" y2="{Y1}" stroke="#30363d"/>',
        f'<text x="{(X0 + X1) / 2}" y="575" fill="#7d8590" font-size="13" '
        'text-anchor="middle">cost per query (USD)</text>',
    ]
    for acc in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        out.append(
            f'<text x="{X0 - 12}" y="{y(acc) + 4:.1f}" fill="#7d8590" font-size="12" '
            f'text-anchor="end">{acc:.0%}</text>'
        )
    for i in range(5):
        cost = max_cost * i / 4
        out.append(
            f'<text x="{x(cost):.1f}" y="{Y0 + 22}" fill="#7d8590" font-size="12" '
            f'text-anchor="middle">{cost:.6f}</text>'
        )
    # Points carry no inline labels (they collide); a legend sits in the empty
    # low-accuracy / high-cost corner instead.
    lx, ly = X1 - 360, Y0 - 24 * len(rows) - 10
    for i, (name, r) in enumerate(rows.items()):
        colour = COLOURS.get(name, "#e6edf3")
        out.append(
            f'<circle cx="{x(r["cost_per_q"]):.1f}" cy="{y(r["accuracy"]):.1f}" r="8" '
            f'fill="{colour}"/>'
        )
        out.append(f'<circle cx="{lx}" cy="{ly + 24 * i - 4}" r="6" fill="{colour}"/>')
        out.append(
            f'<text x="{lx + 14}" y="{ly + 24 * i}" fill="{colour}" font-size="13">'
            f"{name:<14} {r['accuracy']:>6.1%}  ${r['cost_per_q']:.6f}/q</text>"
        )
    out.append(
        '<text x="60" y="605" fill="#484f58" font-size="12">github.com/darrshangovender/cascade'
        " · reproduce with python benchmarks/run.py</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    results = json.loads((ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    target = ROOT / ".github" / "assets" / "frontier.svg"
    target.write_text(render(results), encoding="utf-8", newline="\n")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
