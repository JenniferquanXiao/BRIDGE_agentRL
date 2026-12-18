"""Portable vector figure with fixed percentage axes and a separate search count."""
from html import escape
from .metrics import LABELS


def display(value):
    if value is None:
        return "—"
    if isinstance(value, list):
        lo, hi = value
        return f"{lo:.2f}–{hi:.2f}" if hi != lo else f"{lo:.2f}"
    return f"{value:.2f}"


def table(report):
    ref = report.get("bridge")
    lines = (["| Metric | BRIDGE | Your agent |", "| --- | ---: | ---: |"] if ref
             else ["| Metric | Your agent |", "| --- | ---: |"])
    for k, title in LABELS.items():
        if k in report["macro"]:
            before = f" {display(ref.get(k))} |" if ref else ""
            lines.append(f"| {title} |{before} {display(report['macro'][k])} |")
    if "complete_coverage" not in report["macro"]:
        lines += ["", "Title metrics require complete annotations in every dataset for a macro score."]
    if "missing_error" in report["macro"]:
        lines += ["", "Error flags may overlap. Ranges bound missing judgments."]
    if ref:
        lines += ["", "BRIDGE uses 3B Instruct with trained E5. New support after the first turn is a supplementary diagnostic. Verify other evaluation settings separately."]
    return "\n".join(lines) + "\n"


def figure(report, *, agent="Your agent"):
    scores = report["macro"]
    compare = report.get("bridge")
    names = {"first_hit_at_3": "First-search Hit@3", "any_search_hit": "Any-search hit",
             "complete_coverage": "Complete title coverage", "later_new_support": "New support after turn 1",
             "missing_error": "Missing evidence error",
             "misleading_error": "Suspected misleading error"}
    keys = [k for k in names if k in scores]
    h = 184 + 56 * len(keys)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 {h}" width="820" height="{h}" role="img">',
           '<title>Evidence acquisition and search behavior</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, Helvetica, sans-serif" fill="#162940">']
    def label(x, y, text, size=15, weight=400, color="#162940", anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{escape(str(text))}</text>')

    label(26, 35, "Evidence acquisition", 23, 700)
    datasets = len(report["datasets"])
    group = "1 dataset" if datasets == 1 else f"{datasets} datasets  ·  Equal dataset weights"
    label(26, 61, f'{report["questions"]:,} questions  ·  {group}', 14)
    blue, teal = "#235bbb", "#087d78"
    label(790, 32, agent, 15, 700, blue, "end")
    if compare:
        label(790, 54, "BRIDGE", 15, 700, teal, "end")
    if keys:
        for tick in range(0, 101, 25):
            x = 270 + 4 * tick
            label(x, 92, f"{tick}%", 13, 400, "#475f79", "middle")
            svg.append(f'<path d="M{x} 100 V{h-82}" stroke="#dfe7ef"/>')
    else:
        label(26, 94, "Title coverage unavailable without annotations.", 15)
    for i, key in enumerate(keys):
        y = 126 + 56*i
        label(26, y+5, names[key], 16)
        pairs = [(scores[key], blue, y)]
        if compare and key in compare:
            pairs = [(scores[key], blue, y-9), (compare[key], teal, y+10)]
        for value, color, row in pairs:
            lo, hi = value if isinstance(value, list) else (value, value)
            svg.append(f'<rect x="270" y="{row-6}" width="{4*lo}" height="12" fill="{color}"/>')
            if hi > lo:
                svg.append(f'<rect x="{270+4*lo}" y="{row-6}" width="{4*(hi-lo)}" height="12" fill="{color}" opacity=".35"/>')
            label(792, row+5, display(value)+"%", 14, 700, color, "end")
    label(26, h-47, "Mean searches per question", 16, 700)
    label(270, h-47, display(scores["search_turns"]), 17, 700, blue)
    if compare:
        label(338, h-47, f'BRIDGE   {display(compare["search_turns"])}', 16, 700, teal)
    note = "Title coverage measures document relevance. Even a complete set of titles can omit a required fact."
    if "complete_coverage" not in scores:
        note = "Search counts include failed attempts and questions with zero searches."
    if "missing_error" in scores:
        note = "Judged errors can overlap. Ranges show bounds from missing responses."
    label(26, h-15, note, 13, 400, "#475f79")
    return "\n".join(svg + ["</g></svg>"]) + "\n"
