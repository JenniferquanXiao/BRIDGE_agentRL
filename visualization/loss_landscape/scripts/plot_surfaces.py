#!/usr/bin/env python
from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from visualization.loss_landscape.src.landscape_paths import create_artifact_dirs, load_config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render cached loss-landscape surfaces as dependency-free SVG previews."
    )
    parser.add_argument("--run", required=True, help="Path to a BRIDGE run containing plan.json")
    parser.add_argument("--surface-dir", default=None)
    parser.add_argument("--figure-dir", default=None)
    parser.add_argument("--pattern", default="*.npz")
    parser.add_argument("--width", type=int, default=760)
    parser.add_argument("--height", type=int, default=560)
    return parser.parse_args()


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _hex_color(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % rgb


def _color(value: float, zmin: float, zmax: float) -> str:
    if not math.isfinite(value):
        return "#bdbdbd"
    t = 0.5 if zmax <= zmin else (value - zmin) / (zmax - zmin)
    t = max(0.0, min(1.0, t))
    # Blue -> teal -> yellow, readable on white and print-friendly enough for preview.
    stops = [
        (0.0, (45, 65, 140)),
        (0.45, (33, 145, 140)),
        (1.0, (245, 210, 65)),
    ]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return _hex_color(tuple(int(_lerp(a, b, u)) for a, b in zip(c0, c1)))
    return _hex_color(stops[-1][1])


def _project(
    x: float, y: float, z: float, *, width: int, height: int, zmin: float, zmax: float
) -> tuple[float, float]:
    # Normalize grid coordinates to [-1, 1], then use a simple isometric camera.
    sx = 250.0
    sy = 122.0
    zscale = 160.0
    zn = 0.0 if zmax <= zmin else (z - zmin) / (zmax - zmin)
    px = width * 0.50 + sx * (x - y)
    py = height * 0.67 + sy * (x + y) - zscale * zn
    return px, py


def _poly(points: list[tuple[float, float]], fill: str, stroke: str = "#263238") -> str:
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polygon points="{coords}" fill="{fill}" stroke="{stroke}" stroke-width="0.8" opacity="0.94" />'


def _text(
    x: float, y: float, value: str, *, size: int = 14, weight: str = "400", anchor: str = "middle"
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="#182026">'
        f"{html.escape(value)}</text>"
    )


def _render_svg(
    npz_path: Path, *, width: int, height: int, method_name: str = "BRIDGE"
) -> tuple[str, dict[str, Any]]:
    data = np.load(npz_path)
    metadata: dict[str, Any] = {}
    meta_path = npz_path.with_suffix(npz_path.suffix + ".json")
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    alphas = data["alphas"].astype(float)
    betas = data["betas"].astype(float)
    z = data["z"].astype(float)
    finite = z[np.isfinite(z)]
    zmin = float(finite.min()) if finite.size else 0.0
    zmax = float(finite.max()) if finite.size else 1.0
    center = str(metadata.get("center") or (npz_path.stem.split("_")[-2] if "step" in npz_path.stem else ""))
    method = str(metadata.get("method_name") or method_name or "BRIDGE")
    surface_mode = str(metadata.get("surface_mode") or "surface")
    objective = npz_path.stem.replace("_", " ")
    title = f"{method}: {objective}".strip()
    x_axis_label = str(metadata.get("x_axis_label") or "alpha / theta")
    y_axis_label = str(metadata.get("y_axis_label") or "beta / eta")

    ax = np.linspace(-1.0, 1.0, len(alphas))
    by = np.linspace(-1.0, 1.0, len(betas))
    cells = []
    for i in range(len(alphas) - 1):
        for j in range(len(betas) - 1):
            corners = [
                (ax[i], by[j], z[i, j]),
                (ax[i + 1], by[j], z[i + 1, j]),
                (ax[i + 1], by[j + 1], z[i + 1, j + 1]),
                (ax[i], by[j + 1], z[i, j + 1]),
            ]
            avg_depth = sum(x + y for x, y, _ in corners) / 4.0
            avg_z = float(np.nanmean([c[2] for c in corners]))
            cells.append((avg_depth, avg_z, corners))
    cells.sort(key=lambda item: item[0])

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfcfd"/>',
        _text(width / 2, 34, title, size=22, weight="700"),
        _text(
            width / 2,
            58,
            f"{surface_mode} | z min={zmin:.4g}, max={zmax:.4g}, grid={z.shape[0]}x{z.shape[1]}",
            size=13,
        ),
    ]

    # Base plane and axes.
    base = [
        _project(-1, -1, zmin, width=width, height=height, zmin=zmin, zmax=zmax),
        _project(1, -1, zmin, width=width, height=height, zmin=zmin, zmax=zmax),
        _project(1, 1, zmin, width=width, height=height, zmin=zmin, zmax=zmax),
        _project(-1, 1, zmin, width=width, height=height, zmin=zmin, zmax=zmax),
    ]
    parts.append(_poly(base, "#edf2f4", stroke="#c7d0d4"))

    for _depth, avg_z, corners in cells:
        pts = [
            _project(x, y, value, width=width, height=height, zmin=zmin, zmax=zmax) for x, y, value in corners
        ]
        parts.append(_poly(pts, _color(avg_z, zmin, zmax)))

    # Grid points for honesty on coarse smoke plots.
    for i, x in enumerate(ax):
        for j, y in enumerate(by):
            px, py = _project(x, y, z[i, j], width=width, height=height, zmin=zmin, zmax=zmax)
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="#111827" opacity="0.72"/>')

    # Labels.
    x0, y0 = _project(-1, -1, zmin, width=width, height=height, zmin=zmin, zmax=zmax)
    x1, y1 = _project(1, -1, zmin, width=width, height=height, zmin=zmin, zmax=zmax)
    x2, y2 = _project(-1, 1, zmin, width=width, height=height, zmin=zmin, zmax=zmax)
    parts.append(
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#1f2937" stroke-width="2"/>'
    )
    parts.append(
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#1f2937" stroke-width="2"/>'
    )
    parts.append(_text(x1 + 32, y1 + 18, x_axis_label, size=13))
    parts.append(_text(x2 - 36, y2 + 18, y_axis_label, size=13))

    # Color bar.
    cb_x, cb_y, cb_w, cb_h = width - 92, 95, 18, 210
    steps = 42
    for k in range(steps):
        t0 = k / steps
        val = zmax - (zmax - zmin) * t0
        color = _color(val, zmin, zmax)
        yy = cb_y + cb_h * k / steps
        parts.append(
            f'<rect x="{cb_x}" y="{yy:.1f}" width="{cb_w}" height="{cb_h / steps + 1:.1f}" fill="{color}"/>'
        )
    parts.append(
        f'<rect x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" fill="none" stroke="#374151" stroke-width="0.8"/>'
    )
    parts.append(_text(cb_x + cb_w + 8, cb_y + 4, f"{zmax:.3g}", size=11, anchor="start"))
    parts.append(_text(cb_x + cb_w + 8, cb_y + cb_h, f"{zmin:.3g}", size=11, anchor="start"))

    parts.append("</svg>")
    stats = {
        "surface": npz_path.name,
        "method_name": method,
        "surface_mode": surface_mode,
        "center": center,
        "x_axis_label": x_axis_label,
        "y_axis_label": y_axis_label,
        "shape": list(z.shape),
        "nan_count": int(np.isnan(z).sum()),
        "min": zmin,
        "max": zmax,
        "mean": float(np.nanmean(z)),
    }
    return "\n".join(parts), stats


def main() -> None:
    args = _parse_args()
    config = load_config(args.run)
    method_name = str(config.get("run", {}).get("display_name") or "BRIDGE")
    dirs = create_artifact_dirs(config)
    surface_dir = Path(args.surface_dir) if args.surface_dir else dirs["surfaces"]
    figure_dir = Path(args.figure_dir) if args.figure_dir else dirs["figures"]
    figure_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    stats = []
    for npz_path in sorted(surface_dir.glob(args.pattern)):
        svg, surface_stats = _render_svg(
            npz_path, width=args.width, height=args.height, method_name=method_name
        )
        out_path = figure_dir / f"{npz_path.stem}.svg"
        out_path.write_text(svg, encoding="utf-8")
        stats.append(surface_stats)
        rows.append(f'<section><h2>{html.escape(npz_path.stem)}</h2><img src="{out_path.name}" /></section>')

    if not rows:
        raise FileNotFoundError(f"No surfaces matched {args.pattern} in {surface_dir}")
    gallery = """<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>Loss Landscape Surface Gallery</title>
<style>
body { font-family: Arial, Helvetica, sans-serif; margin: 24px; background: #f7f8fa; color: #111827; }
main { display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 24px; }
section { background: white; border: 1px solid #d9dee3; padding: 14px; }
h1 { margin-top: 0; }
h2 { font-size: 16px; margin: 0 0 10px; }
img { width: 100%; height: auto; display: block; }
pre { background: #111827; color: #f9fafb; padding: 12px; overflow: auto; }
</style>
</head>
<body>
<h1>BRIDGE Loss Landscape Surface Gallery</h1>
<pre>__STATS__</pre>
<main>
__ROWS__
</main>
</body>
</html>
""".replace("__STATS__", html.escape(json.dumps(stats, indent=2))).replace("__ROWS__", "\n".join(rows))
    gallery_path = figure_dir / "surface_gallery.html"
    gallery_path.write_text(gallery, encoding="utf-8")
    print(f"wrote {len(rows)} SVGs")
    print(f"gallery={gallery_path}")


if __name__ == "__main__":
    main()
