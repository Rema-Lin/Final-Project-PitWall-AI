"""Check every 3D circuit outline against one real lap of car position telemetry.

The f1-circuits outlines (frontend/*.geojson) do not document where the start/finish line is
or which way the points run. For each track this downloads one green-flag lap of X/Y position
telemetry from the public TracingInsights archive and fits it to the outline with a similarity
transform (rotation, scale, shift; no mirroring) over every start offset and both directions. That
gives the driving direction. The line itself comes from where the cars stand on the starting grid,
not from where a lap's telemetry begins: that depends on the lap clock, which was more than a
kilometre off at Sepang 2026 and 40-170 m at Zandvoort 2023 and 2026. The line is given in the file's
vertex order (138.4 = 40% of the way from vertex 138 to 139). The values go into frontend/scene.js
TRACKS as `reverse` / `start` by hand; the geojson files stay byte-identical to upstream. Writes
reports/outline_alignment.json.

    python -m scripts.align_outlines            # all tracks
    python -m scripts.align_outlines monaco     # selected track keys
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import truststore

truststore.inject_into_ssl()

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = 400
ON_TRACK_M = 6.0  # cars on the grid are this close to the centre line; garages and pit boxes are 10 m or more away
POLE_TO_LINE_M = 8.0  # one grid slot
TELEMETRY_UNITS_PER_M = 10.0  # F1 position data is in decimetres


def scene_tracks() -> dict[str, str]:
    source = (ROOT / "frontend" / "scene.js").read_text(encoding="utf-8")
    return dict(re.findall(r"^ {4}(\w+): \{file: '([\w.]+)'", source, re.M))


def resample(points: np.ndarray, n: int = SAMPLES) -> np.ndarray:
    """Equal arc-length samples of a closed loop given without its closing duplicate."""
    loop = np.vstack([points, points[:1]])
    step = np.hypot(*np.diff(loop, axis=0).T)
    keep = np.concatenate([[True], step > 1e-6])
    loop = loop[keep]
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(loop, axis=0).T))])
    target = np.linspace(0.0, cum[-1], n, endpoint=False)
    return np.column_stack([np.interp(target, cum, loop[:, 0]), np.interp(target, cum, loop[:, 1])])


def fit(source: np.ndarray, target: np.ndarray, allow_mirror: bool = False) -> tuple[float, float]:
    """RMS residual (target units) and scale of the best similarity map source -> target."""
    a, b = source - source.mean(0), target - target.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.ones(2)
    if not allow_mirror and np.linalg.det(u @ vt) < 0:
        d[-1] = -1
    rotation = u @ np.diag(d) @ vt
    scale = float((s * d).sum() / (a ** 2).sum())
    residual = b - scale * a @ rotation
    return float(np.sqrt((residual ** 2).sum(1).mean())), scale


def outline_metres(path: Path) -> np.ndarray:
    coords = np.array(json.loads(path.read_text(encoding="utf-8"))["features"][0]["geometry"]["coordinates"], float)
    if np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    lat0 = (coords[:, 1].min() + coords[:, 1].max()) / 2
    lon0 = (coords[:, 0].min() + coords[:, 0].max()) / 2
    return np.column_stack([(coords[:, 0] - lon0) * 111320 * np.cos(np.radians(lat0)), (coords[:, 1] - lat0) * 111320])


def archive_base(meta: dict) -> str | None:
    path = str(meta.get("api_path") or "")
    if path.startswith("https://raw.githubusercontent.com/"):
        return path
    # Sessions loaded from the official API: the same race in the frozen public archive.
    event = str(meta.get("event_name") or "").replace(" ", "%20")
    return f"https://raw.githubusercontent.com/TracingInsights-Archive/{meta['season']}/main/{event}/Race/" if event else None


def loop_length(points: np.ndarray, closed: bool) -> float:
    path = np.vstack([points, points[:1]]) if closed else points
    return float(np.hypot(*np.diff(path, axis=0).T).sum())


def telemetry(url: str) -> pd.DataFrame | None:
    """Rows with a position (metres) and a speed."""
    response = requests.get(url, timeout=30)
    if not response.ok:
        return None
    tel = response.json().get("tel", response.json())
    frame = pd.DataFrame({c: pd.to_numeric(pd.Series(tel.get(c)), errors="coerce") for c in ("x", "y", "speed")}).dropna()
    return frame.assign(x=frame["x"] / TELEMETRY_UNITS_PER_M, y=frame["y"] / TELEMETRY_UNITS_PER_M)


def telemetry_lap(meta: dict, laps: pd.DataFrame, expected_m: float) -> tuple[np.ndarray, dict] | None:
    """First clean lap whose telemetry covers the whole lap (archives sometimes truncate a lap)."""
    clean = laps.loc[laps["clean"] & laps["lap"].ge(3)].sort_values(["lap", "position"])
    for _, row in clean.head(12).iterrows():
        url = f"{archive_base(meta)}{row['driver']}/{int(row['lap'])}_tel.json"
        tel = telemetry(url)
        xy = tel[["x", "y"]].to_numpy() if tel is not None else np.empty((0, 2))
        if len(xy) > 100 and abs(loop_length(xy, closed=False) / expected_m - 1) < 0.04:
            return xy, {"session_id": meta["session_id"], "driver": row["driver"], "lap": int(row["lap"]), "url": url,
                        "telemetry_length_m": round(loop_length(xy, closed=False))}
    return None


def standing_cars(meta: dict, laps: pd.DataFrame) -> list[np.ndarray]:
    """Per lap 1-3: where each car stood when that lap's telemetry began. A delayed start is on lap 2 or 3."""
    def first(job):
        tel = telemetry(f"{archive_base(meta)}{job[1]}/{job[0]}_tel.json")
        return tel.iloc[0][["x", "y"]].to_numpy(float) if tel is not None and len(tel) and tel.iloc[0]["speed"] < 3 else None
    out = []
    with ThreadPoolExecutor(5) as pool:
        for lap in (1, 2, 3):
            found = [p for p in pool.map(first, [(lap, d) for d in sorted(laps["driver"].unique())]) if p is not None]
            out.append(np.array(found).reshape(-1, 2))
    return out


def best_fit(tel: np.ndarray, outline: np.ndarray) -> tuple[float, float, bool, int]:
    best = None
    for reverse in (False, True):
        samples = resample(outline[::-1] if reverse else outline)
        for shift in range(SAMPLES):
            rms, scale = fit(tel, np.roll(samples, -shift, axis=0))
            if best is None or rms < best[0]:
                best = (rms, scale, reverse, shift)
    return best


def refined(xy: np.ndarray, tel: np.ndarray, samples: np.ndarray, outline: np.ndarray):
    """Telemetry -> outline map, improved by matching every point to the nearest point of the outline (within about 3 m)."""
    dense, a, b = resample(outline, 4000), tel, samples
    for _ in range(40):
        ma, mb = a.mean(0), b.mean(0)
        u, s, vt = np.linalg.svd((a - ma).T @ (b - mb))
        turn = u @ vt * s.sum() / ((a - ma) ** 2).sum()
        a = xy[::3]
        moved = (a - ma) @ turn + mb
        b = dense[((moved[:, None] - dense[None]) ** 2).sum(2).argmin(1)]
    return lambda points: (points - ma) @ turn + mb


def on_lap(points: np.ndarray, directed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Metres along the lap (from the first directed vertex) and distance to the centre line."""
    dense, length = resample(directed, 8000), loop_length(directed, closed=True)
    apart = np.hypot(*(points[:, None] - dense[None]).transpose(2, 0, 1))
    return apart.argmin(1) / len(dense) * length, apart.min(1)


def front_of_grid(along: np.ndarray, off_centre: np.ndarray, length: float) -> float | None:
    """Position of the first car of a grid: at least ten cars standing on the track within 400 m."""
    along = np.sort(along[off_centre < ON_TRACK_M])
    for front in along[::-1]:
        if ((front - along) % length < 400).sum() >= 10 and not ((along - front) % length < 400)[along != front].any():
            return float(front)
    return None


def timing_line(outline: np.ndarray, reverse: bool, lap_fraction: float) -> float:
    """Position in the file's vertex order of the point `lap_fraction` of a lap after the first directed vertex.

    Measured along the lap, never as the nearest vertex: that one can sit on a neighbouring section of the
    circuit, and on a long straight the vertices are hundreds of metres apart.
    """
    directed = outline[::-1] if reverse else outline
    step = np.hypot(*np.diff(np.vstack([directed, directed[:1]]), axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    at = float(np.interp(lap_fraction * cum[-1], cum, np.arange(len(cum))))
    return round((len(outline) - 1 - at if reverse else at) % len(outline), 3) % len(outline)


def align(key: str, file: str, sessions: list[dict]) -> dict:
    outline = outline_metres(ROOT / "frontend" / file)
    candidates = sorted((m for m in sessions if m.get("track") == key), key=lambda m: (m["season"] > 2025, -m["season"]))
    if key == "barcelona":  # same circuit as the 2022-2025 Spanish Grand Prix
        candidates += [m for m in sessions if m.get("track") == "spain"]
    for meta in candidates:
        laps = pd.read_parquet(ROOT / "data" / "processed" / f"{meta['session_id']}.parquet")
        found = telemetry_lap(meta, laps, loop_length(outline, closed=True))
        if found:
            break
    else:
        return {"track": key, "file": file, "status": "no_telemetry"}
    xy, source = found
    tel = resample(xy)
    rms, scale, reverse, shift = best_fit(tel, outline)
    mirrored = min(fit(tel, np.roll(resample(o), -s, axis=0), allow_mirror=True)[0]
                   for o in (outline, outline[::-1]) for s in range(SAMPLES))
    directed, length = outline[::-1] if reverse else outline, loop_length(outline, closed=True)
    place = refined(xy, tel, np.roll(resample(directed), -shift, axis=0), outline)
    fronts = [front_of_grid(*on_lap(place(cars), directed), length) for cars in standing_cars(meta, laps) if len(cars)]
    pole = next((f for f in fronts if f is not None), None)
    if pole is None:
        return {"track": key, "file": file, "status": "no_grid"}
    line = (pole + POLE_TO_LINE_M) % length
    lap_begins = float(on_lap(place(xy[:1]), directed)[0][0])
    start = timing_line(outline, reverse, line / length)
    return {"track": key, "file": file, "status": "ok", "reverse": bool(reverse), "start": start,
            "start_fraction_of_vertices": round(start / len(outline), 3), "rms_m": round(rms, 1),
            "mirror_allowed_rms_m": round(mirrored, 1), "scale_outline_m_per_telemetry_m": round(scale, 3),
            "lap_telemetry_begins": round((lap_begins - line) / length % 1, 4),
            "outline_vertices": int(len(outline)), "telemetry": source}


def main(keys: list[str]):
    # Per-race metadata (not manifest.json) so this also works while a download is still running.
    sessions = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((ROOT / "data" / "raw").glob("*_metadata.json"))]
    sessions = [m for m in sessions if m.get("track") and (ROOT / "data" / "processed" / f"{m['session_id']}.parquet").exists()]
    tracks = scene_tracks()
    results = []
    for key, file in tracks.items():
        if keys and key not in keys:
            continue
        result = align(key, file, sessions)
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "telemetry"}, ensure_ascii=False), flush=True)
    report = ROOT / "reports" / "outline_alignment.json"
    previous = json.loads(report.read_text(encoding="utf-8")).get("tracks", []) if report.exists() and keys else []
    merged = {r["track"]: r for r in previous} | {r["track"]: r for r in results}
    report.write_text(json.dumps({
        "method": "One clean race lap of archive X/Y telemetry (decimetres) fitted to each outline by a similarity transform "
                  "over every start offset and both directions; reverse = the file runs against the race direction; start = "
                  "start line in the file's own vertex order, one grid slot ahead of the car on pole (a fraction lies between "
                  "two vertices). Tracks with a whole number are older runs: the vertex nearest to where the lap's telemetry begins. "
                  "lap_telemetry_begins = where the reference lap starts, as a fraction of a lap after the line.",
        "tracks": sorted(merged.values(), key=lambda r: r["track"])}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
