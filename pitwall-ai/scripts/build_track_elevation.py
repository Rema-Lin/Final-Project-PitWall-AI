"""Download the already aligned reference laps; export audited telemetry Z profiles."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
import requests
import truststore

ROOT = Path(__file__).resolve().parents[1]


def build(track):
    url = track.get("telemetry", {}).get("url")
    if not url:
        return track["track"], {"status": "unavailable", "reason": "no aligned reference lap"}
    response = requests.get(url, timeout=40)
    response.raise_for_status()
    data = response.json(); tel = data.get("tel", data)
    xyz = np.column_stack([np.asarray(tel[c], dtype=float) for c in ("x", "y", "z")]) / 10.
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1))]
    keep = np.r_[True, np.diff(distance) > .01]; xyz = xyz[keep]; distance = distance[keep]
    if len(xyz) < 20 or distance[-1] < 1000:
        raise ValueError("insufficient telemetry")
    z = np.interp(np.linspace(0, distance[-1], 257), distance, xyz[:, 2])
    # Close the seam and suppress single-sample quantisation without inventing terrain.
    z -= np.linspace(0., z[-1] - z[0], len(z))
    loop = z[:-1]
    loop = sum(np.roll(loop, k) for k in range(-2, 3)) / 5
    # The first height belongs to the start line, not to where this lap's telemetry begins.
    loop = np.roll(loop, round(track.get("lap_telemetry_begins", 0) * len(loop)))
    z = np.r_[loop, loop[0]]; z -= z.min()
    return track["track"], {"status": "telemetry", "source": url, "source_sha256": hashlib.sha256(response.content).hexdigest(),
                             "height_range_m": round(float(np.ptp(z)), 2), "distance_m": round(float(distance[-1]), 2),
                             "heights_m": np.round(z, 2).tolist()}


def main():
    truststore.inject_into_ssl()
    tracks = json.loads((ROOT / "reports/outline_alignment.json").read_text(encoding="utf-8"))["tracks"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = dict(pool.map(build, tracks))
    report = {"method": "Relative Z from one aligned archived position lap; decimetres to metres; closed seam and five-sample smoothing. Illustrative terrain, not surveyed altitude.", "tracks": results}
    (ROOT / "frontend/track_elevations.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {"status": v["status"], "range_m": v.get("height_range_m")} for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
