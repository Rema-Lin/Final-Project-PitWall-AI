"""Short-horizon questions whose answers exist in history: features, labels and small fitted tables.

Three questions, all answerable from public timing and all checkable afterwards:

* rejoin    - pit at the end of the next lap: which position when the out-lap is complete?
* rival pit - will this car change tyres within its next five laps?
* undercut  - the car behind stops first: who is ahead once the other car has answered?

`lap_features` is causal: the row of (driver, lap) uses only crossings at or before that car's own
crossing of that lap. The same function therefore serves fitting (whole races) and decisions (a
frame already cut by `data_pipeline.decision.snapshot_frame`); tests compare the two.
Labels look into the future on purpose and are never available to decision code.

Everything is fitted on 2022-2024 only. 2025 and 2026 are for blind scoring (scripts.blind_backtest).

    python -m ml.short_term
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from data_pipeline.classification import announced_laps
from data_pipeline.tracks import track_key

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = "short_term.joblib"
DRY, WET = ("SOFT", "MEDIUM", "HARD"), ("INTERMEDIATE", "WET")
PIT_FEATURES = ["tyre_age", "progress", "laps_left", "stops_done", "recent_stops", "must_change", *DRY]
FIT_SEASONS = (2022, 2023, 2024)
PIT_HORIZON = 5
MIN_LAP = 5
UNDERCUT_MAX_GAP_S, UNDERCUT_RESPONSE_LAPS = 3.5, 6
UNDERCUT_BANDS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.5)
TRAFFIC_GAP_S = 2.0
FORCED_STOP = 0.95  # chance given to a stop that an announced tyre-age limit makes necessary
NEUTRALISED = "[4567]"  # SC, red flag, VSC deployed, VSC ending in the lap-level track status


# ---------------------------------------------------------------------------- causal features
def lap_features(frame: pd.DataFrame, total_laps: int) -> pd.DataFrame:
    """One row per completed lap; each row only knows what had happened when that car crossed the line."""
    f = frame.sort_values(["driver", "lap"]).reset_index(drop=True)
    by = f.groupby("driver", sort=False)
    pit_in, pit_out = f["pit_in"].astype(bool), f["pit_out"].astype(bool)
    age = pd.to_numeric(f["tyre_age"], errors="coerce")
    lap_time = pd.to_numeric(f["lap_time_s"], errors="coerce")
    end = pd.to_numeric(f["lap_end_s"], errors="coerce")
    compound = f["compound"].astype(str)

    def recent_median(mask):
        values = lap_time.where(mask)
        kept = values.dropna()
        medians = kept.groupby(f.loc[kept.index, "driver"], sort=False).rolling(3, min_periods=1).median().droplevel(0)
        return medians.reindex(f.index).groupby(f["driver"], sort=False).ffill()

    usable = lap_time.between(20, 300) & ~pit_in & ~pit_out
    pace = recent_median(f["clean"].astype(bool) & usable).fillna(recent_median(usable))

    previous_compound, previous_age = by["compound"].shift(1), age.groupby(f["driver"], sort=False).shift(1)
    # A new set: the car leaves the pits and either the compound changed or the age did not simply grow.
    changed = pit_out & previous_compound.notna() & (compound.ne(previous_compound.astype(str)) | ~(age > previous_age + .5))
    seen = pd.concat({c: compound.eq(c).groupby(f["driver"], sort=False).cummax() for c in DRY + WET}, axis=1)
    must_change = (seen[list(DRY)].sum(axis=1) < 2) & ~seen[list(WET)].any(axis=1)

    out = pd.DataFrame({
        "driver": f["driver"].astype(str), "team": f["team"].astype(str), "lap": f["lap"].astype(int), "end_s": end,
        "pace_s": pace, "compound": compound, "tyre_age": age, "pit_in": pit_in, "pit_out": pit_out,
        "stops_done": changed.groupby(f["driver"], sort=False).cumsum().astype(int),
        "must_change": must_change.astype(int), "laps_left": int(total_laps) - f["lap"].astype(int),
        "progress": f["lap"].astype(float) / float(total_laps),
        "status": f["track_status"].astype(str),
        "raining": f["rainfall"].fillna(False).astype(bool) if "rainfall" in f else False,
    })
    # Pit entries seen in roughly the last three laps, counted on this car's own clock.
    entries = np.sort(end[pit_in & end.notna()].to_numpy())
    clock = end.to_numpy()
    window = 3 * pace.fillna(90.0).to_numpy()  # a fixed fallback: the race median would look ahead
    out["recent_stops"] = np.searchsorted(entries, clock, side="right") - np.searchsorted(entries, clock - window, side="right")

    # Gaps on the same lap: the car ahead has already crossed. The car behind has not, so its gap
    # comes from the previous lap and only if that crossing was already visible.
    order = out.sort_values(["lap", "end_s"], kind="stable")
    ahead_end = order.groupby("lap")["end_s"].shift(1)
    behind_end = order.groupby("lap")["end_s"].shift(-1)
    out["gap_ahead_s"] = (order["end_s"] - ahead_end).reindex(out.index)
    out["ahead"] = order.groupby("lap")["driver"].shift(1).reindex(out.index)
    follow = pd.DataFrame({"driver": out["driver"], "gap": (behind_end - order["end_s"]).reindex(out.index),
                           "seen_at": behind_end.reindex(out.index), "who": order.groupby("lap")["driver"].shift(-1).reindex(out.index)})
    last = follow.groupby("driver", sort=False)[["gap", "seen_at", "who"]].shift(1)
    visible = last["seen_at"].le(out["end_s"])
    out["gap_behind_s"], out["behind"] = last["gap"].where(visible), last["who"].where(visible)
    return out


def tyre_stops(frame: pd.DataFrame) -> pd.DataFrame:
    """LABEL ONLY: in-laps followed by a real tyre change (drive-throughs and retirements excluded)."""
    f = frame.sort_values(["driver", "lap"])
    by = f.groupby("driver", sort=False)
    following, after = by["compound"].shift(-1), by["tyre_age"].shift(-1)
    age = pd.to_numeric(f["tyre_age"], errors="coerce")
    fresh = f["compound"].astype(str).ne(following.astype(str)) | ~(pd.to_numeric(after, errors="coerce") > age + .5)
    stop = f["pit_in"].astype(bool) & by["lap"].shift(-1).notna() & fresh
    return pd.DataFrame({"driver": f["driver"].astype(str), "lap": f["lap"].astype(int), "stop": stop,
                         "new_compound": following.where(stop)}).sort_index()


def pit_labels(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """LABEL ONLY: did the car change tyres on laps lap+1..lap+horizon? Unknown when it retired first."""
    f = frame.sort_values(["driver", "lap"]).reset_index(drop=True)
    stop = tyre_stops(f)["stop"]
    rows = []
    for _, index in f.groupby("driver", sort=False).groups.items():
        laps = f.loc[index, "lap"].to_numpy(int)
        stops = laps[stop.loc[index].to_numpy(bool)]
        nxt = np.searchsorted(stops, laps, side="right")
        next_stop = np.where(nxt < len(stops), stops[np.minimum(nxt, max(len(stops) - 1, 0))] if len(stops) else 0, 10 ** 6)
        yes = next_stop <= laps + horizon
        rows.append(pd.DataFrame({"y": yes.astype(float), "known": yes | (laps[-1] >= laps + horizon)}, index=index))
    labels = pd.concat(rows).sort_index()
    return pd.DataFrame({"driver": f["driver"].astype(str), "lap": f["lap"].astype(int), "y": labels["y"], "known": labels["known"]})


def neutralised_between(features: pd.DataFrame, start_s: float, end_s: float) -> bool:
    """LABEL ONLY: any lap finished in (start, end] ran partly under SC, VSC or a red flag."""
    inside = features["end_s"].gt(start_s) & features["end_s"].le(end_s)
    return bool(features.loc[inside, "status"].str.contains(NEUTRALISED, regex=True).any())


def undercut_pairs(frame: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """LABEL ONLY: every stop made close behind another car, and who led after that car's own stop.

    The attacker ends lap c within 3.5 s behind the car directly ahead, stops on lap c+1, and the
    other car stops 1-6 laps later. The duel is scored two laps after the second stop.
    """
    stops = tyre_stops(frame)
    by_driver = {d: g.loc[g["stop"], "lap"].tolist() for d, g in stops.groupby("driver")}
    index = features.set_index(["driver", "lap"])
    ends, entering = index["end_s"].to_dict(), index["pit_in"].to_dict()
    compound = index["compound"].to_dict()
    rows = []
    for row in features.itertuples(index=False):
        attacker, c = row.driver, int(row.lap)
        rival, gap = row.ahead, row.gap_ahead_s
        p = c + 1
        if c < MIN_LAP or not isinstance(rival, str) or not 0 < gap <= UNDERCUT_MAX_GAP_S or p not in by_driver.get(attacker, ()):
            continue
        # Not an undercut when the other car stops on the same lap or has just gone into the pits.
        if row.compound not in DRY or compound.get((rival, c)) not in DRY or p in by_driver.get(rival, ()) or entering.get((rival, c)):
            continue
        answer = next((x for x in by_driver.get(rival, ()) if p < x <= p + UNDERCUT_RESPONSE_LAPS), None)
        base = {"attacker": attacker, "rival": rival, "lap": c, "gap_s": float(gap), "answered": answer is not None,
                "scored": False, "won": np.nan, "delay": np.nan}
        if answer is not None:
            k = answer + 2
            again = any(p < x <= k for x in by_driver[attacker]) or any(answer < x <= k for x in by_driver[rival])
            mine, theirs = ends.get((attacker, k)), ends.get((rival, k))
            dry = compound.get((attacker, p + 1)) in DRY and compound.get((rival, answer + 1)) in DRY
            if not again and dry and mine is not None and theirs is not None and not neutralised_between(features, row.end_s, max(mine, theirs)):
                base.update(scored=True, won=float(mine < theirs), delay=float(answer - p))
        rows.append(base)
    return pd.DataFrame(rows, columns=["attacker", "rival", "lap", "gap_s", "answered", "scored", "won", "delay"])


def rejoin_cases(frame: pd.DataFrame, features: pd.DataFrame) -> list[dict]:
    """LABEL ONLY: real dry stops, seen from one lap before the in-lap, with the true position after the out-lap."""
    stops = tyre_stops(frame)
    index = features.set_index(["driver", "lap"])
    ends = features.pivot(index="lap", columns="driver", values="end_s")
    out = []
    for row in stops.loc[stops["stop"]].itertuples(index=False):
        driver, c, n = row.driver, int(row.lap) - 1, int(row.lap) + 1
        if c < MIN_LAP or (driver, c) not in index.index or n not in ends.index or not np.isfinite(ends.at[n, driver]):
            continue
        start = index.loc[(driver, c)]
        crossing = ends.loc[n].dropna()
        mine = float(crossing[driver])
        others = crossing.drop(driver)
        gaps = mine - others[others < mine]
        out.append({"driver": driver, "lap": c, "new_compound": row.new_compound, "actual_s": mine,
                    "actual_position": 1 + int((others < mine).sum()),
                    "actual_gap_ahead_s": float(gaps.min()) if len(gaps) else None,
                    "neutralised": neutralised_between(features, float(start["end_s"]), mine)})
    return out


# ---------------------------------------------------------------------------- predictions
def field_at(features: pd.DataFrame, driver: str, lap: int) -> tuple[pd.Series, pd.DataFrame]:
    """The selected car and the latest visible row of every other car, on the selected car's clock."""
    mine = features.loc[features["driver"].eq(driver) & features["lap"].eq(lap)]
    if len(mine) != 1:
        raise ValueError(f"missing_state: {driver} has no completed lap {lap}")
    me = mine.iloc[0]
    seen = features.loc[features["end_s"].le(me["end_s"]) & features["lap"].le(lap) & features["driver"].ne(driver)]
    latest = seen.sort_values("end_s", kind="stable").groupby("driver", sort=False).tail(1).copy()
    typical = float(latest["pace_s"].median()) if latest["pace_s"].notna().any() else float(me["pace_s"])
    latest["pace_s"] = latest["pace_s"].fillna(typical)
    # No crossing for two and a half laps: retired, or stopped for long enough not to matter here.
    # A car that already completed our lap is ahead of us however long ago that was.
    recent = me["end_s"] - latest["end_s"] <= 2.5 * latest["pace_s"]
    return me, latest.loc[recent | latest["lap"].eq(lap)].reset_index(drop=True)


def arrivals(me: pd.Series, rivals: pd.DataFrame, loss_s: float, out_share: float) -> tuple[float, np.ndarray]:
    """Expected end of the out-lap for us, and of the same lap for every rival that stays out."""
    finish_lap = int(me["lap"]) + 2
    mine = float(me["end_s"] + 2 * me["pace_s"] + loss_s)
    laps_to_go = finish_lap - rivals["lap"].to_numpy(float)
    # A rival last seen entering the pits still has most of its stop to serve.
    serving = np.where(rivals["pit_in"].to_numpy(bool), out_share * loss_s, 0.0)
    return mine, rivals["end_s"].to_numpy(float) + laps_to_go * rivals["pace_s"].to_numpy(float) + serving


def rejoin_distribution(me: pd.Series, rivals: pd.DataFrame, loss_s: float, params: dict, stop_next=None) -> dict:
    """Position probabilities after the out-lap. `stop_next`: each rival's chance of stopping on its next lap."""
    mine, arrive = arrivals(me, rivals, loss_s, params["out_lap_share"])
    errors = np.asarray(params["own_error_s"], float)[:, None]
    sigma = float(params["rival_sigma_s"])
    chance = np.zeros(len(rivals)) if stop_next is None else np.asarray(stop_next, float)
    # Laps on which a stop would already have cost the rival its full pit loss by our out-lap.
    chances = np.maximum(int(me["lap"]) + 1 - rivals["lap"].to_numpy(int), 0)
    chance = np.where(rivals["pit_in"].to_numpy(bool), 0.0, 1 - (1 - chance) ** chances)
    margin = mine + errors - arrive[None, :]
    ahead = (1 - chance) * ndtr(margin / sigma) + chance * ndtr((margin - loss_s) / sigma)
    pmf = np.zeros((len(errors), len(rivals) + 1))
    pmf[:, 0] = 1.0
    for j in range(len(rivals)):
        p = ahead[:, j:j + 1]
        pmf[:, 1:j + 2] = pmf[:, 1:j + 2] * (1 - p) + pmf[:, :j + 1] * p
        pmf[:, 0] *= 1 - p[:, 0]
    position = pmf.mean(axis=0)
    cumulative = np.cumsum(position)
    quantile = lambda q: 1 + int(np.searchsorted(cumulative, q - 1e-9))
    close = (1 - chance) * (ndtr(margin / sigma) - ndtr((margin - TRAFFIC_GAP_S) / sigma))
    centre = mine + float(np.median(errors))
    gaps = centre - arrive
    front, back = np.where(gaps > 0)[0], np.where(gaps <= 0)[0]
    nearest_front = front[np.argmin(gaps[front])] if len(front) else None
    nearest_back = back[np.argmax(gaps[back])] if len(back) else None
    name = lambda i: None if i is None else str(rivals["driver"].iloc[i])
    return {"position": quantile(.5), "low": quantile(.1), "high": quantile(.9), "probabilities": position,
            "traffic_probability": float(np.mean(1 - np.prod(1 - close, axis=1))), "expected_end_s": centre,
            "car_ahead": name(nearest_front), "gap_ahead_s": None if nearest_front is None else float(gaps[nearest_front]),
            "car_behind": name(nearest_back), "gap_behind_s": None if nearest_back is None else float(-gaps[nearest_back])}


def fixed_loss_position(me: pd.Series, rivals: pd.DataFrame, loss_s: float = 23.0) -> int:
    """The simple rule every blind test is compared with: current gaps plus a flat 23 s stop."""
    level = rivals["end_s"].to_numpy(float) + np.maximum(int(me["lap"]) - rivals["lap"].to_numpy(float), 0) * rivals["pace_s"].to_numpy(float)
    return 1 + int((level < float(me["end_s"]) + loss_s).sum())


def pit_loss(rules: dict, race: str) -> float:
    """Green-flag loss of one stop, fitted on 2022-2024; 23 s where the circuit has no development race."""
    track = track_key(race)
    return float(rules["pit_loss_assumptions_s"].get("spain" if track == "barcelona" else track, 23.0))


def askable(features: pd.DataFrame) -> pd.Series:
    """Rows on which the short-term questions make sense, judged only from that lap itself."""
    return (features["lap"].ge(MIN_LAP) & ~features["pit_in"] & features["compound"].isin(DRY) & features["tyre_age"].notna()
            & ~features["status"].str.contains(NEUTRALISED, regex=True) & ~features["raining"])


def pit_inputs(features: pd.DataFrame) -> pd.DataFrame:
    frame = features.copy()
    for compound in DRY:
        frame[compound] = frame["compound"].eq(compound).astype(int)
    return frame[PIT_FEATURES].astype(float)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def undercut_band(gap_s: float) -> int | None:
    """Index of the gap band, or None outside the studied range."""
    if not 0 < gap_s <= UNDERCUT_MAX_GAP_S:
        return None
    return int(np.searchsorted(UNDERCUT_BANDS, gap_s, side="left")) - 1


class ShortTermModel:
    """Everything fitted on 2022-2024 that the short-term questions need, in one picklable object."""

    def __init__(self, tables: dict, stop_models: dict, recalibration: dict):
        self.tables, self.stop_models, self.recalibration = tables, stop_models, recalibration

    def stop_probability(self, features: pd.DataFrame, horizon: int = PIT_HORIZON, max_tyre_age: int | None = None) -> np.ndarray:
        """Chance of a tyre change on the next `horizon` laps; NaN where tyre data are missing.

        `max_tyre_age`: a lap limit per set announced before the race (Qatar 2023 and 2025). A car
        that reaches it within the horizon, with laps still to run, practically has to stop.
        """
        ok = features["compound"].isin(DRY) & features["tyre_age"].notna()
        result = np.full(len(features), np.nan)
        if ok.any():
            raw = self.stop_models[horizon].predict_proba(pit_inputs(features.loc[ok]))[:, 1]
            intercept, slope = self.recalibration[horizon]
            result[ok.to_numpy()] = 1 / (1 + np.exp(-(intercept + slope * _logit(raw))))
        if max_tyre_age:
            left = np.maximum(max_tyre_age - features["tyre_age"].astype(float), 0)
            forced = (left.le(horizon) & features["laps_left"].gt(left)).to_numpy() & np.isfinite(result)
            result = np.where(forced, np.maximum(result, FORCED_STOP), result)
        return result

    def tyre_age_rule(self, features: pd.DataFrame) -> np.ndarray:
        """The simple rule for rival stops: how often cars on this compound and tyre age stopped."""
        table = self.tables["tyre_age_rule"]
        return np.array([table["rates"].get(f"{c}|{int(min(a // 4, 11))}", table["base"]) if np.isfinite(a) else table["base"]
                         for c, a in zip(features["compound"], features["tyre_age"].astype(float))])

    def rejoin(self, me: pd.Series, rivals: pd.DataFrame, loss_s: float, max_tyre_age: int | None = None) -> dict:
        chance = np.nan_to_num(self.stop_probability(rivals, 1, max_tyre_age)) if len(rivals) else np.zeros(0)
        return rejoin_distribution(me, rivals, loss_s, self.tables["rejoin"], chance)

    def undercut(self, gap_s: float) -> dict | None:
        band = undercut_band(gap_s)
        return None if band is None else dict(self.tables["undercut"]["bands"][band])


# ---------------------------------------------------------------------------- fitting (2022-2024 only)
def _stop_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=.05, max_iter=150, min_samples_leaf=200,
                                          l2_regularization=5, random_state=0)


def _recalibrate(predicted: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression
    fitted = LogisticRegression(C=1e6).fit(_logit(predicted)[:, None], y)
    return float(fitted.intercept_[0]), float(fitted.coef_[0][0])


def race_data(frame: pd.DataFrame, meta: dict, loss_s: float, total_laps: int) -> dict:
    """Features plus labels of one historical race. `total_laps`: the distance known during the race."""
    features = lap_features(frame, total_laps)
    for horizon in (1, PIT_HORIZON):
        labels = pit_labels(frame, horizon)
        features[f"y{horizon}"], features[f"known{horizon}"] = labels["y"].to_numpy(), labels["known"].to_numpy()
    features["season"], features["session_id"] = int(meta["season"]), meta["session_id"]
    cases = [case for case in rejoin_cases(frame, features) if case["new_compound"] in DRY]
    keep = askable(features)
    allowed = set(zip(features.loc[keep, "driver"], features.loc[keep, "lap"]))
    pairs = undercut_pairs(frame, features)
    pairs["session_id"], pairs["season"] = meta["session_id"], int(meta["season"])
    # A duel is only asked about when the attacker's own lap was a normal dry lap.
    pairs = pairs.loc[[(a, int(b)) in allowed for a, b in zip(pairs["attacker"], pairs["lap"])]].reset_index(drop=True)
    return {"meta": meta, "loss_s": loss_s, "features": features, "pairs": pairs,
            "rejoin": [case for case in cases if (case["driver"], case["lap"]) in allowed]}


def _stop_rows(races: list[dict], horizon: int) -> pd.DataFrame:
    rows = pd.concat([r["features"] for r in races], ignore_index=True)
    return rows.loc[askable(rows) & rows[f"known{horizon}"] & rows["laps_left"].gt(horizon)].reset_index(drop=True)


def _rejoin_table(races: list[dict]) -> dict:
    """Own timing error, rival timing error and how much of a stop falls on the out-lap."""
    own, rival, share, prepared = [], [], [], []
    for race in races:
        index = race["features"].set_index(["driver", "lap"])
        ends, entering = index["end_s"].to_dict(), index["pit_in"].to_dict()
        for case in race["rejoin"]:
            if case["neutralised"]:
                continue
            me, others = field_at(race["features"], case["driver"], case["lap"])
            if not np.isfinite(me["pace_s"]):
                continue
            total = case["actual_s"] - me["end_s"] - 2 * me["pace_s"]
            share.append((case["actual_s"] - ends[(case["driver"], case["lap"] + 1)] - me["pace_s"]) / max(total, 1.0))
            prepared.append((race, case, me, others, ends, entering))
    out_share = float(np.clip(np.median(share), .5, 1.0))
    for race, case, me, others, ends, entering in prepared:
        mine, arrive = arrivals(me, others, race["loss_s"], out_share)
        own.append(case["actual_s"] - mine)
        for driver, lap, expected in zip(others["driver"], others["lap"], arrive):
            actual = ends.get((driver, case["lap"] + 2))
            stopped = any(entering.get((driver, x), False) for x in range(int(lap), case["lap"] + 3))
            if actual is not None and not stopped and abs(expected - mine) < 12:
                rival.append(actual - expected)
    spread = float(np.percentile(rival, 75) - np.percentile(rival, 25)) / 1.349
    return {"own_error_s": [round(float(x), 3) for x in np.quantile(own, np.linspace(.025, .975, 39))],
            "rival_sigma_s": round(spread, 3), "out_lap_share": round(out_share, 3), "stops": len(own), "rival_laps": len(rival)}


def _undercut_table(races: list[dict]) -> dict:
    pairs = pd.concat([r["pairs"] for r in races], ignore_index=True)
    scored = pairs.loc[pairs["scored"]]
    bands = []
    for low, high in zip(UNDERCUT_BANDS, UNDERCUT_BANDS[1:]):
        inside = scored.loc[scored["gap_s"].gt(low) & scored["gap_s"].le(high)]
        asked = pairs.loc[pairs["gap_s"].gt(low) & pairs["gap_s"].le(high)]
        bands.append({"low_s": low, "high_s": high, "cases": int(len(inside)), "successes": int(inside["won"].sum()),
                      "rate": round(float(inside["won"].mean()), 4) if len(inside) else round(float(scored["won"].mean()), 4),
                      "attempts": int(len(asked)), "answered_share": round(float(asked["answered"].mean()), 4) if len(asked) else None})
    return {"bands": bands, "base_rate": round(float(scored["won"].mean()), 4), "cases": int(len(scored)),
            "attempts": int(len(pairs)), "answered": int(pairs["answered"].sum()), "response_laps": UNDERCUT_RESPONSE_LAPS}


def _tyre_age_table(rows: pd.DataFrame) -> dict:
    base = float(rows[f"y{PIT_HORIZON}"].mean())
    cells = rows.assign(cell=rows["compound"] + "|" + (rows["tyre_age"].astype(float) // 4).clip(upper=11).astype(int).astype(str))
    grouped = cells.groupby("cell")[f"y{PIT_HORIZON}"].agg(["sum", "size"])
    return {"base": round(base, 5), "rates": {k: round(float((v["sum"] + 20 * base) / (v["size"] + 20)), 5) for k, v in grouped.iterrows()}}


def fit(races: list[dict]) -> ShortTermModel:
    seasons = sorted({int(r["meta"]["season"]) for r in races})
    models, recalibration = {}, {}
    for horizon in (1, PIT_HORIZON):
        rows = _stop_rows(races, horizon)
        x, y = pit_inputs(rows), rows[f"y{horizon}"].to_numpy()
        models[horizon] = _stop_model().fit(x, y)
        # Recalibrate on predictions for seasons the tree model had not seen.
        held = np.zeros(len(rows))
        for season in seasons:
            test = rows["season"].eq(season).to_numpy()
            held[test] = _stop_model().fit(x[~test], y[~test]).predict_proba(x[test])[:, 1]
        recalibration[horizon] = _recalibrate(held, y)
    tables = {"rejoin": _rejoin_table(races), "undercut": _undercut_table(races),
              "tyre_age_rule": _tyre_age_table(_stop_rows(races, PIT_HORIZON))}
    return ShortTermModel(tables, models, recalibration)


def _held_out_score(job: tuple[list[dict], int]) -> tuple[str, dict]:
    races, season = job
    model = fit([r for r in races if r["meta"]["season"] != season])
    held = [r for r in races if r["meta"]["season"] == season]
    errors, simple, covered = [], [], []
    for race in held:
        for case in race["rejoin"]:
            me, others = field_at(race["features"], case["driver"], case["lap"])
            if case["neutralised"] or not np.isfinite(me["pace_s"]):
                continue
            guess = model.rejoin(me, others, race["loss_s"])
            errors.append(abs(guess["position"] - case["actual_position"]))
            simple.append(abs(fixed_loss_position(me, others) - case["actual_position"]))
            covered.append(guess["low"] <= case["actual_position"] <= guess["high"])
    rows = _stop_rows(held, PIT_HORIZON)
    y = rows[f"y{PIT_HORIZON}"].to_numpy()
    duels = pd.concat([r["pairs"] for r in held], ignore_index=True)
    duels = duels.loc[duels["scored"]]
    rates = np.array([model.undercut(g)["rate"] for g in duels["gap_s"]])
    return str(season), {
        "rejoin": {"cases": len(errors), "mae_positions": round(float(np.mean(errors)), 4), "simple_rule_mae": round(float(np.mean(simple)), 4),
                   "range_coverage": round(float(np.mean(covered)), 4)},
        "rival_pit": {"cases": len(rows), "brier": round(float(((model.stop_probability(rows) - y) ** 2).mean()), 5),
                      "simple_rule_brier": round(float(((model.tyre_age_rule(rows) - y) ** 2).mean()), 5)},
        "undercut": {"cases": len(duels), "brier": round(float(((rates - duels["won"]) ** 2).mean()), 5),
                     "simple_rule_brier": round(float(((model.tables["undercut"]["base_rate"] - duels["won"]) ** 2).mean()), 5)}}


def cross_validate(races: list[dict]) -> dict:
    """Leave one development season out: the honest development score, and the only one used for choices."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=len(FIT_SEASONS)) as pool:
        return dict(pool.map(_held_out_score, [(races, season) for season in FIT_SEASONS]))


def build(root: Path = ROOT) -> dict:
    import joblib
    import sklearn
    rules = json.loads((root / "configs" / "rules_dry.json").read_text(encoding="utf-8"))
    manifest = [r for r in json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8")) if r["season"] in FIT_SEASONS]
    digest, races = hashlib.sha256(), []
    for meta in manifest:
        path = root / "data" / "processed" / f"{meta['session_id']}.parquet"
        digest.update(path.read_bytes())
        races.append(race_data(pd.read_parquet(path), meta, pit_loss(rules, meta["race"]), announced_laps(meta, root)))
    model = fit(races)
    target = root / "artifacts" / ARTIFACT
    joblib.dump(model, target)
    info = {"version": f"short-term-{hashlib.sha256(target.read_bytes()).hexdigest()[:12]}",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "seasons": list(FIT_SEASONS), "races": len(races),
            "data_sha256": digest.hexdigest(), "sklearn": sklearn.__version__, "pit_features": PIT_FEATURES,
            "recalibration": {str(k): v for k, v in model.recalibration.items()}, "tables": model.tables,
            "development_leave_one_season_out": cross_validate(races),
            "note": "Fitted on 2022-2024 only. Blind scores on later races are in reports/blind/blind_test.json."}
    (root / "artifacts" / "short_term_metadata.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    # Pickle the class under its import path, not __main__.
    from ml import short_term
    result = short_term.build()
    print(json.dumps({k: result[k] for k in ("version", "races", "recalibration", "tables", "development_leave_one_season_out")}, ensure_ascii=False, indent=1))
