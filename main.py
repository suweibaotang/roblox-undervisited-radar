#!/usr/bin/env python3
"""Undervisited Radar: rank the eligible games likeliest to break out.

Contract (RULES.txt): for each case the program reads the snapshot from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.
An offline fallback (python3 main.py <snapshot.in>) prints the answer.

Model, fitted on the 12 public practice snapshots:
  * Project each eligible game's next 30 days: its recent daily level
    grown at its fitted log-slope, the growth damped by a staying-power
    quality built from favorites share and session length, and capped.
    Score mostly on log(projected / visits still needed to reach 100k).
  * Penalize one-day spikes and two-day level jumps on established
    games, late three-day declines, and old games that are not growing.
  * Week gate: when the established games (25k+ visits) are shrinking
    as a group, the week is a no-breakout week and the answer is empty.
"""

import json
import math
import os
import sys

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10

# Weights fitted on the practice snapshots (local score sum 8.92 / 13,
# 12 of 13 public examples passed at their bars).
W = {
    "q_fav": 0.360355,
    "q_sess": 0.686452,
    "cap_mult": 6.14,
    "w_proj": 0.924348,
    "w_slope": 0.239,
    "w_fav": 0.575823,
    "w_sess": 0.293749,
    "w_spike": 0.817132,
    "w_share": 1.0,
    "w_old": 0.3,
    "w_decay": 2.0,
    "thr": 0.07,
    "drift_adj": -0.202747,
    "gate_drift": 0.941024,
    "gate_med": 0.874363,
}


def game_features(game):
    daily = [float(x) for x in game["daily_visits"]]
    n = len(daily)
    visits = game["visits"]
    active_idx = [i for i, x in enumerate(daily) if x > 0]
    active = [daily[i] for i in active_idx]

    last3 = sum(daily[-3:]) / 3.0
    slope = 0.0
    if len(active_idx) >= 3:
        xs = [float(i) for i in active_idx]
        ys = [math.log(daily[i] + 3.0) for i in active_idx]
        ws = [1.0 + 0.12 * i for i in active_idx]
        sw = sum(ws)
        mx = sum(w * x for w, x in zip(ws, xs)) / sw
        my = sum(w * y for w, y in zip(ws, ys)) / sw
        den = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
        if den > 0:
            slope = sum(
                w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys)
            ) / den

    med_active = sorted(active)[len(active) // 2] if active else 0.0
    last = daily[-1] if daily else 0.0
    spike = last / max(1.0, med_active) if med_active > 0 else 1.0
    total14 = sum(daily)
    last_share = last / total14 if total14 > 0 else 0.0
    decay = (
        1.0
        if (n >= 3 and daily[-1] < daily[-2] <= daily[-3] and daily[-3] > 0)
        else 0.0
    )
    fav_ratio = game["favorites"] / max(1, visits)

    return {
        "last3": last3,
        "slope": slope,
        "spike": spike,
        "last_share": last_share,
        "fav": fav_ratio,
        "sess": float(game["avg_session_min"]),
        "days": int(game["days_since_release"]),
        "visits": visits,
        "n_active": len(active),
        "decay": decay,
    }


def game_score(f, w=W):
    """Higher = likelier to reach 100k total visits within 30 days."""
    growth = max(-0.06, min(0.22, f["slope"]))
    quality = w["q_fav"] * min(f["fav"], 0.13) / 0.13 + w["q_sess"] * min(
        f["sess"], 30.0
    ) / 30.0
    persist = 0.35 + 0.65 * quality
    level = f["last3"]
    cap = level * w["cap_mult"]
    future = 0.0
    current = level
    step = 1.0 + growth * persist
    for _ in range(30):
        future += current
        current *= step
        if current > cap:
            current = cap
    need = max(1.0, BREAKOUT_TARGET - f["visits"])
    proj_ratio = future / need

    score = w["w_proj"] * math.log(max(1e-3, proj_ratio))
    score += w["w_slope"] * f["slope"] * 10.0
    score += w["w_fav"] * (f["fav"] - 0.05) * 10.0
    score += w["w_sess"] * (min(f["sess"], 35.0) - 13.0) / 10.0
    if f["days"] > 10:
        # A one-day spike on an established, otherwise flat game fades.
        if f["spike"] > 3.0:
            score -= w["w_spike"] * math.log(f["spike"] / 3.0 + 1.0)
        if f["last_share"] > 0.45 and f["n_active"] >= 10:
            score -= w["w_share"] * (f["last_share"] - 0.45) * 4.0
        # Three straight down days at the end: momentum is gone.
        score -= w["w_decay"] * f["decay"]
    # Old and not growing: dead.
    if f["days"] > 120 and f["slope"] < 0.02:
        score -= w["w_old"]
    return score


def established_drift(games):
    """How the 25k+ games' daily visits moved over the snapshot window.

    Returns (total last-3 / first-3 ratio, median per-game ratio). In a
    week where nothing breaks out the established games shrink as a
    group; in every breakout week of the practice set they do not.
    """
    est = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]
    if not est:
        return 1.0, 1.0
    first = sum(sum(g["daily_visits"][:3]) for g in est)
    last = sum(sum(g["daily_visits"][-3:]) for g in est)
    drift = (last + 1.0) / (first + 1.0)
    ratios = []
    for g in est:
        head = sum(g["daily_visits"][:3])
        if head > 50:
            ratios.append(sum(g["daily_visits"][-3:]) / head)
    ratios.sort()
    median = ratios[len(ratios) // 2] if ratios else 1.0
    return drift, median


def rank_snapshot(snapshot, w=W):
    games = snapshot.get("games", [])
    if not games:
        return []
    drift, median = established_drift(games)
    if drift < w["gate_drift"] and median < w["gate_med"]:
        return []
    threshold = w["thr"] - w["drift_adj"] * (drift - 1.0)
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        scored.append((game_score(game_features(g)), g["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for s, gid in scored if s >= threshold][:MAX_PICKS]


def solve_text(text):
    snapshot = json.loads(text)
    return {"ranked": rank_snapshot(snapshot)}


def main():
    if os.path.isdir(INPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        for name in sorted(os.listdir(INPUT_DIR)):
            if not name.endswith(".in"):
                continue
            case_id = name[:-3]
            with open(os.path.join(INPUT_DIR, name), encoding="utf-8") as fh:
                answer = solve_text(fh.read())
            out_path = os.path.join(OUTPUT_DIR, case_id + ".out")
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(answer) + "\n")
        return
    # Offline fallback: python3 main.py <snapshot.in> prints the answer.
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as fh:
            print(json.dumps(solve_text(fh.read())))
        return
    print(json.dumps({"ranked": []}))


if __name__ == "__main__":
    main()
