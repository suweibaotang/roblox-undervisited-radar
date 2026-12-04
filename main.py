#!/usr/bin/env python3
"""Undervisited Radar: rank eligible Roblox games likeliest to break out.

Reads every snapshot in /input/<id>.in and writes the ranked picks to
/output/<id>.out as {"ranked": [...]}. A local fallback (snapshot path in
argv[1], answer to stdout) exists only for offline testing; the grader
uses the /input -> /output file contract from RULES.txt.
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

# Fitted on the 12 public practice snapshots (see weights.json notes in
# the build history): projection of the next 30 days from the recent
# daily level grown at the fitted log-slope, damped by a staying-power
# quality built from favorites share and session length.
WEIGHTS = {
    "q_fav": 0.50,
    "q_sess": 0.50,
    "cap_mult": 8.0,
    "w_proj": 1.00,
    "w_slope": 0.30,
    "w_accel": 0.30,
    "w_fav": 0.30,
    "w_sess": 0.30,
    "w_spike": 1.00,
    "w_share": 1.00,
    "w_new": 0.30,
    "w_old": 0.30,
    "thr": 0.00,
    "drift_adj": 0.50,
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
        xs, ys, ws = [], [], []
        for i in active_idx:
            xs.append(float(i))
            ys.append(math.log(daily[i] + 3.0))
            ws.append(1.0 + 0.12 * i)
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
    prev3 = sum(daily[-6:-3]) / 3.0 if n >= 6 else last3
    accel = (last3 + 5.0) / (prev3 + 5.0)
    fav_ratio = game["favorites"] / max(1, visits)

    return {
        "last3": last3,
        "slope": slope,
        "spike": spike,
        "last_share": last_share,
        "accel": accel,
        "fav": fav_ratio,
        "sess": float(game["avg_session_min"]),
        "days": int(game["days_since_release"]),
        "visits": visits,
        "n_active": len(active),
    }


def game_score(f, w):
    """Higher = likelier to reach 100k total visits within 30 days."""
    growth = max(-0.06, min(0.22, f["slope"]))
    quality = w["q_fav"] * min(f["fav"], 0.13) / 0.13 + w["q_sess"] * min(
        f["sess"], 30.0
    ) / 30.0
    persist = 0.35 + 0.65 * quality
    level = f["last3"]
    future = 0.0
    current = level
    cap = level * w["cap_mult"]
    for _ in range(30):
        future += current
        current *= 1.0 + growth * persist
        if current > cap:
            current = cap
    need = max(1.0, BREAKOUT_TARGET - f["visits"])
    proj_ratio = future / need

    score = w["w_proj"] * math.log(max(1e-3, proj_ratio))
    score += w["w_slope"] * f["slope"] * 10.0
    score += w["w_accel"] * math.log(max(0.2, f["accel"]))
    score += w["w_fav"] * (f["fav"] - 0.05) * 10.0
    score += w["w_sess"] * (min(f["sess"], 35.0) - 13.0) / 10.0
    # One-day spike on an established, otherwise flat game fades fast.
    if f["spike"] > 3.0 and f["days"] > 10:
        score -= w["w_spike"] * math.log(f["spike"] / 3.0 + 1.0)
    if f["last_share"] > 0.45 and f["days"] > 10 and f["n_active"] >= 10:
        score -= w["w_share"] * (f["last_share"] - 0.45) * 4.0
    # Brand-new launch already pulling real traffic can explode.
    if f["days"] <= 5 and f["last3"] >= 250:
        score += w["w_new"]
    # Old and not growing: dead.
    if f["days"] > 120 and f["slope"] < 0.02:
        score -= w["w_old"]
    return score


def rank_snapshot(snapshot, w=WEIGHTS):
    games = snapshot.get("games", [])
    if not games:
        return []
    width = max(len(g["daily_visits"]) for g in games)
    totals = [0.0] * width
    for g in games:
        for i, v in enumerate(g["daily_visits"]):
            totals[i] += v
    if width >= 6:
        drift = (sum(totals[-3:]) + 1.0) / (sum(totals[:3]) + 1.0)
    else:
        drift = 1.0
    threshold = w["thr"] - w["drift_adj"] * (drift - 1.0)

    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        scored.append((game_score(game_features(g), w), g["id"]))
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
