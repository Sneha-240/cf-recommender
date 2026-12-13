import sys, time, threading
from functools import lru_cache
import joblib
import pandas as pd
import requests

saved = joblib.load("model.joblib")
model, features = saved["model"], saved["features"]

lock = threading.Lock()  # one Codeforces request at a time

def call(method, **params):
    for attempt in range(4):
        with lock:
            time.sleep(2.1)
            r = requests.get("https://codeforces.com/api/" + method,
                             params=params, timeout=120).json()
        if r["status"] == "OK":
            return r["result"]
        if "limit" not in r.get("comment", "").lower():
            break  # a real error, such as a wrong handle
        time.sleep(3 * (attempt + 1))  # wait longer each time
    raise ValueError(r.get("comment"))

@lru_cache(maxsize=1)  # download the problem list only once per run
def problemset():
    return call("problemset.problems")["problems"]

def recommend(handle, topic=None):
    subs = call("user.status", handle=handle)
    ratings = call("user.rating", handle=handle)
    if not ratings:
        raise ValueError("This user has no rated contests yet.")

    history, seen = {}, set()
    for s in sorted(subs, key=lambda s: s["creationTimeSeconds"]):
        p = s["problem"]
        key = (p.get("contestId"), p["index"])
        seen.add(key)
        if key[0] and len(s["author"]["members"]) == 1 and key not in history:
            history[key] = {"first": s["creationTimeSeconds"], "tags": set(p["tags"]),
                            "ok": s.get("verdict") == "OK"}

    history = list(history.values())
    now, rating = time.time(), ratings[-1]["newRating"]
    done = [h["ok"] for h in history]
    recent = sum(now - h["first"] <= 30 * 86400 for h in history)

    rows, info = [], []
    for p in problemset():
        r = p.get("rating")
        if (not r or not rating - 200 <= r <= rating + 400
                or "*special" in p["tags"] or "interactive" in p["tags"]
                or (topic and topic not in p["tags"])
                or (p.get("contestId"), p["index"]) in seen):
            continue
        same = [h["ok"] for h in history if h["tags"] & set(p["tags"])]
        tag_rate = (sum(same) + 1) / (len(same) + 2)
        rows.append({
            "user_rating": rating, "problem_rating": r, "rating_gap": r - rating,
            "contests": len(ratings), "attempted_before": len(history),
            "success_rate": (sum(done) + 1) / (len(done) + 2),
            "tag_attempts": len(same), "tag_success_rate": tag_rate,
            "last_30_days": recent})
        info.append({"name": p["name"], "rating": r, "tag_rate": tag_rate,
                     "contest": p["contestId"],
                     "link": f"https://codeforces.com/problemset/problem/{p['contestId']}/{p['index']}"})

    if not rows:
        return rating, []
    out = pd.DataFrame(info)
    out["chance"] = model.predict_proba(pd.DataFrame(rows)[features])[:, 1]
    picks = out[out["chance"].between(0.4, 0.7)]

    if topic:
        # easier to harder, newer problems first among equals
        picks = picks.sort_values(["chance", "contest"], ascending=False)
        if len(picks) > 10:  # spread the 10 across the whole range
            picks = picks.iloc[[round(i * (len(picks) - 1) / 9) for i in range(10)]]
    else:
        picks = picks.sort_values(["tag_rate", "chance"]).head(10)

    return rating, picks.to_dict("records")

if __name__ == "__main__":
    topic = sys.argv[2] if len(sys.argv) > 2 else None
    rating, picks = recommend(sys.argv[1], topic)
    print("Your rating:", rating)
    for x in picks:
        print(f"{x['chance']:.0%}  {x['rating']}  {x['name']}  {x['link']}")