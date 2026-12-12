import sys, time
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier

def call(method, **params):
    time.sleep(2.1)
    r = requests.get("https://codeforces.com/api/" + method, params=params, timeout=120).json()
    if r["status"] != "OK":
        raise SystemExit(r.get("comment"))
    return r["result"]

handle = sys.argv[1]
df = pd.read_csv("dataset.csv")
features = [c for c in df.columns if c not in ("handle", "time", "solved")]
model = HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=42)
model.fit(df[features], df["solved"])

subs = call("user.status", handle=handle)
ratings = call("user.rating", handle=handle)
if not ratings:
    raise SystemExit("This user has no rated contests yet.")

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
for p in call("problemset.problems")["problems"]:
    r = p.get("rating")
    if (not r or not rating - 200 <= r <= rating + 400 or "*special" in p["tags"]
            or "interactive" in p["tags"]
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
                 "link": f"https://codeforces.com/problemset/problem/{p['contestId']}/{p['index']}"})

if not rows:
    raise SystemExit("No unsolved problems found in this rating range.")

out = pd.DataFrame(info)
out["chance"] = model.predict_proba(pd.DataFrame(rows)[features])[:, 1]
picks = out[out["chance"].between(0.4, 0.7)].sort_values(["tag_rate", "chance"]).head(10)

print("Your rating:", rating)
for _, x in picks.iterrows():
    print(f"{x['chance']:.0%}  {x['rating']}  {x['name']}  {x['link']}")
if picks.empty:
    print("Nothing in the 40-70% range.")