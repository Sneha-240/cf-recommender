import json, sqlite3
import pandas as pd

DAY = 24 * 3600
db = sqlite3.connect("cf.db")
users = [(h, json.loads(s), json.loads(r)) for h, s, r in
         db.execute("SELECT handle, submissions, ratings FROM users")]

rows = []
for handle, subs, ratings in users:
    # 1. keep one entry per problem, based on the first submission
    problems = {}
    for s in sorted(subs, key=lambda s: s["creationTimeSeconds"]):
        p = s["problem"]
        if "contestId" not in p or len(s["author"]["members"]) != 1:
            continue  # skip unusual and team submissions
        key = (p["contestId"], p["index"])
        if key not in problems:
            problems[key] = {"first": s["creationTimeSeconds"],
                             "rating": p.get("rating"),
                             "tags": set(p["tags"]),
                             "first_ok": s.get("verdict") == "OK"}

    # 2. build features using only what was known before time t
    history = []
    for a in problems.values():
        t = a["first"]
        past = [r for r in ratings if r["ratingUpdateTimeSeconds"] < t]
        if past and a["rating"]:
            done = [h["first_ok"] for h in history]
            same_tag = [h["first_ok"] for h in history if h["tags"] & a["tags"]]
            rows.append({
                "handle": handle,
                "time": t,
                "user_rating": past[-1]["newRating"],
                "problem_rating": a["rating"],
                "rating_gap": a["rating"] - past[-1]["newRating"],
                "contests": len(past),
                "attempted_before": len(history),
                "success_rate": (sum(done) + 1) / (len(done) + 2),
                "tag_attempts": len(same_tag),
                "tag_success_rate": (sum(same_tag) + 1) / (len(same_tag) + 2),
                "last_30_days": sum(t - h["first"] <= 30 * DAY for h in history),
                "solved": int(a["first_ok"]),  # accepted on the first try
            })
        history.append(a)

df = pd.DataFrame(rows).sort_values("time")
df.to_csv("dataset.csv", index=False)
print("rows:", len(df))
print("users:", df["handle"].nunique())
print("solved share:", round(df["solved"].mean(), 3))
print(df.head())