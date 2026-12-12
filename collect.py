import json, random, sqlite3, time
import requests

API = "https://codeforces.com/api/"

def call(method, **params):
    time.sleep(2.1)  # respect the API rate limit
    r = requests.get(API + method, params=params, timeout=120).json()
    if r["status"] != "OK":
        raise RuntimeError(r.get("comment"))
    return r["result"]

db = sqlite3.connect("cf.db")
db.execute("CREATE TABLE IF NOT EXISTS users(handle TEXT PRIMARY KEY, submissions TEXT, ratings TEXT)")

print("downloading user list...")
users = call("user.ratedList", activeOnly="true")
print("found", len(users), "users")

random.seed(42)
for u in random.sample(users, 500):
    h = u["handle"]
    if db.execute("SELECT 1 FROM users WHERE handle=?", (h,)).fetchone():
        continue  # already saved
    try:
        subs = call("user.status", handle=h)
        ratings = call("user.rating", handle=h)
    except Exception as e:
        print("skipped", h, e)
        continue
    db.execute("INSERT INTO users VALUES(?,?,?)", (h, json.dumps(subs), json.dumps(ratings)))
    db.commit()
    print("saved", h)

print("done")