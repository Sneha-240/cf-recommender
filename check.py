import json, sqlite3

db = sqlite3.connect("cf.db")
rows = db.execute("SELECT submissions FROM users").fetchall()
subs = [s for (text,) in rows for s in json.loads(text)]
print("users:", len(rows))
print("submissions:", len(subs))
print("accepted:", sum(s.get("verdict") == "OK" for s in subs))