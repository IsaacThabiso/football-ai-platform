import sqlite3
conn = sqlite3.connect('football.db')
rows = conn.execute("SELECT id, match_date, status FROM matches WHERE match_date > datetime('now') LIMIT 10").fetchall()
print('Future matches:')
for r in rows:
    print(f'ID: {r[0]}, Date: {r[1]}, Status: {r[2]}')
conn.close()
