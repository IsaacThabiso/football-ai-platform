import sqlite3
conn = sqlite3.connect('football.db')
rows = conn.execute("SELECT id, match_date FROM matches WHERE status='SCHEDULED' LIMIT 5").fetchall()
for r in rows:
    print(f'ID: {r[0]}, Date: {r[1]}')
conn.close()
