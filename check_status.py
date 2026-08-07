import sqlite3
conn = sqlite3.connect('football.db')
rows = conn.execute("SELECT DISTINCT status FROM matches").fetchall()
print('Statuses found:')
for r in rows:
    print(r[0])
conn.close()
