import http.client, json

conn = http.client.HTTPSConnection('api.football-data.org')
headers = {'X-Auth-Token': 'd9081e5f00534d4cb80cf8317aafd667'}
# Try a wide date range for finished matches
conn.request('GET', '/v4/competitions/BSA/matches?dateFrom=2026-05-01&dateTo=2026-07-11&status=FINISHED', headers=headers)
resp = conn.getresponse()
data = json.loads(resp.read())
print(f"Status: {resp.status}")
print(f"Count: {data.get('resultSet',{}).get('count',0)}")
matches = data.get('matches', [])
if matches:
    print("First match:", matches[0]['utcDate'], matches[0]['homeTeam']['name'], matches[0]['awayTeam']['name'])
else:
    print("No matches returned. Response snippet:", str(data)[:300])
