import http.client, json

conn = http.client.HTTPSConnection('api.football-data.org')
headers = {'X-Auth-Token': 'd9081e5f00534d4cb80cf8317aafd667'}
conn.request('GET', '/v4/competitions', headers=headers)
resp = conn.getresponse()
data = json.loads(resp.read())
comps = data.get('competitions', [])
print('Available competitions:')
for c in comps:
    if 'code' in c:
        print(f"{c['code']} - {c['name']} (plan: {c.get('plan','?')})")
