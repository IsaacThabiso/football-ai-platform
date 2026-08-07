import http.client, json
conn = http.client.HTTPConnection('127.0.0.1', 8000)
comps = ['BSA','PL','BL1','FL1','SA','PD','DED','PPL','ELC']
for comp in comps:
    print(f'Ingesting {comp}...')
    conn.request('POST', f'/api/v1/ingest_history?competition_id={comp}&days=180')
    resp = conn.getresponse()
    print(comp, 'history:', resp.read().decode())
    conn.request('POST', f'/api/v1/ingest?competition_id={comp}')
    resp = conn.getresponse()
    print(comp, 'upcoming:', resp.read().decode())
conn.close()
print('Done ingesting all competitions.')
