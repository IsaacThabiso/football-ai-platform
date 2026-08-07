import http.client
import json
from datetime import datetime, timedelta
from app.cache import cache

class FootballDataService:
    BASE_HOST = 'api.football-data.org'

    def __init__(self, token):
        self.token = token

    def _request(self, path):
        cached = cache.get(f'api:{path}')
        if cached: return cached
        conn = http.client.HTTPSConnection(self.BASE_HOST)
        headers = {'X-Auth-Token': self.token} if self.token else {}
        conn.request('GET', '/v4/' + path, headers=headers)
        resp = conn.getresponse()
        if resp.status == 200:
            data = json.loads(resp.read())
            cache.set(f'api:{path}', data, ttl=900)
            return data
        return None

    def get_matches(self, competition_id):
        today = datetime.now().strftime('%Y-%m-%d')
        future = (datetime.now()+timedelta(days=7)).strftime('%Y-%m-%d')
        data = self._request(f'competitions/{competition_id}/matches?dateFrom={today}&dateTo={future}&status=SCHEDULED')
        return data.get('matches', []) if data else []

    def get_historical_matches(self, competition_id, days_back=30):
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now()-timedelta(days=days_back)).strftime('%Y-%m-%d')
        data = self._request(f'competitions/{competition_id}/matches?dateFrom={start_date}&dateTo={end_date}&status=FINISHED')
        return data.get('matches', []) if data else []

football_data_service = FootballDataService('')
def set_token(t): football_data_service.token = t
