import sqlite3, json
from app.database import get_connection
from app.services.data_ingestion import football_data_service

class DataProcessor:
    def __init__(self):
        pass

    def get_or_create_team(self, team_data):
        conn = get_connection()
        name = team_data.get('name', 'Unknown')
        short = team_data.get('shortName', name[:3])
        row = conn.execute('SELECT id FROM teams WHERE short_name=?', (short,)).fetchone()
        if row:
            conn.close()
            return row['id']
        conn.execute('INSERT INTO teams (name, short_name, country) VALUES (?,?,?)',
                     (name, short, team_data.get('area',{}).get('name','')))
        conn.commit()
        tid = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
        conn.close()
        return tid

    def process_match(self, match_data):
        conn = get_connection()
        ext_id = str(match_data['id'])
        exist = conn.execute('SELECT id FROM matches WHERE external_id=?', (ext_id,)).fetchone()
        if exist:
            conn.close()
            return exist['id']
        home_id = self.get_or_create_team(match_data['homeTeam'])
        away_id = self.get_or_create_team(match_data['awayTeam'])
        match_date = match_data['utcDate'].replace('Z','+00:00')
        # Extract scores if available (for finished matches)
        score = match_data.get('score', {}).get('fullTime', {})
        home_score = score.get('home')
        away_score = score.get('away')
        conn.execute('''INSERT INTO matches (external_id, home_team_id, away_team_id, match_date, league, season, status, home_score, away_score, match_data)
            VALUES (?,?,?,?,?,?,?,?,?,?)''',
            (ext_id, home_id, away_id, match_date, match_data['competition']['name'],
             match_data['season']['startDate'][:4], match_data.get('status','SCHEDULED'),
             home_score, away_score, json.dumps(match_data)))
        conn.commit()
        mid = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
        conn.close()
        return mid

    def ingest_upcoming_matches(self, competition_id='PL'):
        matches = football_data_service.get_matches(competition_id)
        ids = [self.process_match(m) for m in matches]
        return [i for i in ids if i]

    def ingest_historical_matches(self, competition_id='PL', days=30):
        matches = football_data_service.get_historical_matches(competition_id, days)
        ids = [self.process_match(m) for m in matches]
        return [i for i in ids if i]
