import sqlite3
from datetime import datetime
from app.database import get_connection

class FeatureEngineer:
    def __init__(self):
        pass

    def get_team_recent_matches(self, team_id, before_date, n_matches=10):
        conn = get_connection()
        rows = conn.execute(
            'SELECT * FROM matches WHERE (home_team_id=? OR away_team_id=?) AND status="FINISHED" AND match_date < ? ORDER BY match_date DESC LIMIT ?',
            (team_id, team_id, before_date, n_matches)
        ).fetchall()
        conn.close()
        return rows

    def calculate_h2h(self, home_id, away_id, before_date, n=3):
        conn = get_connection()
        rows = conn.execute(
            """SELECT * FROM matches
               WHERE ((home_team_id=? AND away_team_id=?) OR (home_team_id=? AND away_team_id=?))
               AND status='FINISHED' AND match_date < ?
               ORDER BY match_date DESC LIMIT ?""",
            (home_id, away_id, away_id, home_id, before_date, n)
        ).fetchall()
        conn.close()
        if not rows:
            return {'h2h_goals_avg': 0.0, 'h2h_home_wins': 0}
        total_goals = 0
        home_wins = 0
        for m in rows:
            total_goals += (m['home_score'] or 0) + (m['away_score'] or 0)
            if m['home_team_id'] == home_id and (m['home_score'] or 0) > (m['away_score'] or 0):
                home_wins += 1
        return {
            'h2h_goals_avg': total_goals / len(rows),
            'h2h_home_wins': home_wins
        }

    def calculate_rest_days(self, team_id, before_date):
        conn = get_connection()
        row = conn.execute(
            "SELECT match_date FROM matches WHERE (home_team_id=? OR away_team_id=?) AND status='FINISHED' AND match_date < ? ORDER BY match_date DESC LIMIT 1",
            (team_id, team_id, before_date)
        ).fetchone()
        conn.close()
        if row:
            last_date = datetime.fromisoformat(row['match_date'])
            delta = datetime.fromisoformat(before_date) - last_date
            return delta.days
        return 7

    def calculate_team_form(self, team_id, before_date):
        matches = self.get_team_recent_matches(team_id, before_date)
        if not matches:
            return self._empty_form()
        goals_scored = []
        goals_conceded = []
        points = []
        total_goals = []
        for m in matches:
            if m['home_team_id'] == team_id:
                scored = m['home_score'] or 0
                conceded = m['away_score'] or 0
            else:
                scored = m['away_score'] or 0
                conceded = m['home_score'] or 0
            goals_scored.append(scored)
            goals_conceded.append(conceded)
            total_goals.append(scored + conceded)
            if scored > conceded:
                points.append(3)
            elif scored == conceded:
                points.append(1)
            else:
                points.append(0)
        n = len(matches)
        def avg(lst, k):
            return sum(lst[:k]) / min(k, len(lst))
        return {
            'goals_scored_avg_5': avg(goals_scored, 5),
            'goals_conceded_avg_5': avg(goals_conceded, 5),
            'total_goals_avg_5': avg(total_goals, 5),
            'points_per_game_5': avg(points, 5),
            'goals_scored_avg_10': avg(goals_scored, 10),
            'goals_conceded_avg_10': avg(goals_conceded, 10),
            'total_goals_avg_10': avg(total_goals, 10),
            'points_per_game_10': avg(points, 10),
            'over_25_streak_5': sum(1 for g in total_goals[:5] if g > 2.5),
            'btts_streak_5': sum(1 for i in range(min(5, n)) if goals_scored[i] > 0 and goals_conceded[i] > 0),
            'form_trend_points': sum(points[:3])
        }

    def _empty_form(self):
        return {k: 0.0 for k in [
            'goals_scored_avg_5','goals_conceded_avg_5','total_goals_avg_5',
            'points_per_game_5','goals_scored_avg_10','goals_conceded_avg_10',
            'total_goals_avg_10','points_per_game_10','over_25_streak_5',
            'btts_streak_5','form_trend_points'
        ]}

    def build_match_features(self, match):
        home_f = self.calculate_team_form(match['home_team_id'], match['match_date'])
        away_f = self.calculate_team_form(match['away_team_id'], match['match_date'])
        h2h = self.calculate_h2h(match['home_team_id'], match['away_team_id'], match['match_date'])
        features = {}
        for k, v in home_f.items():
            features[f'home_{k}'] = v
        for k, v in away_f.items():
            features[f'away_{k}'] = v
        features['h2h_goals_avg'] = h2h['h2h_goals_avg']
        features['h2h_home_wins'] = h2h['h2h_home_wins']
        features['home_rest_days'] = self.calculate_rest_days(match['home_team_id'], match['match_date'])
        features['away_rest_days'] = self.calculate_rest_days(match['away_team_id'], match['match_date'])
        features['total_goals_avg_combined'] = (home_f['total_goals_avg_5'] + away_f['total_goals_avg_5']) / 2
        features['form_differential'] = home_f['form_trend_points'] - away_f['form_trend_points']
        return features
