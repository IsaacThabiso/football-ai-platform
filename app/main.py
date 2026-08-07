from flask import Flask, request, jsonify, render_template
from app.database import init_db, get_connection
from app.services.data_processor import DataProcessor
from app.services.feature_engineering import FeatureEngineer
from app.services.model_trainer import trainer
from app.config import get_settings
from app.cache import cache
from app.services.data_ingestion import football_data_service, set_token
import logging

settings = get_settings()
set_token(settings.football_data_api_token)
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)

def simple_explain(prediction, probability, confidence):
    if prediction == 'over_2.5':
        return f"High chance of over 2.5 goals (confidence: {confidence:.0%})."
    else:
        return f"Likely under 2.5 goals (confidence: {confidence:.0%})."

@app.route('/')
def root():
    return {"message": "Football AI Platform", "version": "0.1.0"}

@app.route('/api/v1/health')
def health():
    return {"status": "healthy", "model_loaded": trainer.model is not None}

@app.route('/api/v1/ingest', methods=['POST'])
def ingest():
    comp = request.args.get('competition_id', 'PL')
    dp = DataProcessor()
    ids = dp.ingest_upcoming_matches(comp)
    return jsonify({"message": f"Ingested {len(ids)} upcoming matches", "match_ids": ids})

@app.route('/api/v1/ingest_history', methods=['POST'])
def ingest_history():
    comp = request.args.get('competition_id', 'PL')
    days = int(request.args.get('days', 30))
    dp = DataProcessor()
    ids = dp.ingest_historical_matches(comp, days)
    return jsonify({"message": f"Ingested {len(ids)} historical matches", "match_ids": ids})

@app.route('/api/v1/matches')
def get_matches():
    conn = get_connection()
    rows = conn.execute('SELECT * FROM matches ORDER BY match_date ASC LIMIT 20').fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route('/api/v1/predict', methods=['POST'])
def predict():
    data = request.get_json()
    match_id = data.get('match_id')
    conn = get_connection()
    match = conn.execute('SELECT * FROM matches WHERE id=?', (match_id,)).fetchone()
    if not match:
        conn.close()
        return jsonify({"error": "Match not found"}), 404
    fe = FeatureEngineer()
    features = fe.build_match_features(match)
    result = trainer.predict(features)
    if not result:
        conn.close()
        return jsonify({"error": "Prediction failed"}), 500
    home_row = conn.execute('SELECT name FROM teams WHERE id=?', (match['home_team_id'],)).fetchone()
    away_row = conn.execute('SELECT name FROM teams WHERE id=?', (match['away_team_id'],)).fetchone()
    home_name = home_row['name'] if home_row else 'Home'
    away_name = away_row['name'] if away_row else 'Away'
    conn.close()
    explanation = simple_explain(result['prediction'], result['predicted_probability'], result['confidence_score'])
    return jsonify({
        "match_id": match['id'],
        "home_team": home_name,
        "away_team": away_name,
        "prediction": result['prediction'],
        "probability": result['predicted_probability'],
        "confidence": result['confidence_score'],
        "explanation": explanation
    })

@app.route('/dashboard')
def dashboard():
    conn = get_connection()
    matches = conn.execute(
        "SELECT m.*, h.name as home_name, a.name as away_name FROM matches m JOIN teams h ON m.home_team_id=h.id JOIN teams a ON m.away_team_id=a.id WHERE m.status='TIMED' ORDER BY m.match_date"
    ).fetchall()
    conn.close()
    predictions = []
    fe = FeatureEngineer()
    for m in matches:
        features = fe.build_match_features(m)
        res = trainer.predict(features)
        if res:
            explanation = simple_explain(res['prediction'], res['predicted_probability'], res['confidence_score'])
            predictions.append({
                'match_date': m['match_date'],
                'home_name': m['home_name'],
                'away_name': m['away_name'],
                'prediction': res['prediction'],
                'probability': res['predicted_probability'],
                'confidence': res['confidence_score'],
                'explanation': explanation
            })
    return render_template('dashboard.html', predictions=predictions)

if __name__ == '__main__':
    init_db()
    trainer.load_model()
    app.run(host='127.0.0.1', port=8000, debug=True)