import sys, os, math
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.database import get_connection, init_db
from app.services.feature_engineering import FeatureEngineer
from app.services.model_trainer import trainer

def train():
    init_db()
    conn = get_connection()
    rows = conn.execute("SELECT * FROM matches WHERE status='FINISHED' AND home_score IS NOT NULL").fetchall()
    conn.close()

    if len(rows) < 20:
        print(f"Insufficient historical data. Need at least 20 finished matches, got {len(rows)}.")
        print("Add historical match data first or use more competitions.")
        return

    fe = FeatureEngineer()
    training_rows = []
    for match in rows:
        features = fe.build_match_features(match)
        if features:
            total_goals = (match['home_score'] or 0) + (match['away_score'] or 0)
            features['label'] = 1 if total_goals > 2.5 else 0
            training_rows.append(features)

    print(f"Training on {len(training_rows)} matches")
    success, metrics = trainer.train(training_rows)
    if success:
        print("Training successful!")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        trainer.save_model()
        print("Model saved.")
    else:
        print("Training failed.")

if __name__ == '__main__':
    train()
