import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.database import SessionLocal
from app.services.feature_engineering import FeatureEngineer
from app.services.model_trainer import trainer


def train():
    print("Starting model training...")
    db = SessionLocal()
    try:
        engineer = FeatureEngineer(db)
        print("Building training dataset...")
        df = engineer.build_training_dataset(n_matches=1000)
        if df is None or len(df) < 50:
            print(f"ERROR: Insufficient data. Samples: {len(df) if df is not None else 0}")
            return
        print(f"Training dataset: {len(df)} samples, Positive rate: {df['label'].mean():.2%}")
        success, metrics = trainer.train(df)
        if success:
            print("=" * 50)
            print("TRAINING SUCCESSFUL")
            print("=" * 50)
            print(f"Accuracy: {metrics.get('accuracy', 'N/A'):.3f}")
            print(f"Brier Score: {metrics.get('brier_score', 'N/A'):.4f}")
            print(f"Log Loss: {metrics.get('log_loss', 'N/A'):.4f}")
            if trainer.save_model():
                print("Model saved successfully!")
        else:
            print(f"TRAINING FAILED: {metrics.get('error')}")
    finally:
        db.close()


if __name__ == "__main__":
    train()
