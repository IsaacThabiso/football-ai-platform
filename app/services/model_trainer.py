import json, math, os, logging
from datetime import datetime
from app.config import get_settings
from app.services.neural_net import NeuralNet

logger = logging.getLogger(__name__)
settings = get_settings()

class PureLogisticRegression:
    # (same as before, omitted for brevity)
    def __init__(self, lr=0.01, epochs=200):
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0

    def sigmoid(self, z):
        if z > 500: return 1.0
        if z < -500: return 0.0
        return 1 / (1 + math.exp(-z))

    def fit(self, X, y):
        n, f = len(X), len(X[0])
        self.weights = [0.0] * f
        for _ in range(self.epochs):
            dw = [0.0] * f
            db = 0.0
            for i in range(n):
                linear = sum(self.weights[j] * X[i][j] for j in range(f)) + self.bias
                y_pred = self.sigmoid(linear)
                error = y_pred - y[i]
                for j in range(f):
                    dw[j] += error * X[i][j]
                db += error
            for j in range(f):
                self.weights[j] -= self.lr * dw[j] / n
            self.bias -= self.lr * db / n

    def predict_proba(self, X):
        return [self.sigmoid(sum(self.weights[j]*x[j] for j in range(len(x))) + self.bias) for x in X]

    def predict(self, X):
        return [1 if p >= 0.5 else 0 for p in self.predict_proba(X)]

class ModelTrainer:
    FEATURE_COLUMNS = [
        "home_goals_scored_avg_5","home_goals_conceded_avg_5","home_total_goals_avg_5",
        "home_points_per_game_5","home_goals_scored_avg_10","home_goals_conceded_avg_10",
        "home_total_goals_avg_10","home_points_per_game_10","home_over_25_streak_5",
        "home_btts_streak_5","home_form_trend_points",
        "away_goals_scored_avg_5","away_goals_conceded_avg_5","away_total_goals_avg_5",
        "away_points_per_game_5","away_goals_scored_avg_10","away_goals_conceded_avg_10",
        "away_total_goals_avg_10","away_points_per_game_10","away_over_25_streak_5",
        "away_btts_streak_5","away_form_trend_points",
        "h2h_goals_avg","h2h_home_wins",
        "home_rest_days","away_rest_days",
        "total_goals_avg_combined","form_differential"
    ]

    def __init__(self, model_type='logistic'):
        self.model_type = model_type  # 'logistic' or 'neural'
        self.model = None
        self.metrics = {}

    def train(self, rows):
        X = [[row.get(col, 0) for col in self.FEATURE_COLUMNS] for row in rows]
        y = [row['label'] for row in rows]
        split = int(len(X)*0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        if self.model_type == 'neural':
            self.model = NeuralNet(len(X_train[0]), hidden_size=12, lr=0.01, epochs=500)
            self.model.fit(X_train, y_train)
        else:
            self.model = PureLogisticRegression(lr=0.01, epochs=200)
            self.model.fit(X_train, y_train)
        # Evaluate
        if self.model_type == 'logistic':
            y_prob = self.model.predict_proba(X_test)
            y_pred = self.model.predict(X_test)
        else:
            y_prob = [self.model.forward(x)[1] for x in X_test]
            y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
        acc = sum(1 for p,t in zip(y_pred,y_test) if p==t)/len(y_test)
        brier = sum((p-t)**2 for p,t in zip(y_prob,y_test))/len(y_test)
        loss = -sum(t*math.log(max(p,1e-15)) + (1-t)*math.log(max(1-p,1e-15)) for p,t in zip(y_prob,y_test))/len(y_test)
        self.metrics = {'accuracy': acc, 'brier_score': brier, 'log_loss': loss,
                        'n_train': len(X_train), 'n_test': len(X_test),
                        'trained_at': datetime.now().isoformat()}
        return True, self.metrics

    def predict(self, features):
        if not self.model: return None
        x = [features.get(col, 0) for col in self.FEATURE_COLUMNS]
        if self.model_type == 'logistic':
            proba = self.model.predict_proba([x])[0]
        else:
            _, proba = self.model.forward(x)
        return {
            'predicted_probability': proba,
            'prediction': 'over_2.5' if proba >= 0.5 else 'under_2.5',
            'confidence_score': abs(proba-0.5)*2
        }

    # save/load unchanged (omitted for brevity, use previous version)
    def save_model(self, version=None):
        if not self.model: return False
        os.makedirs('data/models', exist_ok=True)
        version = version or datetime.now().strftime('%Y%m%d_%H%M%S')
        path = f'data/models/lr_{version}.json'
        # save weights for either model
        if self.model_type == 'logistic':
            data = {'type': 'logistic', 'weights': self.model.weights, 'bias': self.model.bias}
        else:
            data = {'type': 'neural', 'w1': self.model.w1, 'b1': self.model.b1, 'w2': self.model.w2, 'b2': self.model.b2}
        with open(path, 'w') as f:
            json.dump(data, f)
        reg = self._load_reg()
        reg[version] = {'model_path': path, 'metrics': self.metrics, 'model_type': self.model_type}
        self._save_reg(reg)
        return True

    def load_model(self, version=None):
        reg = self._load_reg()
        if not reg: return False
        if not version: version = list(reg.keys())[-1]
        info = reg.get(version)
        if not info: return False
        with open(info['model_path']) as f:
            data = json.load(f)
        self.model_type = info.get('model_type', 'logistic')
        if self.model_type == 'logistic':
            self.model = PureLogisticRegression()
            self.model.weights = data['weights']
            self.model.bias = data['bias']
        else:
            self.model = NeuralNet(0)  # dummy, will be overwritten
            self.model.w1 = data['w1']
            self.model.b1 = data['b1']
            self.model.w2 = data['w2']
            self.model.b2 = data['b2']
        return True

    def _load_reg(self):
        try:
            with open(settings.model_registry_path) as f: return json.load(f)
        except: return {}
    def _save_reg(self, reg):
        os.makedirs('data/models', exist_ok=True)
        with open(settings.model_registry_path, 'w') as f: json.dump(reg, f)

trainer = ModelTrainer(model_type='neural')  # change to 'neural' for neural net
