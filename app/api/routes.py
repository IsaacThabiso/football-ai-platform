from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional, List, Dict
from datetime import datetime
import logging

from app.database import get_db
from app.models.db_models import Match, Team, Prediction
from app.services.data_ingestion import football_data_service
from app.services.data_processor import DataProcessor
from app.services.feature_engineering import FeatureEngineer
from app.services.model_trainer import trainer
from app.cache import cache

logger = logging.getLogger(__name__)
router = APIRouter()


class PredictionRequest(BaseModel):
    match_id: int
    prediction_type: str = "over_2_5"


class PredictionResponse(BaseModel):
    match_id: int
    home_team: str
    away_team: str
    match_date: str
    prediction_type: str
    predicted_probability: float
    prediction: str
    confidence_score: float
    explanation: str
    explanation_type: str
    data_tier: str
    staleness_warning: bool
    model_version: str
    created_at: str


class MatchResponse(BaseModel):
    id: int
    home_team: str
    away_team: str
    match_date: str
    league: str
    status: str
    home_score: Optional[int]
    away_score: Optional[int]


class HealthResponse(BaseModel):
    status: str
    version: str
    redis_connected: bool
    model_loaded: bool
    api_connected: bool


def generate_template_explanation(result: Dict, features: Dict, home_team: Team, away_team: Team) -> str:
    factors = []
    proba = result["predicted_probability"]
    if features.get("home_total_goals_avg_5", 0) > 2.5:
        factors.append(f"{home_team.name} average {features['home_total_goals_avg_5']:.1f} total goals recently")
    if features.get("away_total_goals_avg_5", 0) > 2.5:
        factors.append(f"{away_team.name} average {features['away_total_goals_avg_5']:.1f} total goals recently")
    if features.get("home_over_25_streak_5", 0) >= 3:
        factors.append(f"{home_team.name} had over 2.5 goals in {features['home_over_25_streak_5']} of last 5")
    if features.get("away_over_25_streak_5", 0) >= 3:
        factors.append(f"{away_team.name} had over 2.5 goals in {features['away_over_25_streak_5']} of last 5")
    if not factors:
        return f"Statistical model analysis. Confidence: {result['confidence_score']:.0%}"
    return "Prediction factors: " + "; ".join(factors) + f". Probability: {proba:.0%}."


@router.get("/health", response_model=HealthResponse)
async def health_check():
    redis_ok = cache.health_check()
    model_ok = trainer.model is not None
    api_ok = bool(football_data_service.api_token)
    status = "healthy" if all([redis_ok, model_ok]) else "degraded"
    return HealthResponse(status=status, version="0.1.0", redis_connected=redis_ok, model_loaded=model_ok, api_connected=api_ok)


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, db: Session = Depends(get_db)):
    cache_key = f"prediction:{request.match_id}:{request.prediction_type}"
    cached_prediction = cache.get(cache_key)
    if cached_prediction:
        return cached_prediction

    match = db.query(Match).filter(Match.id == request.match_id).first()
    if not match:
        raise HTTPException(status_code=404, detail="Match not found")

    home_team = db.query(Team).filter(Team.id == match.home_team_id).first()
    away_team = db.query(Team).filter(Team.id == match.away_team_id).first()

    engineer = FeatureEngineer(db)
    features = engineer.build_match_features(match)
    if not features:
        raise HTTPException(status_code=500, detail="Failed to build features")

    result = trainer.predict(features)
    if not result:
        raise HTTPException(status_code=500, detail="Prediction failed")

    explanation = generate_template_explanation(result, features, home_team, away_team)
    hours_to_match = (match.match_date - datetime.now()).total_seconds() / 3600
    data_tier = "A" if hours_to_match > 1 else "B"
    staleness_warning = data_tier == "B"

    response = PredictionResponse(
        match_id=match.id,
        home_team=home_team.name if home_team else "Unknown",
        away_team=away_team.name if away_team else "Unknown",
        match_date=match.match_date.isoformat(),
        prediction_type=request.prediction_type,
        predicted_probability=result["predicted_probability"],
        prediction=result["prediction"],
        confidence_score=result["confidence_score"],
        explanation=explanation,
        explanation_type="template",
        data_tier=data_tier,
        staleness_warning=staleness_warning,
        model_version="phase1_v1",
        created_at=datetime.now().isoformat(),
    )

    cache.set(cache_key, response.dict(), ttl=300)

    db_prediction = Prediction(
        match_id=match.id, model_name="xgboost_over25", model_version="phase1_v1",
        prediction_type=request.prediction_type,
        predicted_probability=result["predicted_probability"],
        confidence_score=result["confidence_score"], features_used=features,
        explanation=explanation, explanation_type="template",
        data_tier=data_tier, staleness_warning=staleness_warning,
    )
    db.add(db_prediction)
    db.commit()
    return response


@router.get("/matches", response_model=List[MatchResponse])
async def get_matches(league: Optional[str] = Query(None), status: Optional[str] = Query("SCHEDULED"), limit: int = Query(20, le=50), db: Session = Depends(get_db)):
    query = db.query(Match)
    if league:
        query = query.filter(Match.league == league)
    if status:
        query = query.filter(Match.status == status)
    matches = query.order_by(Match.match_date.asc()).limit(limit).all()
    result = []
    for match in matches:
        home_team = db.query(Team).filter(Team.id == match.home_team_id).first()
        away_team = db.query(Team).filter(Team.id == match.away_team_id).first()
        result.append(MatchResponse(
            id=match.id, home_team=home_team.name if home_team else "Unknown",
            away_team=away_team.name if away_team else "Unknown",
            match_date=match.match_date.isoformat(), league=match.league or "Unknown",
            status=match.status, home_score=match.home_score, away_score=match.away_score,
        ))
    return result


@router.get("/matches/{match_id}", response_model=MatchResponse)
async def get_match(match_id: int, db: Session = Depends(get_db)):
    match = db.query(Match).filter(Match.id == match_id).first()
    if not match:
        raise HTTPException(status_code=404, detail="Match not found")
    home_team = db.query(Team).filter(Team.id == match.home_team_id).first()
    away_team = db.query(Team).filter(Team.id == match.away_team_id).first()
    return MatchResponse(
        id=match.id, home_team=home_team.name if home_team else "Unknown",
        away_team=away_team.name if away_team else "Unknown",
        match_date=match.match_date.isoformat(), league=match.league or "Unknown",
        status=match.status, home_score=match.home_score, away_score=match.away_score,
    )


@router.post("/ingest")
async def trigger_ingestion(competition_id: str = "PL", db: Session = Depends(get_db)):
    processor = DataProcessor(db)
    matches = processor.ingest_upcoming_matches(competition_id)
    return {"message": f"Ingested {len(matches)} matches", "competition_id": competition_id, "match_ids": [m.id for m in matches]}


@router.get("/predictions")
async def get_predictions(limit: int = 20, db: Session = Depends(get_db)):
    return db.query(Prediction).order_by(Prediction.created_at.desc()).limit(limit).all()
