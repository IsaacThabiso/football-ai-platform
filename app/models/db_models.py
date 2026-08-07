from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, Boolean, ForeignKey
from sqlalchemy.sql import func
from app.database import Base


class Team(Base):
    __tablename__ = "teams"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    short_name = Column(String(50))
    country = Column(String(100))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())


class Match(Base):
    __tablename__ = "matches"
    id = Column(Integer, primary_key=True, index=True)
    external_id = Column(String(100), unique=True, index=True)
    home_team_id = Column(Integer, ForeignKey("teams.id"), nullable=False)
    away_team_id = Column(Integer, ForeignKey("teams.id"), nullable=False)
    match_date = Column(DateTime(timezone=True), nullable=False)
    league = Column(String(100))
    season = Column(String(20))
    status = Column(String(50))
    home_score = Column(Integer, nullable=True)
    away_score = Column(Integer, nullable=True)
    match_data = Column(JSON)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True, index=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False)
    model_name = Column(String(100), nullable=False)
    model_version = Column(String(50), nullable=False)
    prediction_type = Column(String(50), nullable=False)
    predicted_probability = Column(Float, nullable=False)
    confidence_score = Column(Float)
    features_used = Column(JSON)
    explanation = Column(String(1000))
    explanation_type = Column(String(50))
    data_tier = Column(String(10))
    staleness_warning = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ProviderMapping(Base):
    __tablename__ = "provider_mappings"
    id = Column(Integer, primary_key=True, index=True)
    internal_id = Column(Integer, nullable=False)
    entity_type = Column(String(20), nullable=False)
    provider_name = Column(String(50), nullable=False)
    provider_id = Column(String(100), nullable=False)
    last_verified = Column(DateTime(timezone=True))
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ProviderHealthLog(Base):
    __tablename__ = "provider_health_log"
    id = Column(Integer, primary_key=True, index=True)
    provider_name = Column(String(50), nullable=False)
    endpoint = Column(String(200))
    success = Column(Boolean, default=True)
    response_time_ms = Column(Integer)
    error_message = Column(String(500))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
