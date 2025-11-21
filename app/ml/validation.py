"""
Data Validation module using Pandera.
Ensures data quality and schema conformance before training or inference.
"""
import pandera as pa
from pandera.errors import SchemaErrors
from pandera.typing import DataFrame, Series
from datetime import datetime
from typing import Optional, cast
import pandas as pd
from loguru import logger

# Define schemas for different data stages

class RawDataSchema(pa.SchemaModel):
    """Schema for raw data ingestion."""
    timestamp: Series[pd.Timestamp] = pa.Field(coerce=True)
    equipe: Series[str] = pa.Field(nullable=True)
    usuario_id: Series[int] = pa.Field(ge=0, coerce=True, nullable=True)
    humor: Series[float] = pa.Field(ge=1, le=5, coerce=True)
    
    # Environmental metrics (optional but validated if present)
    temperatura: Optional[Series[float]] = pa.Field(ge=-10, le=50, nullable=True)
    umidade: Optional[Series[float]] = pa.Field(ge=0, le=100, nullable=True)
    luminosidade: Optional[Series[float]] = pa.Field(ge=0, nullable=True)
    carga_trabalho: Optional[Series[float]] = pa.Field(ge=0, le=100, nullable=True)

    class Config:
        coerce = True
        strict = False  # Allow extra columns

class TrainingDataSchema(pa.SchemaModel):
    """Schema for processed training data."""
    timestamp: Series[pd.Timestamp]
    humor: Series[float] = pa.Field(ge=1, le=5)
    
    # Features expected by the model
    hour: Series[int] = pa.Field(ge=0, le=23)
    day_of_week: Series[int] = pa.Field(ge=0, le=6)
    is_weekend: Series[int] = pa.Field(isin=[0, 1])
    
    # Environmental features
    thermal_comfort: Series[float] = pa.Field(nullable=True)
    
    class Config:
        strict = False
        coerce = True

class DataValidator:
    """Validator class to enforce data quality."""
    
    @staticmethod
    def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
        """Validate raw data against schema."""
        try:
            logger.info(f"Validating raw data: {len(df)} rows")
            validated_df = RawDataSchema.validate(df, lazy=True)
            logger.success("Raw data validation passed")
            return cast(pd.DataFrame, validated_df)
        except SchemaErrors as err:
            logger.error(f"Data validation failed: {err.failure_cases}")
            raise ValueError(f"Data validation failed: {len(err.failure_cases)} errors found")

    @staticmethod
    def validate_training_data(df: pd.DataFrame) -> pd.DataFrame:
        """Validate processed data before training."""
        try:
            logger.info("Validating training data schema")
            validated_df = TrainingDataSchema.validate(df, lazy=True)
            return cast(pd.DataFrame, validated_df)
        except SchemaErrors as err:
            logger.error(f"Training data validation failed: {err.failure_cases}")
            raise
