"""
Feature Engineering para o Projeto Humanize.

Transformações e engenharia de features a partir dos dados coletados.
Inclui features temporais, agregações, interações e encoding.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from loguru import logger


class FeatureEngineer:
    """
    Classe para engenharia de features do projeto Humanize.
    
    Features criadas:
    - Temporais: hora, dia da semana, período do dia, fim de semana
    - Agregações: médias móveis, estatísticas rolling
    - Interações: temperatura x umidade, conforto térmico
    - Categóricas: one-hot encoding de equipe e categoria
    - Lags: valores defasados de humor e variáveis ambientais
    """
    
    def __init__(self):
        self.feature_columns: List[str] = []
        self.categorical_mappings: Dict[str, Dict] = {}
        
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Treina o feature engineer e transforma os dados.
        
        Args:
            df: DataFrame com colunas: timestamp, equipe, usuario_id, humor,
                categoria, comentario, temperatura, umidade, luminosidade, 
                carga_trabalho
        
        Returns:
            DataFrame transformado com todas as features
        """
        logger.info(f"Iniciando feature engineering em {len(df)} registros")
        
        df = df.copy()
        
        # Garantir timestamp como datetime
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Ordenar por timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # 1. Features temporais
        df = self._create_temporal_features(df)
        
        # 2. Features ambientais e interações
        df = self._create_environmental_features(df)
        
        # 3. Features de agregação por usuário/equipe
        df = self._create_aggregation_features(df)
        
        # 4. Features de lag (valores passados)
        df = self._create_lag_features(df)
        
        # 5. Features estatísticas rolling
        df = self._create_rolling_features(df)
        
        # 6. Encoding de categóricas
        df = self._encode_categorical_features(df)
        
        # Remover NaN gerados por lags/rolling
        original_len = len(df)
        df = df.dropna()
        logger.info(f"Removidos {original_len - len(df)} registros com NaN após feature engineering")
        
        # Armazenar lista de features
        # Excluir colunas que não são features (metadata, target, categóricas originais)
        exclude_cols = ['timestamp', 'comentario', 'usuario_id', 'equipe', 'categoria', 'humor']
        self.feature_columns = [col for col in df.columns if col not in exclude_cols]
        
        logger.success(f"Feature engineering concluído: {len(self.feature_columns)} features criadas")
        
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transforma novos dados usando os mapeamentos já aprendidos.
        
        Args:
            df: DataFrame com dados novos
        
        Returns:
            DataFrame transformado
        """
        logger.info(f"Aplicando feature engineering em {len(df)} novos registros")
        
        df = df.copy()
        
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Aplicar mesmas transformações
        df = self._create_temporal_features(df)
        df = self._create_environmental_features(df)
        df = self._create_aggregation_features(df)
        df = self._create_lag_features(df)
        df = self._create_rolling_features(df)
        df = self._encode_categorical_features(df)
        
        df = df.dropna()
        
        return df
    
    def _create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features baseadas em timestamp."""
        
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['week_of_year'] = df['timestamp'].dt.isocalendar().week.astype(int)
        
        # Período do dia (0=madrugada, 1=manhã, 2=tarde, 3=noite)
        df['period_of_day'] = pd.cut(
            df['hour'],
            bins=[-1, 6, 12, 18, 24],
            labels=[0, 1, 2, 3]
        ).astype(int)
        
        # É fim de semana?
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # É horário comercial? (8h-18h)
        df['is_business_hours'] = ((df['hour'] >= 8) & (df['hour'] <= 18)).astype(int)
        
        # Funções trigonométricas para capturar ciclicidade
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        logger.debug("Features temporais criadas")
        return df
    
    def _create_environmental_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features ambientais e interações."""
        
        # Índice de conforto térmico (Heat Index simplificado)
        df['thermal_comfort'] = (
            -42.379 + 
            2.04901523 * df['temperatura'] + 
            10.14333127 * df['umidade'] -
            0.22475541 * df['temperatura'] * df['umidade']
        )
        
        # Interação temperatura x umidade
        df['temp_umid_interaction'] = df['temperatura'] * df['umidade']
        
        # Normalização de luminosidade (assumindo range 0-500)
        df['luminosidade_norm'] = df['luminosidade'] / 500.0
        
        # Features polinomiais
        df['temperatura_squared'] = df['temperatura'] ** 2
        df['umidade_squared'] = df['umidade'] ** 2
        df['carga_trabalho_squared'] = df['carga_trabalho'] ** 2
        
        # Razões
        df['temp_umid_ratio'] = df['temperatura'] / (df['umidade'] + 1e-5)
        df['luminosidade_temp_ratio'] = df['luminosidade'] / (df['temperatura'] + 1e-5)
        
        # Categorização de carga de trabalho
        df['carga_level'] = pd.cut(
            df['carga_trabalho'],
            bins=[0, 25, 50, 75, 100],
            labels=[1, 2, 3, 4]  # 1=leve, 2=moderada, 3=alta, 4=muito_alta
        ).cat.codes + 1  # Use codes instead of astype to avoid NaN issues
        
        logger.debug("Features ambientais criadas")
        return df
    
    def _create_aggregation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features de agregação por usuário e equipe."""
        
        # Média de humor por usuário (usando apenas dados passados)
        df['user_avg_humor'] = (
            df.groupby('usuario_id')['humor']
            .expanding()
            .mean()
            .shift(1)
            .reset_index(level=0, drop=True)
        )
        df['user_std_humor'] = (
            df.groupby('usuario_id')['humor']
            .expanding()
            .std()
            .shift(1)
            .fillna(0)
            .reset_index(level=0, drop=True)
        )
        # Média de humor por equipe (usando apenas dados passados)
        df['team_avg_humor'] = (
            df.groupby('equipe')['humor']
            .expanding()
            .mean()
            .shift(1)
            .reset_index(level=0, drop=True)
        )
        df['team_std_humor'] = (
            df.groupby('equipe')['humor']
            .expanding()
            .std()
            .shift(1)
            .fillna(0)
            .reset_index(level=0, drop=True)
        )
        # Contagem de registros por usuário
        df['user_count'] = df.groupby('usuario_id').cumcount() + 1
        # Média de carga de trabalho por usuário (usando apenas dados passados)
        df['user_avg_carga'] = (
            df.groupby('usuario_id')['carga_trabalho']
            .expanding()
            .mean()
            .shift(1)
            .reset_index(level=0, drop=True)
        )
        # Média de carga por equipe (usando apenas dados passados)
        df['team_avg_carga'] = (
            df.groupby('equipe')['carga_trabalho']
            .expanding()
            .mean()
            .shift(1)
            .reset_index(level=0, drop=True)
        )
        logger.debug("Features de agregação criadas (corrigido data leakage)")
        return df
    
    def _create_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features de lag (valores passados)."""
        
        # Ordenar por usuario e timestamp
        df = df.sort_values(['usuario_id', 'timestamp'])
        
        # Lags de humor por usuário
        for lag in [1, 2, 3]:
            df[f'humor_lag_{lag}'] = df.groupby('usuario_id')['humor'].shift(lag)
        
        # Lags de temperatura, umidade, carga
        for lag in [1, 2]:
            df[f'temperatura_lag_{lag}'] = df.groupby('usuario_id')['temperatura'].shift(lag)
            df[f'umidade_lag_{lag}'] = df.groupby('usuario_id')['umidade'].shift(lag)
            df[f'carga_trabalho_lag_{lag}'] = df.groupby('usuario_id')['carga_trabalho'].shift(lag)
        
        # Diferenças (delta) de humor
        df['humor_delta_1'] = df['humor'] - df['humor_lag_1']
        df['humor_delta_2'] = df['humor_lag_1'] - df['humor_lag_2']
        
        logger.debug("Features de lag criadas")
        return df
    
    def _create_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features estatísticas com janelas rolling."""
        
        # Ordenar por usuario e timestamp
        df = df.sort_values(['usuario_id', 'timestamp'])
        # Rolling médias por usuário (janela de 5 registros, apenas dados passados)
        for col in ['humor', 'temperatura', 'umidade', 'carga_trabalho']:
            df[f'{col}_rolling_mean_5'] = (
                df.groupby('usuario_id')[col]
                .rolling(window=5, min_periods=1)
                .mean()
                .shift(1)
                .reset_index(0, drop=True)
            )
            df[f'{col}_rolling_std_5'] = (
                df.groupby('usuario_id')[col]
                .rolling(window=5, min_periods=1)
                .std()
                .shift(1)
                .reset_index(0, drop=True)
                .fillna(0)
            )
        # Rolling min/max de humor (apenas dados passados)
        df['humor_rolling_min_5'] = (
            df.groupby('usuario_id')['humor']
            .rolling(window=5, min_periods=1)
            .min()
            .shift(1)
            .reset_index(0, drop=True)
        )
        df['humor_rolling_max_5'] = (
            df.groupby('usuario_id')['humor']
            .rolling(window=5, min_periods=1)
            .max()
            .shift(1)
            .reset_index(0, drop=True)
        )
        logger.debug("Features rolling criadas (corrigido data leakage)")
        return df
    
    def _encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encoding de features categóricas."""
        
        # One-hot encoding de equipe
        equipe_dummies = pd.get_dummies(df['equipe'], prefix='equipe', dtype=int)
        df = pd.concat([df, equipe_dummies], axis=1)
        
        # One-hot encoding de categoria
        categoria_dummies = pd.get_dummies(df['categoria'], prefix='categoria', dtype=int)
        df = pd.concat([df, categoria_dummies], axis=1)
        
        # Target encoding de humor (não deve ser usado como feature!)
        # Apenas manter como target
        
        logger.debug("Features categóricas encodadas")
        return df
    
    def get_feature_columns(self) -> List[str]:
        """Retorna lista de colunas de features (excluindo target e metadata)."""
        return self.feature_columns
    
    def get_features_for_model(self, df: pd.DataFrame, exclude_target: bool = True) -> pd.DataFrame:
        """
        Retorna apenas as colunas de features necessárias para o modelo.
        
        Args:
            df: DataFrame com todas as colunas
            exclude_target: Se True, exclui a coluna 'humor' (target)
        
        Returns:
            DataFrame apenas com features
        """
        exclude_cols = ['timestamp', 'comentario', 'usuario_id', 'equipe', 'categoria']
        
        if exclude_target:
            exclude_cols.append('humor')
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        return df[feature_cols]


def load_and_prepare_dataset(
    csv_path: str,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Carrega dataset, aplica feature engineering e divide em train/test.
    
    Args:
        csv_path: Caminho para o CSV
        test_size: Proporção do conjunto de teste
        random_state: Seed para reprodutibilidade
    
    Returns:
        Tuple (X_train, X_test, y_train, y_test)
    """
    logger.info(f"Carregando dataset de {csv_path}")
    
    # Carregar CSV
    df = pd.read_csv(csv_path)
    logger.info(f"Dataset carregado: {len(df)} registros, {len(df.columns)} colunas")
    
    # Aplicar feature engineering
    fe = FeatureEngineer()
    df_transformed = fe.fit_transform(df)
    
    # Separar features e target
    X = fe.get_features_for_model(df_transformed, exclude_target=True)
    y = df_transformed['humor']
    
    logger.info(f"Features: {X.shape[1]} colunas")
    logger.info(f"Target (humor): {y.shape[0]} registros")
    logger.info(f"Distribuição do humor: {y.value_counts().sort_index().to_dict()}")
    
    # Split temporal (últimos 20% para teste)
    split_idx = int(len(df_transformed) * (1 - test_size))
    
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    
    logger.success(
        f"Dataset dividido - Train: {len(X_train)}, Test: {len(X_test)}"
    )
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Teste do módulo
    from pathlib import Path
    
    csv_path = Path(__file__).parent.parent / "storage" / "data" / "humanize_synthetic_dataset.csv"
    
    X_train, X_test, y_train, y_test = load_and_prepare_dataset(str(csv_path))
    
    print("\n=== RESUMO DO DATASET ===")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")
    print(f"\nPrimeiras features: {list(X_train.columns)[:10]}")
