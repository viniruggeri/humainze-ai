import numpy as np
import pandas as pd
import random
import sys, os 
from pathlib import Path
from datetime import datetime, timedelta

# ==========================
# CONFIGURAÇÃO
# ==========================
N_ROWS = 8000  # fica no meio entre 5k–10k
START_DATE = datetime(2025, 1, 1)
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


equipes = ["IA", "BACKEND", "FRONT", "IOT", "DEVOPS"]
usuarios_por_equipe = 15
perguntas = ["Ambiente", "Comunicação", "Carga", "Saúde Mental", "Gestão"]
categorias = {p: i + 1 for i, p in enumerate(perguntas)}

# para gerar comentários aproximados
comentarios_base = [
    "Tudo ok hoje", 
    "Semana pesada", 
    "Ambiente tranquilo", 
    "Pressão aumentando",
    "Sprint caótico",
    "Falta comunicação",
    "Clima excelente",
    "Estou esgotado",
    "Reuniões demais",
    "Produtividade excelente"
]

def gerar_comentario(humor):
    if humor <= 2:
        return random.choice(["Stress absurdo", "Quero férias", "Dia péssimo", "Muito cansado"])
    if humor >= 4:
        return random.choice(["Dia ótimo", "Produtivo e leve", "Tudo fluindo", "Bastante motivado"])
    return random.choice(comentarios_base)

# ==========================
# FUNÇÕES DE RUÍDO TOP-TIER
# ==========================

def seasonal_effect(day):
    week_cycle = np.sin(day * 2 * np.pi / 7) * 0.5
    month_cycle = np.sin(day * 2 * np.pi / 30) * 0.8
    return week_cycle + month_cycle

def sensor_noise():
    # drift + spikes + quedas
    base = np.random.normal(0, 0.4)
    spike = np.random.normal(4, 1) if random.random() < 0.01 else 0
    dropout = -5 if random.random() < 0.005 else 0
    return base + spike + dropout

def work_pressure_effect(day):
    # sprints de 14 dias
    sprint_phase = (day % 14) / 14  
    return -1.2 * sprint_phase if sprint_phase > 0.7 else 0

def random_walk(prev):
    return prev + np.random.normal(0, 0.15)

# ==========================
# GERADOR PRINCIPAL
# ==========================

rows = []
humor_prev = 3.2

for i in range(N_ROWS):
    day = i
    dt = START_DATE + timedelta(minutes=30 * i)  # granularidade ~ 30min

    equipe = random.choice(equipes)
    usuario_id = random.randint(1, usuarios_por_equipe)

    # V A R I Á V E I S   S E N T I M E N T A I S ❤️‍🔥
    humor_base = 3 + seasonal_effect(day)
    humor_walk = random_walk(humor_prev)
    humor_noise = np.random.normal(0, 0.5)
    humor_pressure = work_pressure_effect(day)

    humor = humor_base + humor_walk + humor_noise + humor_pressure
    humor_prev = humor
    humor = int(np.clip(round(humor), 1, 5))

    # S E N S O R E S   I O T 🤖🔥
    temperatura = 22 + np.sin(day / 20) * 5 + sensor_noise()
    umidade = 55 + np.cos(day / 18) * 8 + sensor_noise()
    luz = 300 + np.sin(day / 10) * 50 + sensor_noise() * 10

    # C A R G A   D E   T R A B A L H O  
    carga = np.clip(
        np.random.normal(60 - humor * 5, 10) + sensor_noise() * 2,
        0,
        100
    )

    pergunta = random.choice(perguntas)
    categoria = categorias[pergunta]

    comentario = gerar_comentario(humor)

    rows.append({
        "timestamp": dt,
        "equipe": equipe,
        "usuario_id": usuario_id,
        "humor": humor,
        "categoria": categoria,
        "comentario": comentario,
        "temperatura": round(temperatura, 2),
        "umidade": round(umidade, 2),
        "luminosidade": round(luz, 2),
        "carga_trabalho": round(carga, 2)
    })


df = pd.DataFrame(rows)
df.to_csv(DATA_DIR / "humanize_synthetic_dataset.csv", index=False)

print(f"CSV gerado: {DATA_DIR / 'humanize_synthetic_dataset.csv'}")