"""Lê os microdados do ENEM 2023, filtra participantes válidos e salva uma amostra."""
import pandas as pd

CSV = "dados/MICRODADOS_ENEM_2023.csv"
SAIDA = "dados/enem2023_amostra.parquet"
N_AMOSTRA = 200_000
SEED = 42

# Confere quais colunas existem de fato no arquivo
cabecalho = pd.read_csv(CSV, sep=";", encoding="latin-1", nrows=0).columns
Q = [c for c in cabecalho if c.startswith("Q0")]
print(f"Questionário: {len(Q)} perguntas ({Q[0]} a {Q[-1]})")

ATRIBUTOS = ["TP_FAIXA_ETARIA", "TP_SEXO", "TP_ESTADO_CIVIL", "TP_COR_RACA",
             "TP_ST_CONCLUSAO", "TP_ESCOLA", "TP_DEPENDENCIA_ADM_ESC",
             "TP_LOCALIZACAO_ESC", "SG_UF_PROVA"] + Q
CONTROLE = ["TP_PRESENCA_CN", "TP_PRESENCA_CH", "TP_PRESENCA_LC",
            "TP_PRESENCA_MT", "TP_STATUS_REDACAO"]
NOTAS = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT", "NU_NOTA_REDACAO"]
COLS = ATRIBUTOS + CONTROLE + NOTAS

faltando = [c for c in COLS if c not in cabecalho]
assert not faltando, f"Colunas ausentes no CSV: {faltando}"

partes, total = [], 0
for bloco in pd.read_csv(CSV, sep=";", encoding="latin-1", usecols=COLS,
                         chunksize=500_000):
    total += len(bloco)
    presentes = (bloco[CONTROLE[:4]] == 1).all(axis=1)
    redacao_ok = bloco["TP_STATUS_REDACAO"] == 1
    partes.append(bloco[presentes & redacao_ok])
    print(f"  lidos {total:,} registros...")

df = pd.concat(partes, ignore_index=True)
df["MEDIA_GERAL"] = df[NOTAS].mean(axis=1)
print(f"\nTotal de inscritos: {total:,}")
print(f"Participantes válidos: {len(df):,}")
print(df["MEDIA_GERAL"].describe().round(1))
for corte in (550, 600, 650):
    print(f"  % com média >= {corte}: {(df['MEDIA_GERAL'] >= corte).mean():.1%}")

amostra = df.drop(columns=CONTROLE).sample(n=N_AMOSTRA, random_state=SEED)
amostra.to_parquet(SAIDA, index=False)
print(f"\nAmostra salva em {SAIDA}: {amostra.shape}")
