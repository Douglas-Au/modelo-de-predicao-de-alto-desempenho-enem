"""Carga da amostra, criação do alvo e divisão treino/teste."""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (ALVO, AMOSTRA, ATRIBUTOS, CORTE_ALVO, NOTAS, SEED,
                    TEST_SIZE, UF_PARA_REGIAO)


def carregar() -> pd.DataFrame:
    """Lê a amostra e cria a média geral e o alvo binário."""
    df = pd.read_parquet(AMOSTRA)
    if "MEDIA_GERAL" not in df.columns:
        df["MEDIA_GERAL"] = df[NOTAS].mean(axis=1)
    df[ALVO] = (df["MEDIA_GERAL"] >= CORTE_ALVO).astype(int)
    df["REGIAO"] = df["SG_UF_PROVA"].map(UF_PARA_REGIAO)
    return df


def preparar_X(df: pd.DataFrame) -> pd.DataFrame:
    """Seleciona os atributos e converte tudo para texto (categorias).

    Converter para str garante que treino, teste e a aplicação tratem os códigos
    da mesma forma (ex.: 1 e "1" viram a mesma categoria). Ausentes viram NaN
    e são imputados como categoria própria dentro do pipeline.
    """
    X = df[ATRIBUTOS].copy()
    for c in ATRIBUTOS:
        X[c] = X[c].astype("object").where(X[c].notna(), None)
        X[c] = X[c].map(lambda v: None if v is None else _codigo_str(v))
    return X


def _codigo_str(v) -> str:
    # 1.0 -> "1"; "A" -> "A"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def dividir(df: pd.DataFrame):
    """Split estratificado treino/teste. O teste só é usado no final."""
    treino, teste = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[ALVO], random_state=SEED)
    return treino.reset_index(drop=True), teste.reset_index(drop=True)
