"""Núcleo de inferência, validação, explicabilidade local (TreeSHAP) e registro."""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SRC_DIR = RAIZ / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import ATRIBUTOS, MODELOS, RESULTADOS, ROTULOS  # noqa: E402
from dados import _codigo_str, preparar_X  # noqa: E402

ATRIBUTOS_OPCIONAIS = {"TP_DEPENDENCIA_ADM_ESC", "TP_LOCALIZACAO_ESC"}
MAX_LINHAS_LOTE = 5_000
LOG_PADRAO = RAIZ / "app" / "logs" / "historico_predicoes.csv"

UFS_BRASIL = {
    "AC": "Acre", "AL": "Alagoas", "AM": "Amazonas", "AP": "Amapá",
    "BA": "Bahia", "CE": "Ceará", "DF": "Distrito Federal", "ES": "Espírito Santo",
    "GO": "Goiás", "MA": "Maranhão", "MG": "Minas Gerais", "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso", "PA": "Pará", "PB": "Paraíba", "PE": "Pernambuco",
    "PI": "Piauí", "PR": "Paraná", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
    "RO": "Rondônia", "RR": "Roraima", "RS": "Rio Grande do Sul", "SC": "Santa Catarina",
    "SE": "Sergipe", "SP": "São Paulo", "TO": "Tocantins",
}

NOMES_CURTOS = {
    "TP_FAIXA_ETARIA": "Faixa etária",
    "TP_SEXO": "Sexo",
    "TP_ESTADO_CIVIL": "Estado civil",
    "TP_COR_RACA": "Cor/raça",
    "TP_ST_CONCLUSAO": "Conclusão do Ensino Médio",
    "TP_ESCOLA": "Tipo de escola (EM)",
    "TP_DEPENDENCIA_ADM_ESC": "Dependência administrativa da escola",
    "TP_LOCALIZACAO_ESC": "Localização da escola",
    "SG_UF_PROVA": "UF de aplicação da prova",
    "Q001": "Escolaridade do pai/responsável",
    "Q002": "Escolaridade da mãe/responsável",
    "Q003": "Ocupação do pai/responsável",
    "Q004": "Ocupação da mãe/responsável",
    "Q005": "Moradores na residência",
    "Q006": "Renda mensal familiar",
    "Q007": "Empregado(a) doméstico(a)",
    "Q008": "Banheiros na residência",
    "Q009": "Quartos para dormir",
    "Q010": "Carros na residência",
    "Q011": "Motocicletas na residência",
    "Q012": "Geladeiras na residência",
    "Q013": "Freezer na residência",
    "Q014": "Máquina de lavar roupa",
    "Q015": "Máquina de secar roupa",
    "Q016": "Forno micro-ondas",
    "Q017": "Máquina de lavar louça",
    "Q018": "Aspirador de pó",
    "Q019": "TV em cores",
    "Q020": "Aparelho de DVD",
    "Q021": "TV por assinatura",
    "Q022": "Telefone celular",
    "Q023": "Telefone fixo",
    "Q024": "Computador na residência",
    "Q025": "Acesso à Internet",
}


def carregar_artefatos() -> tuple[object, dict, dict]:
    """Carrega o pipeline salvo, metadados do treino e rótulos do INEP."""
    modelo = joblib.load(MODELOS / "modelo_final.joblib")
    meta = json.loads((MODELOS / "metadados.json").read_text(encoding="utf-8"))
    rotulos = json.loads(ROTULOS.read_text(encoding="utf-8")) if ROTULOS.exists() else {}
    return modelo, meta, rotulos


def descrever_opcao(var: str, codigo: str | None, rotulos: dict, tam: int = 48) -> str:
    """Retorna o texto legível de um código categórico."""
    if codigo is None or codigo == "" or codigo == "Ausente":
        return "Ausente / Não informado"
    cod = _codigo_str(codigo)
    if var == "SG_UF_PROVA" and cod in UFS_BRASIL:
        return f"{cod} — {UFS_BRASIL[cod]}"
    txt = rotulos.get(var, {}).get("opcoes", {}).get(cod, cod)
    return txt if len(txt) <= tam else txt[: tam - 1] + "…"


def _normalizar_valor(valor) -> str | None:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return None
    if pd.isna(valor):
        return None
    texto = _codigo_str(valor).strip()
    if texto == "" or texto.lower() in {"nan", "none", "ausente", "na"}:
        return None
    return texto


def validar_registro(registro: dict, meta: dict) -> list[str]:
    """Valida um dicionário de entrada contra o esquema e categorias do treino."""
    erros: list[str] = []
    vistas = meta.get("categorias_vistas", {})

    faltantes = [col for col in ATRIBUTOS if col not in registro]
    if faltantes:
        erros.append(f"Campos obrigatórios ausentes: {', '.join(faltantes)}.")
        return erros

    for col in ATRIBUTOS:
        norm = _normalizar_valor(registro[col])
        if norm is None:
            if col not in ATRIBUTOS_OPCIONAIS:
                erros.append(f"Campo '{NOMES_CURTOS.get(col, col)}' ({col}) não pode ficar vazio.")
            continue
        permitidas = set(vistas.get(col, []))
        if permitidas and norm not in permitidas:
            erros.append(
                f"Valor inválido para '{NOMES_CURTOS.get(col, col)}' ({col}): '{norm}'. "
                f"Esperado um de: {', '.join(sorted(permitidas)[:10])}"
                + ("..." if len(permitidas) > 10 else ".")
            )
    return erros


def validar_dataframe(df: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame | None, list[str]]:
    """Valida e normaliza um DataFrame de lote (CSV) antes da inferência."""
    erros: list[str] = []
    if df is None or df.empty:
        return None, ["O arquivo enviado está vazio (0 linhas)."]
    if len(df) > MAX_LINHAS_LOTE:
        return None, [f"O arquivo possui {len(df):,} linhas; o limite por lote é {MAX_LINHAS_LOTE:,}."]

    faltantes = [c for c in ATRIBUTOS if c not in df.columns]
    if faltantes:
        return None, [
            f"Colunas obrigatórias ausentes no arquivo ({len(faltantes)}): "
            f"{', '.join(faltantes[:12])}" + ("..." if len(faltantes) > 12 else ".")
        ]

    X = preparar_X(df)
    vistas = meta.get("categorias_vistas", {})

    for col in ATRIBUTOS:
        serie = X[col].map(_normalizar_valor)
        X[col] = serie
        nulos = serie.isna()
        if nulos.any() and col not in ATRIBUTOS_OPCIONAIS:
            linhas_nulas = (np.flatnonzero(nulos.to_numpy())[:5] + 1).tolist()
            erros.append(
                f"Coluna '{col}' contém valores vazios nas linhas {linhas_nulas}."
            )
        permitidas = set(vistas.get(col, []))
        if permitidas:
            nao_nulos = serie.dropna()
            invalidos = sorted(set(nao_nulos) - permitidas)
            if invalidos:
                erros.append(
                    f"Coluna '{col}' contém códigos inválidos: {', '.join(invalidos[:5])}."
                )
        if len(erros) >= 8:
            break

    if erros:
        return None, erros
    return X, []


def nivel_confianca(prob: float, limiar: float) -> tuple[str, str]:
    """Classifica a distância da probabilidade ao limiar em faixa qualitativa."""
    dist = abs(prob - limiar)
    if dist >= 0.25:
        return "Alta", "A probabilidade está bem distante do limiar de decisão."
    if dist >= 0.10:
        return "Moderada", "A probabilidade está em zona intermediária acima/abaixo do limiar."
    return "Baixa (caso limítrofe)", "A probabilidade está próxima ao limiar; pequena variação pode mudar a classe."


def _mapear_colunas_onehot(prep) -> np.ndarray:
    origem = []
    ordenados = sorted(ATRIBUTOS, key=len, reverse=True)
    for nome in prep.get_feature_names_out():
        limpo = nome.split("__", 1)[-1]
        origem.append(next(a for a in ordenados if limpo.startswith(a + "_")))
    return np.array(origem)


def prever_e_explicar(
    pipeline,
    meta: dict,
    rotulos: dict,
    registro: dict,
    top_n: int = 10,
) -> dict:
    """Executa predição com o pipeline salvo e calcula contribuições TreeSHAP locais."""
    erros = validar_registro(registro, meta)
    if erros:
        raise ValueError(" ".join(erros))

    limiar = float(meta["limiar"])
    df_bruto = pd.DataFrame([{col: _normalizar_valor(registro[col]) for col in ATRIBUTOS}])
    X = preparar_X(df_bruto)

    prob = float(pipeline.predict_proba(X)[0, 1])
    classe = int(prob >= limiar)
    conf_rotulo, conf_desc = nivel_confianca(prob, limiar)

    prep = pipeline.named_steps["prep"]
    estimador = pipeline.named_steps["modelo"]
    Z = prep.transform(X)
    Z_arr = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)

    contribs = estimador.predict(Z_arr, pred_contrib=True)[0]
    sv = contribs[:-1]
    base_logit = float(contribs[-1])
    origem = _mapear_colunas_onehot(prep)

    shap_por_attr = pd.Series(sv).groupby(origem).sum()
    linhas = []
    for attr, val_shap in shap_por_attr.items():
        cod = X.iloc[0][attr]
        linhas.append({
            "atributo": attr,
            "nome": NOMES_CURTOS.get(attr, attr),
            "resposta": descrever_opcao(attr, cod, rotulos, tam=55),
            "shap": float(val_shap),
        })

    df_shap = pd.DataFrame(linhas)
    df_shap["abs_shap"] = df_shap["shap"].abs()
    df_shap = df_shap.sort_values("abs_shap", ascending=False).head(top_n).drop(columns=["abs_shap"])

    return {
        "probabilidade": prob,
        "classe": classe,
        "limiar": limiar,
        "confianca": conf_rotulo,
        "confianca_desc": conf_desc,
        "base_logit": base_logit,
        "soma_shap": float(sv.sum()),
        "explicacao": df_shap.reset_index(drop=True),
    }


def prever_lote(pipeline, meta: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Gera predições para um DataFrame já validado usando o pipeline salvo."""
    limiar = float(meta["limiar"])
    probs = pipeline.predict_proba(X[ATRIBUTOS])[:, 1]
    saida = X.copy()
    saida["PROBABILIDADE_ALTO_DESEMPENHO"] = np.round(probs, 4)
    saida["PREDICAO"] = np.where(probs >= limiar, "Alto desempenho (>= 600)", "Abaixo do corte (< 600)")
    return saida


def perfis_exemplo() -> dict[str, dict]:
    """Retorna perfis ilustrativos para demonstração rápida na interface."""
    base = {
        "TP_FAIXA_ETARIA": "2", "TP_SEXO": "F", "TP_ESTADO_CIVIL": "1",
        "TP_COR_RACA": "3", "TP_ST_CONCLUSAO": "2", "TP_ESCOLA": "2",
        "TP_DEPENDENCIA_ADM_ESC": "2", "TP_LOCALIZACAO_ESC": "1", "SG_UF_PROVA": "MA",
        "Q001": "E", "Q002": "E", "Q003": "C", "Q004": "B", "Q005": "4",
        "Q006": "C", "Q007": "A", "Q008": "B", "Q009": "C", "Q010": "A",
        "Q011": "A", "Q012": "B", "Q013": "A", "Q014": "B", "Q015": "A",
        "Q016": "B", "Q017": "A", "Q018": "A", "Q019": "B", "Q020": "A",
        "Q021": "A", "Q022": "C", "Q023": "A", "Q024": "B", "Q025": "B",
    }
    perfil_alto = {
        **base,
        "TP_FAIXA_ETARIA": "2", "TP_COR_RACA": "1", "TP_ESCOLA": "3",
        "TP_DEPENDENCIA_ADM_ESC": "4", "SG_UF_PROVA": "SP",
        "Q001": "G", "Q002": "G", "Q003": "E", "Q004": "E", "Q005": "3",
        "Q006": "O", "Q007": "B", "Q008": "D", "Q009": "D", "Q010": "C",
        "Q013": "B", "Q015": "B", "Q017": "B", "Q018": "B", "Q019": "C",
        "Q021": "B", "Q022": "D", "Q024": "D", "Q025": "B",
    }
    perfil_baixo = {
        **base,
        "TP_FAIXA_ETARIA": "3", "TP_COR_RACA": "2", "TP_ESCOLA": "2",
        "TP_DEPENDENCIA_ADM_ESC": "2", "TP_LOCALIZACAO_ESC": "2", "SG_UF_PROVA": "PA",
        "Q001": "B", "Q002": "C", "Q003": "A", "Q004": "B", "Q005": "6",
        "Q006": "B", "Q008": "B", "Q009": "B", "Q016": "A", "Q022": "B",
        "Q024": "A", "Q025": "A",
    }
    perfil_egresso = {
        **base,
        "TP_FAIXA_ETARIA": "6", "TP_SEXO": "M", "TP_ST_CONCLUSAO": "1",
        "TP_ESCOLA": "1", "TP_DEPENDENCIA_ADM_ESC": None, "TP_LOCALIZACAO_ESC": None,
        "SG_UF_PROVA": "CE", "Q001": "E", "Q002": "F", "Q003": "D", "Q004": "D",
        "Q006": "G", "Q010": "B", "Q013": "B", "Q024": "C", "Q025": "B",
    }
    return {
        "Concluinte escola pública (renda média-baixa)": base,
        "Concluinte escola privada (renda alta)": perfil_alto,
        "Concluinte escola pública rural (sem computador)": perfil_baixo,
        "Egresso do Ensino Médio (sem escola atual)": perfil_egresso,
    }


def registrar_feedback(
    registro: dict,
    probabilidade: float,
    predicao: int,
    avaliacao: str,
    comentario: str = "",
    caminho: Path = LOG_PADRAO,
) -> Path:
    """Registra predição anônima e feedback do usuário em CSV."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = not caminho.exists()
    linha = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "probabilidade": round(float(probabilidade), 4),
        "predicao": int(predicao),
        "uf": _normalizar_valor(registro.get("SG_UF_PROVA")) or "",
        "renda_q006": _normalizar_valor(registro.get("Q006")) or "",
        "escola": _normalizar_valor(registro.get("TP_ESCOLA")) or "",
        "avaliacao": avaliacao,
        "comentario": comentario.strip()[:300],
    }
    with caminho.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linha.keys()))
        if novo:
            writer.writeheader()
        writer.writerow(linha)
    return caminho


def carregar_historico(caminho: Path = LOG_PADRAO) -> pd.DataFrame:
    """Lê o histórico de predições registradas, se existir."""
    if not caminho.exists():
        return pd.DataFrame()
    return pd.read_csv(caminho)


def carregar_tabelas_resultado() -> dict[str, pd.DataFrame]:
    """Carrega tabelas já geradas na Parte 1 para exibição na interface."""
    tabelas = {}
    for nome, arq in (("teste", "tabela_teste.csv"), ("grupos", "analise_grupos.csv")):
        p = RESULTADOS / arq
        if p.exists():
            tabelas[nome] = pd.read_csv(p)
    return tabelas
