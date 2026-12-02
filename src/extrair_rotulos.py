"""Extrai do dicionário oficial do INEP os rótulos legíveis de cada código.

Gera modelos/rotulos.json no formato:
    {"Q006": {"pergunta": "Qual é a renda...", "opcoes": {"A": "Nenhuma Renda", ...}}, ...}

Esse arquivo é usado pela análise exploratória (legendas das figuras) e pela
aplicação (formulário com texto em vez de códigos).

O dicionário do INEP é uma planilha "visual": o nome da variável aparece numa
linha e as linhas seguintes (com a coluna do nome vazia) trazem os pares
código/categoria. Por isso a leitura é feita linha a linha.
"""
import json
import sys

import pandas as pd

from config import ATRIBUTOS, DICIONARIO, ROTULOS


def _limpo(v) -> str:
    if pd.isna(v):
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def _achar_cabecalho(bruto: pd.DataFrame) -> int:
    for i in range(min(30, len(bruto))):
        linha = [_limpo(x).upper() for x in bruto.iloc[i]]
        if any("NOME DA VARI" in x for x in linha):
            return i
    raise ValueError("Cabeçalho 'NOME DA VARIÁVEL' não encontrado no dicionário.")


def extrair(caminho=DICIONARIO) -> dict:
    planilhas = pd.read_excel(caminho, sheet_name=None, header=None)
    rotulos: dict = {}
    for nome_aba, bruto in planilhas.items():
        try:
            h = _achar_cabecalho(bruto)
        except ValueError:
            continue
        cab = [_limpo(x).upper() for x in bruto.iloc[h]]
        col_nome = next(i for i, x in enumerate(cab) if "NOME DA VARI" in x)
        col_desc = next((i for i, x in enumerate(cab) if "DESCRI" in x), col_nome + 1)
        col_var = next((i for i, x in enumerate(cab) if "VARIÁVEIS" in x or "VARIAVEIS" in x
                        or x.startswith("CATEGORIA")), col_desc + 1)
        col_cat = col_var + 1

        atual = None
        for i in range(h + 1, len(bruto)):
            linha = bruto.iloc[i]
            nome = _limpo(linha.iloc[col_nome])
            if nome:
                atual = nome if nome in ATRIBUTOS else None
                if atual:
                    rotulos.setdefault(atual, {"pergunta": _limpo(linha.iloc[col_desc]),
                                               "opcoes": {}})
            if atual is None:
                continue
            cod = _limpo(linha.iloc[col_var]) if col_var < len(linha) else ""
            cat = _limpo(linha.iloc[col_cat]) if col_cat < len(linha) else ""
            if cod and cat:
                rotulos[atual]["opcoes"][cod] = cat
    return rotulos


if __name__ == "__main__":
    caminho = sys.argv[1] if len(sys.argv) > 1 else DICIONARIO
    rot = extrair(caminho)
    ausentes = [a for a in ATRIBUTOS if a not in rot or not rot[a]["opcoes"]]
    ROTULOS.write_text(json.dumps(rot, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Rótulos extraídos para {len(rot)} variáveis -> {ROTULOS}")
    for v in ("Q006", "TP_DEPENDENCIA_ADM_ESC"):
        if v in rot:
            print(f"  {v}: {rot[v]['pergunta'][:70]}")
            for k, txt in list(rot[v]["opcoes"].items())[:4]:
                print(f"     {k} = {txt}")
    if ausentes:
        print(f"ATENÇÃO: sem rótulos para {ausentes}. A aplicação mostrará os códigos.")
