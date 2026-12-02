"""Análise exploratória: gera figuras (PDF + PNG) e tabelas para o artigo.

Uso:  python src/eda.py
Saídas em resultados/figuras/ e resultados/eda_*.csv
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from config import (ALVO, ATRIBUTOS, CORTE_ALVO, FIGURAS, NOTAS, RESULTADOS,
                    ROTULOS)
from dados import carregar

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
AZUL, CINZA = "#2a6f97", "#9aa5b1"

ROT = json.loads(ROTULOS.read_text(encoding="utf-8")) if ROTULOS.exists() else {}


def rotulo(var, cod, tam=28):
    chave = str(int(cod)) if isinstance(cod, (float, np.floating)) and float(cod).is_integer() else str(cod)
    txt = ROT.get(var, {}).get("opcoes", {}).get(chave, chave)
    return txt if len(txt) <= tam else txt[: tam - 1] + "…"


def salvar(fig, nome):
    for ext in ("pdf", "png"):
        fig.savefig(FIGURAS / f"{nome}.{ext}")
    plt.close(fig)
    print(f"  figura: {nome}")


def cramers_v(x, y):
    tab = pd.crosstab(x, y)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return np.nan
    chi2 = chi2_contingency(tab, correction=False)[0]
    n = tab.values.sum()
    r, k = tab.shape
    return np.sqrt((chi2 / n) / max(1, min(r - 1, k - 1)))


def main():
    df = carregar()
    print(f"Amostra: {df.shape[0]:,} linhas x {len(ATRIBUTOS)} atributos")
    resumo = {
        "n_amostra": len(df),
        "prop_positivos": round(df[ALVO].mean(), 4),
        "media_geral_media": round(df["MEDIA_GERAL"].mean(), 1),
        "media_geral_dp": round(df["MEDIA_GERAL"].std(), 1),
    }

    # 1) Distribuição da média geral com o corte
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(df["MEDIA_GERAL"], bins=80, color=AZUL, alpha=.85)
    ax.axvline(CORTE_ALVO, color="black", ls="--", lw=1)
    ax.text(CORTE_ALVO + 5, ax.get_ylim()[1] * .9,
            f"corte = {CORTE_ALVO}\n{df[ALVO].mean():.1%} positivos", fontsize=9)
    ax.set_xlabel("Média geral (4 provas objetivas + redação)")
    ax.set_ylabel("Participantes")
    salvar(fig, "01_distribuicao_media")

    # 2) Ausentes por atributo
    aus = df[ATRIBUTOS].isna().mean().sort_values(ascending=False)
    aus.to_csv(RESULTADOS / "eda_ausentes.csv", header=["prop_ausente"])
    aus = aus[aus > 0]
    if len(aus):
        fig, ax = plt.subplots(figsize=(6, max(2, .28 * len(aus))))
        ax.barh(aus.index[::-1], aus.values[::-1] * 100, color=CINZA)
        ax.set_xlabel("% de valores ausentes")
        salvar(fig, "02_ausentes")
    resumo["atributos_com_ausentes"] = int(len(aus))

    # 3) Taxa de alto desempenho por faixa de renda (Q006)
    if "Q006" in df:
        taxa = df.groupby("Q006")[ALVO].agg(["mean", "size"]).sort_index()
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        ax.bar(range(len(taxa)), taxa["mean"] * 100, color=AZUL)
        ax.set_xticks(range(len(taxa)), [str(i) for i in taxa.index])
        ax.set_xlabel("Faixa de renda familiar mensal (Q006; A = nenhuma … Q = maior faixa)")
        ax.set_ylabel(f"% com média ≥ {CORTE_ALVO}")
        ax.axhline(df[ALVO].mean() * 100, color="black", ls=":", lw=1)
        salvar(fig, "03_taxa_por_renda")
        taxa.to_csv(RESULTADOS / "eda_taxa_renda.csv")

    # 4) Taxa por rede de ensino, cor/raça e escolaridade da mãe (Q002)
    painel = [("TP_DEPENDENCIA_ADM_ESC", "Rede da escola"),
              ("TP_COR_RACA", "Cor/raça"),
              ("Q002", "Escolaridade da mãe")]
    painel = [p for p in painel if p[0] in df]
    fig, axes = plt.subplots(1, len(painel), figsize=(4.2 * len(painel), 3.6))
    for ax, (var, titulo) in zip(np.atleast_1d(axes), painel):
        col = df[var].astype("object").where(df[var].notna(), "Ausente")
        t = (df.assign(_v=col)
             .groupby("_v")[ALVO].agg(["mean", "size"]))
        t = t[t["size"] >= 200].sort_values("mean")
        ax.barh([rotulo(var, i, 22) for i in t.index], t["mean"] * 100, color=AZUL)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel(f"% com média ≥ {CORTE_ALVO}")
    fig.tight_layout()
    salvar(fig, "04_taxa_por_grupo")

    # 5) Associação (V de Cramér) de cada atributo com o alvo
    assoc = pd.Series({c: cramers_v(df[c].astype("object").where(df[c].notna(), "NA").astype(str), df[ALVO])
                       for c in ATRIBUTOS}).sort_values(ascending=False)
    assoc.to_csv(RESULTADOS / "eda_cramers_v.csv", header=["cramers_v"])
    top = assoc.head(15)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(top.index[::-1], top.values[::-1], color=AZUL)
    ax.set_xlabel("V de Cramér com o alvo")
    salvar(fig, "05_associacao_alvo")

    # 6) Redundância entre atributos (V de Cramér par a par, 15 mais associados)
    cols = list(top.index)
    amostra = df[cols].astype("object").fillna("NA").astype(str).sample(min(30_000, len(df)), random_state=0)
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = cramers_v(amostra[a], amostra[b])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=.8, label="V de Cramér")
    salvar(fig, "06_redundancia_atributos")

    # 7) Outliers/consistência nas notas (para a seção de Dados)
    desc = df[NOTAS + ["MEDIA_GERAL"]].describe().T.round(1)
    desc["n_zeros"] = (df[NOTAS + ["MEDIA_GERAL"]] == 0).sum()
    desc.to_csv(RESULTADOS / "eda_notas.csv")

    (RESULTADOS / "eda_resumo.json").write_text(json.dumps(resumo, indent=2))
    print("\nResumo:", resumo)
    print("Top 5 associações:", assoc.head(5).round(3).to_dict())


if __name__ == "__main__":
    main()
