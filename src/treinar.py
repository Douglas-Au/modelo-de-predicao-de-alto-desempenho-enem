"""Treino, validação cruzada, avaliação final, interpretabilidade e persistência.

Uso:
    python src/treinar.py            # busca completa (n_iter=15)
    python src/treinar.py --rapido   # busca curta, para testar o fluxo

Protocolo (sem vazamento):
  1. Split estratificado 80/20 (dados.dividir). O teste fica guardado.
  2. RandomizedSearchCV (3 folds, AUC-ROC) numa subamostra do treino.
  3. Validação cruzada estratificada 5-fold no treino inteiro com os melhores
     hiperparâmetros: média ± desvio de cada métrica. O limiar de decisão de
     cada modelo é escolhido nas predições out-of-fold (máximo F1).
  4. Modelo final escolhido pela maior AUC-ROC média na validação cruzada.
  5. Todos os modelos são reajustados no treino inteiro e avaliados UMA vez no teste.
"""
import argparse
import json
import platform
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import ttest_rel
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from config import (ALVO, ATRIBUTOS, CORTE_ALVO, FIGURAS, GRUPOS_ANALISE,
                    MODELOS, RESULTADOS, ROTULOS, SEED)
from dados import carregar, dividir, preparar_X
from modelos import catalogo, pipeline

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def salvar(fig, nome):
    for ext in ("pdf", "png"):
        fig.savefig(FIGURAS / f"{nome}.{ext}")
    plt.close(fig)
    print(f"  figura: {nome}")


def metricas(y, p, limiar):
    yhat = (p >= limiar).astype(int)
    return {
        "AUC-ROC": roc_auc_score(y, p),
        "AUC-PR": average_precision_score(y, p),
        "F1": f1_score(y, yhat, zero_division=0),
        "Precisão": precision_score(y, yhat, zero_division=0),
        "Revocação": recall_score(y, yhat, zero_division=0),
        "Acurácia bal.": balanced_accuracy_score(y, yhat),
    }


def melhor_limiar(y, p):
    prec, rec, lim = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(lim) else 0
    return float(lim[i]) if len(lim) else 0.5


def buscar(nome, est, espaco, X, y, n_iter, n_sub):
    """Busca aleatória de hiperparâmetros numa subamostra estratificada do treino."""
    if espaco is None:
        return {}, None
    idx = (pd.Series(y).groupby(y, group_keys=False)
           .apply(lambda s: s.sample(frac=min(1, n_sub / len(y)), random_state=SEED))
           .index)
    busca = RandomizedSearchCV(
        pipeline(est), espaco, n_iter=n_iter, scoring="roc_auc",
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
        random_state=SEED, n_jobs=-1, refit=False)
    t = time.time()
    busca.fit(X.iloc[idx], y[idx])
    print(f"  busca {nome}: AUC={busca.best_score_:.4f} em {time.time() - t:.0f}s")
    res = pd.DataFrame(busca.cv_results_)[["params", "mean_test_score", "std_test_score"]]
    res.sort_values("mean_test_score", ascending=False).to_csv(
        RESULTADOS / f"busca_{nome.split()[0].lower()}.csv", index=False)
    return busca.best_params_, busca.best_score_


def validar(est, X, y):
    """CV 5-fold manual: guarda predições out-of-fold, AUC de treino e tempos."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    folds, auc_treino, tempos = [], [], []
    for tr, va in skf.split(X, y):
        m = clone(est)
        t = time.time()
        m.fit(X.iloc[tr], y[tr])
        tempos.append(time.time() - t)
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        folds.append(va)
        auc_treino.append(roc_auc_score(y[tr], m.predict_proba(X.iloc[tr])[:, 1]))
    limiar = melhor_limiar(y, oof)
    por_fold = pd.DataFrame([metricas(y[va], oof[va], limiar) for va in folds])
    return por_fold, limiar, oof, float(np.mean(auc_treino)), float(np.mean(tempos))


def nomes_agregados(prep):
    """Mapeia cada coluna do one-hot para o atributo original."""
    saida = prep.get_feature_names_out()
    origem = []
    for nome in saida:
        nome = nome.split("__", 1)[-1]
        origem.append(next(a for a in sorted(ATRIBUTOS, key=len, reverse=True)
                           if nome.startswith(a + "_")))
    return np.array(saida), np.array(origem)


def main(rapido=False):
    t0 = time.time()
    df = carregar()
    treino, teste = dividir(df)
    Xtr, ytr = preparar_X(treino), treino[ALVO].to_numpy()
    Xte, yte = preparar_X(teste), teste[ALVO].to_numpy()
    print(f"Treino: {len(ytr):,} ({ytr.mean():.1%} positivos) | "
          f"Teste: {len(yte):,} ({yte.mean():.1%} positivos)")

    n_iter, n_sub = (3, 8_000) if rapido else (15, 40_000)
    cat = catalogo()
    linhas_cv, cv_folds, limiares, params, auc_treino, finais = [], {}, {}, {}, {}, {}

    for nome, (est, espaco) in cat.items():
        print(f"\n== {nome} ==")
        best, _ = buscar(nome, est, espaco, Xtr, ytr, n_iter, n_sub)
        params[nome] = {k.replace("modelo__", ""): (v if not isinstance(v, np.generic) else v.item())
                        for k, v in best.items()}
        modelo = pipeline(clone(est)).set_params(**best)
        por_fold, lim, _, auc_tr, t_fit = validar(modelo, Xtr, ytr)
        cv_folds[nome], limiares[nome], auc_treino[nome] = por_fold, lim, auc_tr
        linha = {"Modelo": nome}
        for c in por_fold.columns:
            linha[c] = f"{por_fold[c].mean():.3f} ± {por_fold[c].std():.3f}"
        linha["AUC treino"] = f"{auc_tr:.3f}"
        linha["Limiar"] = f"{lim:.3f}"
        linha["Tempo/fold (s)"] = f"{t_fit:.1f}"
        linhas_cv.append(linha)
        print(f"  CV AUC={por_fold['AUC-ROC'].mean():.4f}±{por_fold['AUC-ROC'].std():.4f} "
              f"| F1={por_fold['F1'].mean():.4f} | AUC treino={auc_tr:.4f} | limiar={lim:.3f}")
        modelo.fit(Xtr, ytr)  # reajuste no treino inteiro
        finais[nome] = modelo

    tab_cv = pd.DataFrame(linhas_cv)
    tab_cv.to_csv(RESULTADOS / "tabela_cv.csv", index=False)
    tab_cv.to_latex(RESULTADOS / "tabela_cv.tex", index=False)

    # AUC por fold (para o artigo) + teste t pareado do melhor contra os outros
    auc_folds = pd.DataFrame({n: f["AUC-ROC"].values for n, f in cv_folds.items()})
    auc_folds.index = [f"fold {i + 1}" for i in range(5)]
    auc_folds.to_csv(RESULTADOS / "auc_por_fold.csv")
    melhor = auc_folds.mean().idxmax()
    comparacoes = {}
    for n in auc_folds.columns:
        if n != melhor:
            t, p = ttest_rel(auc_folds[melhor], auc_folds[n])
            comparacoes[n] = {"t": round(float(t), 3), "p": float(p)}
    print(f"\nMelhor na CV (AUC-ROC): {melhor}")

    # ---- Avaliação final no teste (uma única vez) ----
    linhas_te, probs = [], {}
    for nome, m in finais.items():
        p = m.predict_proba(Xte)[:, 1]
        probs[nome] = p
        linhas_te.append({"Modelo": nome,
                          **{k: round(v, 4) for k, v in metricas(yte, p, limiares[nome]).items()}})
    tab_te = pd.DataFrame(linhas_te)
    tab_te.to_csv(RESULTADOS / "tabela_teste.csv", index=False)
    tab_te.to_latex(RESULTADOS / "tabela_teste.tex", index=False, float_format="%.3f")
    print("\nTeste:\n", tab_te.to_string(index=False))

    # Curvas ROC e PR
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    for nome, p in probs.items():
        if nome.startswith("Dummy"):
            a1.plot([0, 1], [0, 1], "k:", lw=1.0, label=f"{nome} ({roc_auc_score(yte, p):.3f})")
            a2.axhline(yte.mean(), color="k", ls=":", lw=1.0,
                       label=f"{nome} ({average_precision_score(yte, p):.3f})")
            continue
        fpr, tpr, _ = roc_curve(yte, p)
        a1.plot(fpr, tpr, label=f"{nome} ({roc_auc_score(yte, p):.3f})")
        pr, rc, _ = precision_recall_curve(yte, p)
        a2.plot(rc, pr, label=f"{nome} ({average_precision_score(yte, p):.3f})")
    a1.set(xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos", title="ROC")
    a2.set(xlabel="Revocação", ylabel="Precisão", title="Precisão-Revocação", ylim=(0, 1.05))
    a1.legend(fontsize=7); a2.legend(fontsize=7)
    fig.tight_layout()
    salvar(fig, "07_curvas_roc_pr")

    # Matriz de confusão do melhor
    final, lim = finais[melhor], limiares[melhor]
    yhat = (probs[melhor] >= lim).astype(int)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ConfusionMatrixDisplay(confusion_matrix(yte, yhat),
                           display_labels=[f"< {CORTE_ALVO}", f"≥ {CORTE_ALVO}"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=",")
    ax.set(xlabel="Classe prevista", ylabel="Classe real", title=f"{melhor} (limiar {lim:.2f})")
    salvar(fig, "08_matriz_confusao")

    # ---- Interpretabilidade ----
    imp = interpretar(finais, melhor, Xte, yte)

    # ---- Análise de erros por grupo (seção de Ética) ----
    grupos = analise_grupos(teste, yte, probs[melhor], lim)

    # ---- Persistência ----
    joblib.dump(final, MODELOS / "modelo_final.joblib", compress=3)
    categorias = {a: sorted(Xtr[a].dropna().unique().tolist()) for a in ATRIBUTOS}
    meta = {
        "modelo": melhor,
        "limiar": lim,
        "corte_alvo": CORTE_ALVO,
        "atributos": ATRIBUTOS,
        "categorias_vistas": categorias,
        "hiperparametros": params,
        "metricas_teste": tab_te.set_index("Modelo").loc[melhor].to_dict(),
        "metricas_cv": tab_cv.set_index("Modelo").loc[melhor].to_dict(),
        "teste_t_pareado_auc": comparacoes,
        "importancia_top10": imp.head(10).round(4).to_dict(),
        "prevalencia_treino": float(ytr.mean()),
        "n_treino": int(len(ytr)), "n_teste": int(len(yte)),
        "seed": SEED,
        "versoes": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                    "pandas": pd.__version__, "numpy": np.__version__},
        "rotulos_disponiveis": ROTULOS.exists(),
    }
    try:
        import lightgbm
        meta["versoes"]["lightgbm"] = lightgbm.__version__
    except ImportError:
        pass
    (MODELOS / "metadados.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nModelo salvo: {MODELOS / 'modelo_final.joblib'} | "
          f"tempo total {(time.time() - t0) / 60:.1f} min")


def interpretar(finais, melhor, Xte, yte):
    """SHAP (LightGBM), importância por permutação (melhor modelo) e coeficientes (LogReg)."""
    sub = Xte.sample(min(5_000, len(Xte)), random_state=SEED)
    ysub = yte[sub.index]

    # Permutação no espaço ORIGINAL dos atributos (independe do modelo)
    perm = permutation_importance(finais[melhor], sub, ysub, scoring="roc_auc",
                                  n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(perm.importances_mean, index=ATRIBUTOS).sort_values(ascending=False)
    pd.DataFrame({"media": imp, "dp": pd.Series(perm.importances_std, index=ATRIBUTOS)[imp.index]}
                 ).to_csv(RESULTADOS / "importancia_permutacao.csv")
    top = imp.head(15)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(top.index[::-1], top.values[::-1], color="#2a6f97")
    ax.set_xlabel("Queda média da AUC-ROC ao embaralhar o atributo")
    ax.set_title(f"Importância por permutação — {melhor}", fontsize=10)
    salvar(fig, "09_importancia_permutacao")

    # SHAP do LightGBM, agregado por atributo original
    if "LightGBM" in finais:
        try:
            import shap
            lgb = finais["LightGBM"]
            prep, modelo = lgb.named_steps["prep"], lgb.named_steps["modelo"]
            Z = prep.transform(sub)
            Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
            # Valores SHAP exatos do próprio LightGBM (TreeSHAP); a última coluna é o viés.
            sv = modelo.predict(Z, pred_contrib=True)[:, :-1]
            nomes, origem = nomes_agregados(prep)
            agg = (pd.DataFrame(np.abs(sv), columns=nomes).T
                   .groupby(origem).sum().T.mean().sort_values(ascending=False))
            agg.to_csv(RESULTADOS / "shap_agregado.csv", header=["media_abs_shap"])
            t = agg.head(15)
            fig, ax = plt.subplots(figsize=(6, 4.2))
            ax.barh(t.index[::-1], t.values[::-1], color="#2a6f97")
            ax.set_xlabel("Média |SHAP| (soma das categorias do atributo)")
            ax.set_title("SHAP — LightGBM", fontsize=10)
            salvar(fig, "10_shap_agregado")
            # beeswarm das 15 categorias mais importantes
            plt.figure()
            shap.summary_plot(sv, Z,
                              feature_names=[n.split("__", 1)[-1] for n in nomes],
                              max_display=15, show=False, plot_size=(7, 5))
            fig = plt.gcf()
            salvar(fig, "11_shap_beeswarm")
        except Exception as e:  # SHAP é complementar; não derruba o treino
            print(f"  (SHAP não gerado: {e})")

    # Coeficientes da regressão logística (interpretação direta do baseline)
    if "Regressão Logística" in finais:
        lr = finais["Regressão Logística"]
        nomes = [n.split("__", 1)[-1] for n in lr.named_steps["prep"].get_feature_names_out()]
        coef = pd.Series(lr.named_steps["modelo"].coef_[0], index=nomes).sort_values()
        coef.to_csv(RESULTADOS / "coeficientes_logistica.csv", header=["coef"])
    return imp


def analise_grupos(teste, y, p, limiar):
    """Desempenho e taxas de erro por subgrupo no conjunto de teste."""
    rot = json.loads(ROTULOS.read_text(encoding="utf-8")) if ROTULOS.exists() else {}
    yhat = (p >= limiar).astype(int)
    linhas = []
    for var, titulo in GRUPOS_ANALISE.items():
        col = teste[var].astype("object").where(teste[var].notna(), "Ausente")
        for g in pd.unique(col):
            mk = (col == g).to_numpy()
            if mk.sum() < 300:
                continue
            yg, pg, hg = y[mk], p[mk], yhat[mk]
            tn, fp, fn, tp = confusion_matrix(yg, hg, labels=[0, 1]).ravel()
            cod = str(int(g)) if isinstance(g, float) and float(g).is_integer() else str(g)
            linhas.append({
                "Variável": titulo, "Grupo": rot.get(var, {}).get("opcoes", {}).get(cod, cod),
                "n": int(mk.sum()), "Prevalência real": yg.mean(),
                "Taxa prevista positiva": hg.mean(),
                "AUC-ROC": roc_auc_score(yg, pg) if 0 < yg.sum() < len(yg) else np.nan,
                "Revocação (TPR)": tp / max(tp + fn, 1),
                "Taxa falso positivo": fp / max(fp + tn, 1),
                "Precisão": tp / max(tp + fp, 1),
            })
    tab = pd.DataFrame(linhas)
    tab.round(4).to_csv(RESULTADOS / "analise_grupos.csv", index=False)
    tab.to_latex(RESULTADOS / "analise_grupos.tex", index=False, float_format="%.3f")

    # Figura: prevalência real vs prevista e revocação por grupo
    fig, axes = plt.subplots(1, len(GRUPOS_ANALISE), figsize=(4 * len(GRUPOS_ANALISE), 3.8),
                             sharey=False)
    for ax, titulo in zip(axes, GRUPOS_ANALISE.values()):
        t = tab[tab["Variável"] == titulo].sort_values("Prevalência real")
        yy = np.arange(len(t))
        ax.barh(yy - .2, t["Prevalência real"] * 100, .4, label="Real", color="#9aa5b1")
        ax.barh(yy + .2, t["Taxa prevista positiva"] * 100, .4, label="Prevista", color="#2a6f97")
        ax.set_yticks(yy, [str(g)[:20] for g in t["Grupo"]], fontsize=8)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("% classificados ≥ corte")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    salvar(fig, "12_grupos_real_vs_previsto")
    print("\nAnálise por grupo:\n", tab[["Variável", "Grupo", "n", "AUC-ROC",
                                         "Revocação (TPR)", "Taxa falso positivo"]]
          .round(3).to_string(index=False))
    return tab


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="busca curta para testar o fluxo")
    main(ap.parse_args().rapido)
