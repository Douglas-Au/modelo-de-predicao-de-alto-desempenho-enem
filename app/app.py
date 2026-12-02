"""Aplicação Streamlit para predição e explicação de desempenho no ENEM 2023."""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from nucleo import (
    ATRIBUTOS_OPCIONAIS,
    RAIZ,
    carregar_artefatos,
    carregar_historico,
    carregar_tabelas_resultado,
    descrever_opcao,
    perfis_exemplo,
    prever_e_explicar,
    prever_lote,
    registrar_feedback,
    validar_dataframe,
    validar_registro,
)
from config import ATRIBUTOS, CORTE_ALVO  # noqa: E402

VAZIO = "__VAZIO__"
AUSENTE = "__AUSENTE__"

st.set_page_config(
    page_title="ENEM 2023 — Preditor Sociodemográfico",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def _carregar():
    return carregar_artefatos()


def _opcoes_campo(var: str, meta: dict, rotulos: dict) -> tuple[list[str], dict[str, str]]:
    vistas = list(meta.get("categorias_vistas", {}).get(var, []))
    if var == "SG_UF_PROVA":
        codigos = sorted(vistas)
    elif var.startswith("Q") and all(c.isdigit() for c in vistas):
        codigos = sorted(vistas, key=int)
    elif all(c.isdigit() for c in vistas):
        codigos = sorted(vistas, key=int)
    else:
        codigos = sorted(vistas)

    if var in ATRIBUTOS_OPCIONAIS:
        opcoes = [AUSENTE] + codigos
        labels = {AUSENTE: "Ausente / Não se aplica (ex.: egresso)"}
    else:
        opcoes = [VAZIO] + codigos
        labels = {VAZIO: "— Selecione uma opção —"}

    for cod in codigos:
        labels[cod] = f"{cod} — {descrever_opcao(var, cod, rotulos, tam=72)}"
    return opcoes, labels


def _aplicar_perfil_no_estado(perfil: dict) -> None:
    for var in ATRIBUTOS:
        val = perfil.get(var)
        if val is None:
            st.session_state[f"campo_{var}"] = AUSENTE if var in ATRIBUTOS_OPCIONAIS else VAZIO
        else:
            st.session_state[f"campo_{var}"] = str(val)


def _inicializar_estado(perfil_padrao: dict) -> None:
    if "inicializado" not in st.session_state:
        _aplicar_perfil_no_estado(perfil_padrao)
        st.session_state["inicializado"] = True


def _coletar_registro_do_estado() -> dict:
    reg = {}
    for var in ATRIBUTOS:
        val = st.session_state.get(f"campo_{var}", VAZIO)
        if val in (VAZIO, AUSENTE):
            reg[var] = None
        else:
            reg[var] = val
    return reg


def _figura_shap_local(df_shap: pd.DataFrame):
    df_ord = df_shap.iloc[::-1]
    cores = ["#2a6f97" if v >= 0 else "#c44536" for v in df_ord["shap"]]
    fig, ax = plt.subplots(figsize=(6.8, max(3.2, 0.36 * len(df_ord))))
    ax.barh(df_ord["nome"], df_ord["shap"], color=cores, alpha=0.9)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_xlabel("Contribuição SHAP (log-odds para média ≥ 600)")
    ax.set_title("Principais fatores locais que influenciaram esta predição", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _render_sidebar(meta: dict) -> None:
    with st.sidebar:
        st.header("Sobre a ferramenta")
        st.markdown(
            "**Público-alvo:** educadores, gestores públicos, pesquisadores e estudantes "
            "interessados em analisar fatores sociodemográficos associados ao desempenho no ENEM 2023."
        )
        st.markdown(
            f"**O que faz:** estima a probabilidade de um perfil sociodemográfico atingir "
            f"**média geral ≥ {CORTE_ALVO} pontos** (4 provas objetivas + redação) no ENEM 2023, "
            f"usando exatamente o mesmo `Pipeline` (`OneHotEncoder` + `{meta['modelo']}`) ajustado no treino."
        )
        st.warning(
            "**Limitações e uso ético:**\n"
            "- Não prevê a nota individual de um candidato nem mede mérito, esforço ou capacidade.\n"
            "- O modelo captura padrões estatísticos e desigualdades socioeconômicas presentes nos microdados do INEP.\n"
            "- **Não deve ser usada** para seleção, triagem excludente ou decisões individuais punitivas."
        )
        mt = meta.get("metricas_teste", {})
        st.divider()
        st.subheader("Resumo do modelo salvo")
        st.caption(
            f"- **Algoritmo:** {meta.get('modelo')}\n"
            f"- **Amostra:** {meta.get('n_treino', 0):,} treino / {meta.get('n_teste', 0):,} teste\n"
            f"- **AUC-ROC (teste):** {mt.get('AUC-ROC', 0):.3f}\n"
            f"- **F1 (teste):** {mt.get('F1', 0):.3f}\n"
            f"- **Limiar de decisão:** {meta.get('limiar', 0.5):.3f}"
        )


def _render_tab_individual(pipeline, meta: dict, rotulos: dict) -> None:
    perfis = perfis_exemplo()
    _inicializar_estado(next(iter(perfis.values())))

    st.subheader("1. Escolha um perfil de exemplo ou preencha o questionário")
    c_sel, c_btn = st.columns([3, 1])
    with c_sel:
        nome_perfil = st.selectbox(
            "Perfil de exemplo para preenchimento rápido:",
            list(perfis.keys()),
            key="preset_selecionado",
        )
    with c_btn:
        st.write("")
        st.write("")
        if st.button("Carregar perfil", width="stretch"):
            _aplicar_perfil_no_estado(perfis[nome_perfil])
            st.session_state.pop("ultimo_resultado", None)
            st.rerun()

    grupos_form = [
        ("Dados demográficos e escolares (9 campos)", ATRIBUTOS[:9], True),
        ("Família, escolaridade e renda (Q001–Q006)", ATRIBUTOS[9:15], False),
        ("Estrutura domiciliar e acesso digital (Q007–Q025)", ATRIBUTOS[15:], False),
    ]

    for titulo, cols, aberto in grupos_form:
        with st.expander(titulo, expanded=aberto):
            grid = st.columns(2)
            for idx, var in enumerate(cols):
                opcoes, labels = _opcoes_campo(var, meta, rotulos)
                pergunta = rotulos.get(var, {}).get("pergunta", var)
                if var == "TP_FAIXA_ETARIA":
                    pergunta = "Faixa etária"
                with grid[idx % 2]:
                    st.selectbox(
                        f"**{var}** — {pergunta}",
                        options=opcoes,
                        format_func=lambda k, m=labels: m.get(k, k),
                        key=f"campo_{var}",
                    )

    if st.session_state.get("campo_TP_ESCOLA") == "1" and (
        st.session_state.get("campo_TP_DEPENDENCIA_ADM_ESC") != AUSENTE
        or st.session_state.get("campo_TP_LOCALIZACAO_ESC") != AUSENTE
    ):
        st.info(
            "Dica: quando `TP_ESCOLA = 1` (Não respondeu / egresso), nos microdados do ENEM "
            "`TP_DEPENDENCIA_ADM_ESC` e `TP_LOCALIZACAO_ESC` normalmente ficam como *Ausente*."
        )

    if st.button("Estimar probabilidade e explicar predição", type="primary"):
        registro = _coletar_registro_do_estado()
        erros = validar_registro(registro, meta)
        if erros:
            st.session_state.pop("ultimo_resultado", None)
            for err in erros:
                st.error(err)
        else:
            res = prever_e_explicar(pipeline, meta, rotulos, registro, top_n=10)
            st.session_state["ultimo_resultado"] = (registro, res)

    if "ultimo_resultado" in st.session_state:
        registro, res = st.session_state["ultimo_resultado"]
        prob = res["probabilidade"]
        limiar = res["limiar"]
        classe = res["classe"]

        st.divider()
        st.subheader("2. Resultado da predição e interpretabilidade")
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Probabilidade estimada (média ≥ 600)",
            f"{prob:.1%}",
            delta=f"{(prob - limiar):+.1%} vs. limiar ({limiar:.1%})",
        )
        m2.metric(
            "Classificação no limiar ótimo",
            f"Alto desempenho (≥ {CORTE_ALVO})" if classe == 1 else f"Abaixo do corte (< {CORTE_ALVO})",
        )
        m3.metric("Confiança da predição", res["confianca"])

        st.progress(min(max(prob, 0.0), 1.0))
        st.caption(res["confianca_desc"])

        col_graf, col_tab = st.columns([1.15, 1.0])
        with col_graf:
            fig = _figura_shap_local(res["explicacao"])
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with col_tab:
            df_show = res["explicacao"].copy()
            df_show["Direção"] = np.where(df_show["shap"] >= 0, "↑ Aumenta chance", "↓ Reduz chance")
            df_show["SHAP"] = df_show["shap"].map(lambda x: f"{x:+.3f}")
            st.dataframe(
                df_show[["nome", "resposta", "SHAP", "Direção"]].rename(
                    columns={"nome": "Atributo", "resposta": "Valor informado"}
                ),
                width="stretch",
                hide_index=True,
            )

        with st.expander("Registrar predição e enviar feedback (opcional)"):
            with st.form("form_feedback"):
                aval = st.radio(
                    "A predição e os fatores explicados fazem sentido para este perfil?",
                    ["Sim, faz sentido", "Parcialmente", "Não faz sentido"],
                    horizontal=True,
                )
                comentario = st.text_input("Comentário opcional (sem dados pessoais):")
                enviado = st.form_submit_button("Salvar registro anônimo")
                if enviado:
                    registrar_feedback(registro, prob, classe, aval, comentario)
                    st.success("Registro salvo em `app/logs/historico_predicoes.csv`. Obrigado pelo feedback!")


def _render_tab_lote(pipeline, meta: dict) -> None:
    st.subheader("Predição em lote por arquivo CSV")
    st.markdown(
        "Envie um arquivo `.csv` contendo as 34 colunas sociodemográficas (`TP_FAIXA_ETARIA` ... `Q025`). "
        "As entradas são validadas antes da execução e processadas pelo mesmo pipeline salvo."
    )

    exemplos = pd.DataFrame(list(perfis_exemplo().values()))[ATRIBUTOS]
    csv_modelo = exemplos.to_csv(index=False, sep=";").encode("utf-8")
    st.download_button(
        "Baixar CSV modelo (4 perfis de exemplo)",
        data=csv_modelo,
        file_name="modelo_entrada_enem2023.csv",
        mime="text/csv",
    )

    sep = st.radio("Separador do CSV:", [";", ","], horizontal=True)
    arquivo = st.file_uploader("Selecione o arquivo CSV:", type=["csv"])
    if arquivo is not None:
        try:
            bruto = arquivo.getvalue()
            if not bruto.strip():
                st.error("O arquivo enviado está vazio.")
                return
            df_in = pd.read_csv(io.BytesIO(bruto), sep=sep, dtype=str, keep_default_na=True)
        except Exception as exc:
            st.error(f"Não foi possível ler o CSV: {exc}")
            return

        X_val, erros = validar_dataframe(df_in, meta)
        if erros:
            st.error("Foram encontrados problemas de validação no arquivo enviado:")
            for err in erros:
                st.markdown(f"- {err}")
            return

        df_out = prever_lote(pipeline, meta, X_val)
        c1, c2, c3 = st.columns(3)
        c1.metric("Registros válidos", f"{len(df_out):,}")
        c2.metric("Previstos ≥ 600", f"{(df_out['PROBABILIDADE_ALTO_DESEMPENHO'] >= meta['limiar']).mean():.1%}")
        c3.metric("Probabilidade média", f"{df_out['PROBABILIDADE_ALTO_DESEMPENHO'].mean():.1%}")

        st.dataframe(df_out.head(50), width="stretch", hide_index=True)
        st.download_button(
            "Baixar resultados em CSV",
            data=df_out.to_csv(index=False, sep=";").encode("utf-8"),
            file_name="predicoes_enem2023.csv",
            mime="text/csv",
        )


def _render_tab_avaliacao() -> None:
    st.subheader("Desempenho experimental, equidade e registros")
    tabelas = carregar_tabelas_resultado()
    if "teste" in tabelas:
        st.markdown("**Comparação no conjunto de teste (40.000 participantes):**")
        st.dataframe(tabelas["teste"], width="stretch", hide_index=True)

    fig_dir = RAIZ / "resultados" / "figuras"
    c1, c2 = st.columns(2)
    f_roc = fig_dir / "07_curvas_roc_pr.png"
    f_shap = fig_dir / "10_shap_agregado.png"
    if f_roc.exists():
        c1.image(str(f_roc), caption="Curvas ROC e Precisão-Revocação no teste")
    if f_shap.exists():
        c2.image(str(f_shap), caption="Importância global agregada (TreeSHAP)")

    if "grupos" in tabelas:
        st.markdown("**Análise de equidade por subgrupo no conjunto de teste:**")
        st.dataframe(tabelas["grupos"], width="stretch", hide_index=True)
    f_grp = fig_dir / "12_grupos_real_vs_previsto.png"
    if f_grp.exists():
        st.image(str(f_grp), caption="Prevalência real vs. taxa prevista positiva por grupo")

    st.divider()
    st.markdown("**Histórico recente de predições e feedback registrados na aplicação:**")
    hist = carregar_historico()
    if hist.empty:
        st.caption("Nenhum feedback registrado ainda nesta instância.")
    else:
        st.dataframe(hist.tail(25), width="stretch", hide_index=True)


def main() -> None:
    pipeline, meta, rotulos = _carregar()
    _render_sidebar(meta)

    st.title("Predição de Alto Desempenho no ENEM 2023")
    st.caption(
        "Ferramenta interativa baseada exclusivamente em variáveis sociodemográficas e no questionário "
        "socioeconômico dos microdados do INEP (2023). Uso educacional e exploratório."
    )

    tab1, tab2, tab3 = st.tabs([
        "Predição individual",
        "Predição em lote (CSV)",
        "Desempenho, ética e histórico",
    ])
    with tab1:
        _render_tab_individual(pipeline, meta, rotulos)
    with tab2:
        _render_tab_lote(pipeline, meta)
    with tab3:
        _render_tab_avaliacao()


if __name__ == "__main__":
    main()
