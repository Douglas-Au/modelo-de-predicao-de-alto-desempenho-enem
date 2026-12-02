"""Testes automatizados do pipeline, validação de entrada e explicabilidade local."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "app"))
sys.path.insert(0, str(RAIZ / "src"))

from config import ATRIBUTOS  # noqa: E402
from dados import preparar_X  # noqa: E402
from nucleo import (  # noqa: E402
    carregar_artefatos,
    carregar_historico,
    perfis_exemplo,
    prever_e_explicar,
    prever_lote,
    registrar_feedback,
    validar_dataframe,
    validar_registro,
)


class TestPipelineEAplicacao(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.modelo, cls.meta, cls.rotulos = carregar_artefatos()
        cls.perfis = perfis_exemplo()

    def test_preparar_x_normaliza_tipos_e_ausentes(self) -> None:
        base = dict(next(iter(self.perfis.values())))
        base["TP_FAIXA_ETARIA"] = 2.0
        base["TP_DEPENDENCIA_ADM_ESC"] = np.nan
        base["TP_LOCALIZACAO_ESC"] = None
        X = preparar_X(pd.DataFrame([base]))
        self.assertEqual(list(X.columns), ATRIBUTOS)
        self.assertEqual(X.iloc[0]["TP_FAIXA_ETARIA"], "2")
        self.assertIsNone(X.iloc[0]["TP_DEPENDENCIA_ADM_ESC"])
        self.assertIsNone(X.iloc[0]["TP_LOCALIZACAO_ESC"])

    def test_perfis_exemplo_validos_e_consistentes(self) -> None:
        resultados = {}
        for nome, perfil in self.perfis.items():
            erros = validar_registro(perfil, self.meta)
            self.assertEqual(erros, [], f"Perfil '{nome}' falhou na validação: {erros}")
            res = prever_e_explicar(self.modelo, self.meta, self.rotulos, perfil, top_n=8)
            self.assertGreater(res["probabilidade"], 0.0)
            self.assertLess(res["probabilidade"], 1.0)
            self.assertEqual(res["classe"], int(res["probabilidade"] >= res["limiar"]))
            self.assertEqual(len(res["explicacao"]), 8)
            # Propriedade de aditividade exata do TreeSHAP em log-odds
            prob_reconstruida = float(expit(res["base_logit"] + res["soma_shap"]))
            self.assertAlmostEqual(prob_reconstruida, res["probabilidade"], places=4)
            resultados[nome] = res["probabilidade"]

        self.assertGreater(
            resultados["Concluinte escola privada (renda alta)"],
            resultados["Concluinte escola pública rural (sem computador)"],
        )

    def test_validacao_rejeita_entradas_invalidas(self) -> None:
        invalido = dict(next(iter(self.perfis.values())))
        invalido["TP_SEXO"] = "X"
        invalido["Q006"] = "Z"
        erros = validar_registro(invalido, self.meta)
        self.assertEqual(len(erros), 2)

        faltando = dict(next(iter(self.perfis.values())))
        del faltando["Q024"]
        erros_falt = validar_registro(faltando, self.meta)
        self.assertTrue(any("Q024" in e for e in erros_falt))

        vazio_obrigatorio = dict(next(iter(self.perfis.values())))
        vazio_obrigatorio["Q006"] = None
        erros_vazio = validar_registro(vazio_obrigatorio, self.meta)
        self.assertTrue(any("Q006" in e for e in erros_vazio))

    def test_validacao_e_predicao_em_lote(self) -> None:
        df_vazio = pd.DataFrame(columns=ATRIBUTOS)
        X_err, erros_vazio = validar_dataframe(df_vazio, self.meta)
        self.assertIsNone(X_err)
        self.assertTrue(erros_vazio)

        df_ok = pd.DataFrame(list(self.perfis.values()))
        X_ok, erros_ok = validar_dataframe(df_ok, self.meta)
        self.assertEqual(erros_ok, [])
        self.assertIsNotNone(X_ok)
        saida = prever_lote(self.modelo, self.meta, X_ok)
        self.assertEqual(len(saida), len(self.perfis))
        self.assertIn("PROBABILIDADE_ALTO_DESEMPENHO", saida.columns)
        self.assertIn("PREDICAO", saida.columns)

    def test_registro_e_leitura_feedback(self) -> None:
        perfil = next(iter(self.perfis.values()))
        with tempfile.TemporaryDirectory() as tmp:
            arq = Path(tmp) / "historico.csv"
            registrar_feedback(perfil, 0.42, 0, "Sim, faz sentido", "Teste unitário", caminho=arq)
            hist = carregar_historico(caminho=arq)
            self.assertEqual(len(hist), 1)
            self.assertAlmostEqual(float(hist.iloc[0]["probabilidade"]), 0.42, places=4)
            self.assertEqual(hist.iloc[0]["avaliacao"], "Sim, faz sentido")

    def test_streamlit_app_render_e_validacao(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(RAIZ / "app" / "app.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception)

        btn_prever = next(b for b in at.button if "Estimar probabilidade" in b.label)
        btn_prever.click().run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.metric) >= 3)

        # Simula campo obrigatório não selecionado e valida mensagem de erro
        at.session_state["campo_Q006"] = "__VAZIO__"
        btn_prever = next(b for b in at.button if "Estimar probabilidade" in b.label)
        btn_prever.click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Q006" in err.value for err in at.error))


if __name__ == "__main__":
    unittest.main()
