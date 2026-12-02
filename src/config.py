"""Configurações centrais do projeto (caminhos, atributos, alvo, semente)."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados"
AMOSTRA = DADOS / "enem2023_amostra.parquet"
DICIONARIO = DADOS / "dicionario" / "Dicionário_Microdados_Enem_2023.xlsx"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RESULTADOS / "figuras"
MODELOS = RAIZ / "modelos"
ROTULOS = MODELOS / "rotulos.json"

SEED = 42
TEST_SIZE = 0.20
CORTE_ALVO = 600  # média geral (4 objetivas + redação) >= 600 -> classe positiva
ALVO = "ALTO_DESEMPENHO"

NOTAS = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT", "NU_NOTA_REDACAO"]

# Atributos sociodemográficos usados como entrada. Notas, presenças e status da
# redação NUNCA entram como atributos (vazamento de dados).
ATRIBUTOS_BASE = [
    "TP_FAIXA_ETARIA", "TP_SEXO", "TP_ESTADO_CIVIL", "TP_COR_RACA",
    "TP_ST_CONCLUSAO", "TP_ESCOLA", "TP_DEPENDENCIA_ADM_ESC",
    "TP_LOCALIZACAO_ESC", "SG_UF_PROVA",
]
QUESTIONARIO = [f"Q{i:03d}" for i in range(1, 26)]
ATRIBUTOS = ATRIBUTOS_BASE + QUESTIONARIO

# Todos os atributos são categóricos (códigos numéricos ou letras do dicionário).
# Mesmo os ordinais (renda, escolaridade) são tratados como categorias: o one-hot
# não impõe distâncias entre níveis e funciona bem para os três modelos.

# Variáveis usadas na análise de erros por grupo (seção de Ética).
GRUPOS_ANALISE = {
    "TP_DEPENDENCIA_ADM_ESC": "Rede da escola",
    "TP_COR_RACA": "Cor/raça",
    "TP_SEXO": "Sexo",
    "REGIAO": "Região",
}

REGIOES = {
    "Norte": ["AC", "AP", "AM", "PA", "RO", "RR", "TO"],
    "Nordeste": ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"],
    "Centro-Oeste": ["DF", "GO", "MT", "MS"],
    "Sudeste": ["ES", "MG", "RJ", "SP"],
    "Sul": ["PR", "RS", "SC"],
}
UF_PARA_REGIAO = {uf: reg for reg, ufs in REGIOES.items() for uf in ufs}

for _p in (FIGURAS, MODELOS):
    _p.mkdir(parents=True, exist_ok=True)
