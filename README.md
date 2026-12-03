# Predição de Alto Desempenho no ENEM 2023 com Variáveis Sociodemográficas

Trabalho Final da disciplina **DEIN0118 — Inteligência Artificial** (UFMA, 2026.2).

O projeto investiga até que ponto variáveis sociodemográficas e do questionário socioeconômico dos **Microdados do ENEM 2023 (INEP)** permitem estimar a probabilidade de um participante atingir **média geral ≥ 600 pontos** (considerando as 4 provas objetivas e a redação), comparando quatro abordagens de classificação, interpretando o modelo vencedor via **TreeSHAP** e **importância por permutação**, auditando disparidades entre subgrupos e disponibilizando uma aplicação web interativa em **Streamlit**.

---

## Vídeo de demonstração

- **Link do vídeo (até 5 min):** https://drive.google.com/drive/folders/1Rmf5YKOiQlBiOqXwa-x3NwlDvo9FX6dT?usp=sharing

---

## Estrutura do repositório

```text
modelo-de-predicao-de-alto-desempenho-enem/
├── app/
│   ├── app.py              # Interface Streamlit (predição individual, lote CSV, ética e histórico)
│   └── nucleo.py           # Validação de entradas, inferência com pipeline salvo, TreeSHAP e logs
├── artigo/
│   ├── artigo_sbc.pdf      # Artigo científico compilado no formato oficial SBC (12 páginas)
│   ├── artigo_sbc.tex      # Código-fonte LaTeX do artigo
│   ├── referencias.bib     # Base bibliográfica BibTeX (11 referências verificadas)
│   ├── sbc-template.sty    # Estilo oficial SBC (não modificado)
│   └── sbc.bst             # Estilo bibliográfico oficial SBC
├── modelos/
│   ├── modelo_final.joblib # Pipeline completo salvo (SimpleImputer + OneHotEncoder + LightGBM)
│   ├── metadados.json      # Hiperparâmetros, limiar ótimo, métricas e categorias vistas no treino
│   └── rotulos.json        # Perguntas e opções extraídas do dicionário oficial do INEP
├── resultados/
│   ├── figuras/            # Figuras 01–14 em PDF/PNG (EDA, ROC/PR, SHAP, equidade, arquitetura, app)
│   └── *.csv / *.tex       # Tabelas de CV, teste, busca de hiperparâmetros e análise de grupos
├── src/
│   ├── config.py           # Caminhos, atributos (34 variáveis), corte (600) e semente (42)
│   ├── preparar_dados.py   # Filtragem de presentes/redação válida e amostragem de 200 mil registros
│   ├── extrair_rotulos.py  # Extração automática do dicionário XLSX do INEP para JSON
│   ├── dados.py            # Carga da amostra, criação do alvo e split estratificado 80/20
│   ├── modelos.py          # Pré-processamento e catálogo de modelos + espaços de busca
│   ├── eda.py              # Análise exploratória e geração das figuras 01–06
│   └── treinar.py          # Busca aleatória, CV 5-fold, teste final, SHAP e análise de grupos
├── tests/
│   └── test_pipeline.py    # Testes automatizados do pipeline, validação, TreeSHAP e interface
├── requirements.txt
└── README.md
```

---

## Resumo dos resultados (conjunto de teste, $n = 40.000$)

Amostra total de **200.000 participantes válidos** (160.000 treino / 40.000 teste), com **28,08%** na classe positiva (`MEDIA_GERAL >= 600`).

| Modelo | AUC-ROC | AUC-PR | F1 | Precisão | Revocação | Acurácia bal. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (prior) | 0,5000 | 0,2807 | 0,4384 | 0,2807 | 1,0000 | 0,5000 |
| Regressão Logística | 0,8106 | 0,6382 | 0,6135 | 0,5333 | 0,7223 | 0,7378 |
| **LightGBM (final)** | **0,8178** | **0,6563** | **0,6172** | **0,5523** | 0,6995 | 0,7391 |
| MLP | 0,8165 | 0,6520 | 0,6146 | 0,5286 | **0,7339** | **0,7392** |

---

## Como instalar e executar em uma máquina limpa

O repositório já inclui `modelos/modelo_final.joblib`, `modelos/metadados.json` e `modelos/rotulos.json`, portanto **não é necessário baixar os microdados completos do INEP para executar a aplicação ou os testes**.

### 1. Clonar o repositório e criar o ambiente virtual

```bash
git clone https://github.com/Douglas-Au/modelo-de-predicao-de-alto-desempenho-enem.git
cd modelo-de-predicao-de-alto-desempenho-enem
python3 -m venv .venv
source .venv/bin/activate   # No Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Executar a aplicação web (Streamlit)

```bash
streamlit run app/app.py
```

A aplicação abrirá no navegador (padrão `http://localhost:8501`) com três abas:
1. **Predição individual:** formulário com os 34 atributos (e perfis de exemplo pré-configurados), validação de entradas, probabilidade estimada, faixa de confiança e gráfico de contribuições locais **TreeSHAP**, além de registro opcional de feedback anônimo.
2. **Predição em lote (CSV):** download de arquivo modelo, validação rigorosa de esquema/categorias e exportação das predições.
3. **Desempenho, ética e histórico:** métricas comparativas no teste, auditoria de equidade por subgrupo e histórico de registros da sessão.

### 3. Executar os testes automatizados

```bash
python -m unittest discover -s tests -v
```

---

## Como reproduzir o preparo de dados e o treinamento do zero

1. Baixe os **Microdados do ENEM 2023** no portal oficial de Dados Abertos do INEP e coloque em `dados/`:
   - `dados/MICRODADOS_ENEM_2023.csv`
   - `dados/dicionario/Dicionário_Microdados_Enem_2023.xlsx`
2. Execute os scripts na ordem abaixo a partir da raiz do projeto:

```bash
python src/preparar_dados.py     # Gera dados/enem2023_amostra.parquet (200.000 linhas)
python src/extrair_rotulos.py    # Gera modelos/rotulos.json
python src/eda.py                # Gera figuras 01–06 e tabelas de EDA em resultados/
python src/treinar.py            # Otimização, CV 5-fold, teste final, SHAP e modelo salvo
```

*(Para testar rapidamente o fluxo de treino com busca reduzida, utilize `python src/treinar.py --rapido`.)*

---

## Contexto de uso, limitações e ética

- **Finalidade:** apoio exploratório e educacional para educadores, gestores e pesquisadores analisarem associações entre perfil socioeconômico/escolar e desempenho no ENEM 2023.
- **Limitações:** o modelo utiliza apenas informações sociodemográficas anteriores à prova; não prevê notas exatas nem mede capacidade ou esforço individual.
- **Riscos éticos:** como evidenciado em `resultados/analise_grupos.csv`, taxas de erro e revocação variam entre grupos (por exemplo, rede de ensino e cor/raça) em razão de desigualdades estruturais nos dados. Esta ferramenta **não deve ser utilizada** para triagem excludente, seleção ou decisões individuais punitivas.
