# Resultados

Esta pasta contém as saídas (CSVs com `;` como separador e figuras) geradas pelos notebooks. Os valores de desempenho são **F1/acurácia/precisão/*recall* macro** em LOGO-CV (paciente como grupo). Nada aqui foi recalculado: são os arquivos originais, apenas reorganizados em subpastas.

> **Aviso sobre reexecução.** Os notebooks gravam em modo *append* (`mode='a'` quando o arquivo já existe). Executar de novo **acrescenta linhas** ao CSV; mova ou renomeie os CSVs antigos antes de reexecutar.

```
results/
├── etapa_parcial/                              4 CSVs (versões anteriores dos notebooks)
└── ic-parkinson/
    ├── sem_sobreposicao/                       32 CSVs  (janela 10 s, passo 10 s)
    ├── com_sobreposicao/                       21 CSVs  (janela 10 s, passo 5 s; nomes terminados em _intersection)
    └── matrizes_confusao/com_sobreposicao/     32 PNGs  (cm_*.png)
```

Total: 89 arquivos (57 CSVs de H&Y e baseline + 32 PNGs).

## `etapa_parcial/` — não são os resultados do artigo nem os finais da IC

| Arquivo | Janela | Linhas de dados |
|---|---|---|
| `resultado_baseline_filter_5s.csv` | 5 s, passo 5 s (sem sobreposição) | 270 |
| `resultado_baseline_filter_10s.csv` | 10 s, passo 10 s (sem sobreposição) | 306 |
| `resultado_baseline_filter_intersection_5s.csv` | 5 s, passo 2,5 s (50% de sobreposição) | 288 |
| `resultado_baseline_filter_intersection_10s.csv` | 10 s, passo 5 s (50% de sobreposição) | 324 |

- Vêm de **versões anteriores** dos notebooks `modelo_classification_filter*`: contêm só as estratégias `Manual` (142 características), `RFE` (60) e `Tsfresh_Select`, **sem PSO, sem SMOTE e sem H&Y**.
- O sufixo `_5s` / `_10s` foi **adicionado à mão** para indicar a janela; `intersection` indica 50% de sobreposição.
- Os notebooks finais, como estão hoje, **não necessariamente geram exatamente estes arquivos** (os nomes que eles gravam são `resultado_baseline_filter.csv` e `resultado_baseline_filter_intersection.csv`, sem sufixo de janela).
- Colunas: `Comparação; Janelamento; Config_Detalhada` (nos dois arquivos `intersection` a coluna se chama `Config_Detalhe`)`; Estratégia; Modelo_ML; N_Features; Acurácia; Precisão; Recall; F1-Score; N_amostras`. Os rótulos de `Comparação` variam de caixa e de grafia (`PARK vs CONTROL`, `PARK VS CONTROL`, `(PARK & ALS) vs CONTROL`...), fruto de várias versões.

## `ic-parkinson/` — experimentos H&Y

Colunas: `Comparação; Serie_Temporal; Janelamento; Config_Detalhada; Estratégia; Modelo_ML; N_Features; Features; Acurácia; Precisão; Recall; F1-Score; N_amostras`.

**Nome do arquivo:** `hy_resultado_hy_v2_exp<N>_<rfe|pso>_<serie>[_intersection].csv`

| Trecho | Significado |
|---|---|
| `exp1` | leve × moderado × severo |
| `exp2` | controle × leve |
| `exp3` | controle × leve × severo |
| `exp4` | controle × severo |
| `pso` | `Estratégia = PSO+SMOTE` (PSO binário sobre as características manuais) |
| `rfe` | **nome legado**: o conteúdo é `Estratégia = Manual+SMOTE`, não RFE |
| `<serie>` | `left_only`, `right_only`, `left_right` (sem assimetria) ou `left_right_assimetria` |
| `_intersection` | janelas com 50% de sobreposição (passo de 5 s) |

Produzidos pelo notebook `modelo_classification_filter_no_intersection.ipynb` (sem `_intersection`) e `modelo_classification_filter_intersection.ipynb` (com `_intersection`).

Para este conteúdo os rótulos nas colunas são `Janelamento = SEM_INTERSECÇÃO` / `COM_INTERSECÇÃO` e `Estratégia ∈ {Manual+SMOTE, PSO+SMOTE}`, com os 9 classificadores.

### Matrizes de confusão (`matrizes_confusao/com_sobreposicao/`)

- 32 PNGs `cm_manual_<experimento>_<serie>.png` (16) e `cm_pso_<experimento>_<serie>.png` (16).
- **Origem:** pasta "interscção" do Drive, indicando a configuração **com sobreposição de 50%** (segundo o nome da pasta; **os nomes dos arquivos não trazem o sufixo** `_intersection`).
- **As matrizes de confusão sem sobreposição não estão no repositório** (origem a confirmar).

## Origem a confirmar / inconsistências conhecidas

1. **11 CSVs sem par `_intersection`.** Existem na pasta `sem_sobreposicao/` mas não têm a versão com sobreposição correspondente:
   `hy_resultado_hy_v2_exp1_pso_left_right.csv`, `..._exp1_rfe_left_right.csv`, `..._exp2_pso_left_right.csv`, `..._exp2_rfe_left_right.csv`, `..._exp3_pso_left_right.csv`, `..._exp3_pso_right_only.csv`, `..._exp3_rfe_left_right.csv`, `..._exp4_pso_left_right.csv`, `..._exp4_pso_right_only.csv`, `..._exp4_rfe_left_right.csv` e `..._exp4_rfe_right_only.csv`. Não se sabe se a execução com sobreposição dessas séries não foi feita ou se os arquivos foram perdidos.
2. **Arquivos `resultado_hy_v2_exp*_int.csv` ausentes.** A célula 27 do `modelo_classification_filter_intersection.ipynb` grava `resultado_hy_v2_exp{1..4}_{rfe,pso}_int.csv` (versão anterior dos experimentos, sem o eixo de séries). Esses arquivos **não estão** em `results/`.
3. **Séries diferentes das do código atual.** O código atual executa apenas `left_only` e `left_right_assimetria` (as quatro séries estão comentadas em `'''`), mas há CSVs de `right_only` e `left_right` — produzidos por uma configuração anterior. Em `com_sobreposicao/` não há nenhum arquivo `left_right`.
4. **Possível execução duplicada.** `sem_sobreposicao/hy_resultado_hy_v2_exp3_rfe_left_right_assimetria.csv` tem cerca do **dobro do tamanho** dos equivalentes (≈ 29,7 KB contra ≈ 15 KB), possivelmente por execução duplicada em modo *append*. O arquivo **não foi alterado**.
5. **Resultados do artigo (CBIS'26).** O notebook do artigo grava `resultado_baseline_als_antigo.csv`, que **não está** em `results/`.
6. **Resultados binários finais da IC com PSO + SMOTE** (relatório final): não há CSV correspondente aqui, e os blocos de PSO binário PD × controle estão desativados nos notebooks (ver README principal).
