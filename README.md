# vgrf-gait-classification

Classificação de doenças neurodegenerativas da marcha — doença de Parkinson (DP), esclerose lateral amiotrófica (ELA) e doença de Huntington (DH) — a partir de sinais de força de reação do solo vertical (VGRF) da base **GaitNDD** (PhysioNet), com extração de características (tsfresh e wavelet), seleção de características (manual, RFE, Tsfresh Select e PSO binário), SMOTE e validação *Leave-One-Group-Out* (LOGO-CV) com o paciente como grupo.

Este repositório reúne **dois trabalhos** que compartilham a base de dados e parte do pré-processamento:

| Trabalho | Pasta | Foco |
|---|---|---|
| (a) Artigo do CBIS'26 | [`articles/cbis26-ela/`](articles/cbis26-ela/) | ELA vs. controle; seleção manual, RFE e Tsfresh Select; janelas de 10 s |
| (b) Iniciação Científica (IC) | [`ic-parkinson/`](ic-parkinson/) | Parkinson e severidade (Hoehn & Yahr, H&Y); seleção manual e PSO binário com SMOTE; janelas de 10 s com e sem sobreposição |

**Autor:** Breno Yuri Chaves da Silva (PUC Goiás)

**Coautores do artigo CBIS'26 (a):** Ana Luísa de Bastos Chagas, Solange da Silva, Marcos Lajovic Carneiro, Fabrizzio Soares e Juliana Paula Felix

**Orientação da IC (b):** Solange da Silva (PUC Goiás)

> **Leia antes de reproduzir.** Os notebooks foram salvos **sem saídas** e estão no estado em que foram deixados após os experimentos: parte do código está desativada por comentários e blocos `'''`. As seções (a) e (b) abaixo dizem exatamente o que cada notebook executa hoje e o que precisa ser reativado para reproduzir outros resultados. Nenhum código foi alterado na preparação do repositório, exceto caminhos relativos (`../data`, `../results`, `../../ts`; no notebook do artigo, `../../data` e `../../results`), o comentário do `STEP_SIZE` (corrigido para `# = 5`), a troca de `!pip install` por um comentário, a correção dos rótulos de ELA × controle no notebook do artigo (campo `Comparação` e matriz de confusão binária), a remoção das saídas das células e a remoção dos metadados `widgets`, `colab` e `executionInfo` (Colab) dos notebooks.

---

## 1. Base de dados: GaitNDD

- **Nome:** *Gait in Neurodegenerative Disease Database* — identificador `gaitndd`, versão 1.0.0
- **Link:** <https://physionet.org/content/gaitndd/1.0.0/>
- **Licença:** [Open Data Commons Attribution License v1.0 (ODC-By 1.0)](https://physionet.org/content/gaitndd/view-license/1.0.0/) — os dados **não** são redistribuídos aqui; é preciso baixá-los e citar a fonte.
- **Conteúdo:** 64 sujeitos — 13 ELA, 16 controles, 20 DH e 15 DP. Para cada um: sinal VGRF dos pés esquerdo (`.let`) e direito (`.rit`) em formato WFDB (cabeçalho `.hea`, 300 Hz), uma série de intervalos de passada (`.ts`) e metadados em `subject-description.txt` (grupo, escala H&Y etc.).
- **Citação pedida pela página da base** (verificada em <https://physionet.org/content/gaitndd/1.0.0/>):
  - Hausdorff JM, Lertratanakul A, Cudkowicz ME, Peterson AL, Kaliton D, Goldberger AL. Dynamic markers of altered gait rhythm in amyotrophic lateral sclerosis. J Applied Physiology; 88:2045-2053, 2000.
  - Citação padrão do PhysioNet (APA): Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T. (2026). PhysioNet as a global platform for biomedical research. Nature Health. https://doi.org/10.1038/s44360-026-00096-z

### Como baixar

```bash
pip install -r requirements.txt        # Python 3.12.5
python scripts/download_data.py        # cria ./data (sinais WFDB + subject-description.txt) e ./ts (arquivos .ts)
```

O script usa `wfdb.dl_database('gaitndd', ...)` para os registros e `wfdb.dl_files` para o `subject-description.txt` e os `.ts` (o primeiro não baixa esses dois). Opções: `--skip-ts` (só os sinais VGRF), `--overwrite`. Alternativa sem Python: `wget -r -N -c -np https://physionet.org/files/gaitndd/1.0.0/` e mover `*.hea`, `*.let`, `*.rit` e `subject-description.txt` para `data/` e os `*.ts` para `ts/`.

Os arquivos `.ts` só são usados pelos notebooks `df_ts` e `graficos_ts` (exploratórios); os experimentos de classificação usam apenas `data/`.

---

## 2. Visão geral do pipeline

Comum aos dois trabalhos (detalhes e diferenças em cada seção):

1. **Leitura** dos registros WFDB (esquerdo e direito, 300 Hz).
2. **Descarte dos 20 s iniciais** de cada sinal (`cortar_20s`).
3. **Janelamento** de 10 s: **sem sobreposição** (passo de 10 s) ou **com 50% de sobreposição** (passo de 5 s). Os resultados da etapa parcial também incluem janelas de 5 s.
4. **Pré-processamento** (na IC; desativado no artigo): filtro de mediana móvel e normalização para [0, 3,5].
5. **Extração de características:** tsfresh (`ComprehensiveFCParameters`) por janela, nos pés esquerdo e direito; nos notebooks da IC há também características *wavelet* (Haar) e de complexidade.
6. **Assimetria bilateral:** diferença esquerdo − direito para cada característica (colunas `assimetria__*`).
7. **Seleção de características:** manual (lista de métricas do tsfresh), RFE, Tsfresh Select (`select_features`) ou **PSO binário** com validação interna aninhada (conforme o notebook; ver abaixo).
8. **SMOTE apenas no treino** de cada *fold* (nos experimentos H&Y).
9. **Validação:** LOGO-CV com o **paciente como grupo** (nenhuma janela de um paciente aparece no treino e no teste ao mesmo tempo; há `assert` de verificação de vazamento).
10. **Classificadores:** RandomForest, SVM, KNN, MLP, SGD, DecisionTree, ExtraTrees, XGBoost e LightGBM. **Métrica principal: F1 macro** (também são gravadas acurácia, precisão e *recall* macro).

---

## 3. Trabalho (a) — Artigo CBIS'26 (ELA)

**Notebook:** [`articles/cbis26-ela/cbis26_ela_classificacao.ipynb`](articles/cbis26-ela/cbis26_ela_classificacao.ipynb)

**O que o código executa hoje**
- Pacientes: ELA + controle (`all_files = als + control`), rótulo binário (controle = 0, ELA = 1).
- Janelas de 10 s **sem sobreposição** (`WINDOW_SIZE = 10`, `STEP_SIZE = 10`), após descartar 20 s. O filtro de mediana e a normalização estão desativados (`aplicar_preprocessamento` comentado na célula 9): o sinal usado é o bruto.
- Características: tsfresh `ComprehensiveFCParameters`.
- Estratégias de seleção ativas no laço LOGO-CV: **Manual**, **RFE** (RandomForest, `n_features_to_select=60`, `step=0.1`) e **Tsfresh Select** (`select_features`, `fdr_level=0.001`).
- Os 9 classificadores listados acima.
- Trechos antigos permanecem comentados (por exemplo `EfficientFCParameters`, uma chamada alternativa de `select_features` sobre todo o conjunto e o `StratifiedGroupKFold`); eles documentam a comparação feita no artigo e foram mantidos.
- Rótulos de saída: o campo `Comparação` gravado no CSV é `'ALS VS CONTROL'` (célula 17, linha 188) e a matriz de confusão usa `classes = [0, 1]` e `nome_classes = ['CONTROL (0)', 'ALS (1)']` (linhas 209–212; a variante de 4 classes ficou comentada). Até a preparação do repositório esses rótulos estavam no estado de 4 classes (`'ALS VS CONTROL VS PARK VS HUNT'`, com a classe 1 nomeada "PARK"); a correção muda só os rótulos, não os valores calculados.
- O bloco de assimetria bilateral (célula 17, início) está em `'''`: **no artigo não são calculadas características de assimetria**.

**Cenários do artigo.** O artigo trata cinco cenários — ELA × controle, ELA × DP, ELA × DH, ELA × (DP+DH) e ELA × (CO+DP+DH) —, mas o notebook como está salvo executa **somente ELA × controle**. Para os demais é preciso editar (sem que isso tenha sido feito aqui), nas células abaixo (numeração de células a partir de 0):

| O que mudar | Onde | Hoje |
|---|---|---|
| Quais pacientes entram | célula 9, `all_files` (linha 6 da célula) | `all_files = als + control`. Para ELA × DP: `als + park`; ELA × DH: `als + hunt`; ELA × (DP+DH): `als + park + hunt`; ELA × (CO+DP+DH): `als + park + hunt + control` |
| Rótulos | célula 9, laço `for hea_file in all_files` (linhas 14–17); bloco 4 classes em `'''` (linhas 18–25) | `control → 0`, qualquer outro → 1. Nos cenários sem controle, "qualquer outro → 1" marcaria ELA e o outro grupo com o mesmo rótulo; é preciso rotular ELA e os demais grupos de forma distinta (por exemplo ELA = 1 e DP/DH/controle = 0) |
| Mapeamento paciente → rótulo | célula 9, `df_stacked['target'] = ...map(y_dict)` (linha 58); célula 13, `y_target` (linhas 40–42) | usa `y_dict`; nada a mudar se `y_dict` estiver correto |
| Nome do cenário gravado | célula 17, `'Comparação'` (linha 188) | `'ALS VS CONTROL'`; troque pelo nome do cenário |
| Matriz de confusão | célula 17, `classes` e `nome_classes` (linhas 209–212) | binária (`CONTROL (0)`, `ALS (1)`); ajuste os nomes conforme o cenário (a variante de 4 classes está comentada) |
| Arquivo de saída | célula 17, `arquivo` (linha 162) | `../../results/resultado_baseline_als_antigo.csv`, comum a todos os cenários |

A coluna `Comparação` e o arquivo de saída são compartilhados entre cenários; mude ambos para não misturar resultados (e lembre que a gravação é em *append*).

**Resultados:** gerados ao executar o notebook `cbis26_ela_classificacao.ipynb`. Ele grava (modo *append*, separador `;`) o arquivo `../../results/resultado_baseline_als_antigo.csv`. **Esse arquivo não está em `results/`** e o artigo não tem CSV neste repositório; por isso nenhum número do artigo é citado aqui. A origem do arquivo usado no artigo está a confirmar.

**Citação**

> SILVA, B. Y. C.; CHAGAS, A. L. B.; SILVA, S.; CARNEIRO, M. L.; SOARES, F.; FELIX, J. P. Análise automática de sinais brutos de marcha no diagnóstico de esclerose lateral amiotrófica. *Journal of Health Informatics*, v. 18, n. Especial, 2026. DOI: [10.59681/2175-4411.v18.iEspecial.2026.1862](https://doi.org/10.59681/2175-4411.v18.iEspecial.2026.1862)

Publicado em 26/11/2026, na edição especial do XXI Congresso Brasileiro de Informática em Saúde (CBIS 2026). O artigo está em acesso aberto (CC BY 4.0, copyright dos autores) e o PDF **não** é redistribuído aqui: use o link do DOI.

---

## 4. Trabalho (b) — Iniciação Científica (Parkinson)

**Notebooks** (em [`ic-parkinson/`](ic-parkinson/)):

| Notebook | Janela | Observação |
|---|---|---|
| `modelo_classification_filter_no_intersection.ipynb` | 10 s, passo 10 s (sem sobreposição) | |
| `modelo_classification_filter_intersection.ipynb` | 10 s, passo 5 s (50% de sobreposição) | |

Os dois são independentes entre si e têm a mesma estrutura (corte de 20 s → janelamento → filtro de mediana → tsfresh e wavelet → experimentos).

### O que cada notebook executa hoje (análise do código ativo)

| Etapa | `no_intersection` | `intersection` |
|---|---|---|
| **Experimentos H&Y** — Manual + SMOTE e PSO + SMOTE, LOGO-CV, 9 classificadores, séries `left_only` e `left_right_assimetria` | **Ativo** (célula 22) | **Ativo** (célula 29; a célula 27 é uma versão anterior, sem o eixo de séries, e também está ativa) |
| **Baseline PD vs. controle com RFE** (150 características wavelet, `step=0.1`) | **Ativo** (célula 24) — somente RFE | **Desativado** (célula 21, laço inteiro em `'''`) |
| **Baseline com Manual e Tsfresh Select** | Desativado em comentários e `'''` dentro da célula 24 | Desativado (célula 21) |
| **PSO binário PD vs. controle (aninhado)** | **Desativado** — bloco `'''` na célula 26 | **Desativado** — bloco `'''` na célula 23 |

Os experimentos H&Y comparam: (1) leve × moderado × severo; (2) controle × leve; (3) controle × leve × severo; (4) controle × severo (grupos de H&Y: leve = 1,5–2,0, moderado = 2,5–3,0, severo = 3,5–4,0; no experimento 2 o grupo "leve" inclui 2,5). A **Estratégia** `Manual+SMOTE` usa as 27 métricas da lista `COLUNAS_MANUAL` do tsfresh (por pé; 81 colunas quando se acrescenta a assimetria); `PSO+SMOTE` aplica o PSO binário (30 partículas, 100 iterações, validação interna `GroupKFold(5)`) sobre essas características.

> **Nomes de arquivo enganosos.** Nos notebooks, o arquivo da estratégia manual é chamado `arquivo_rfe` (`..._rfe_...`), mas o conteúdo é `Manual+SMOTE`, não RFE. Ver `results/README.md`.

### Reproduzir os resultados binários com PSO + SMOTE (relatório final)

Os resultados binários (por exemplo, DP × controle) com **PSO + SMOTE** do relatório final **não são gerados pelo estado atual dos notebooks**. Exigem reativar blocos hoje comentados, e o código não foi alterado nesta preparação:
- `no_intersection`: bloco `'''` da **célula 26** (PSO binário aninhado, PD vs. controle).
- `intersection`: bloco `'''` da **célula 23** (idem).
- Rótulos binários: nas duas, a **célula 11** mantém em `'''` os dois blocos que preenchem `y_dict` (binário controle = 0 / resto = 1, e multiclasse) e a linha `df_stacked['target'] = ...map(y_dict)` está comentada. Pela análise estática, o rótulo `target` do cenário binário depende desses trechos; confira isso antes de executar. A **célula 24** do `no_intersection` (RFE) usa `df_wavelet['target']`.
- `intersection` (baseline Manual/RFE/Tsfresh Select): laço em `'''` na **célula 21**.

Não foi possível confirmar, sem executar, se apenas esses trechos bastam.

### Como executar

1. `pip install -r requirements.txt` e `python scripts/download_data.py`.
2. Abra o notebook **a partir da sua própria pasta** (os caminhos são relativos: `../data`, `../results`); rode as células na ordem. As células de PSO e LOGO-CV com `n_jobs=-1` são **muito longas** (horas); a extração do tsfresh é cara.
3. Ordem sugerida: `no_intersection` e depois `intersection` (independentes).
4. Os notebooks gravam em **modo *append*** nos CSVs de saída (`mode='a'` se o arquivo existe). Reexecutar **acrescenta linhas** ao CSV existente; mova ou renomeie os CSVs antigos antes de reexecutar. Isso explica, por exemplo, arquivos com o dobro do tamanho (ver `results/README.md`).
5. Saídas gravadas em `../results/` (a partir de `ic-parkinson/`): `resultado_hy_v2_exp{1..4}_{rfe,pso}[_int].csv` (célula 27 do `intersection`), `hy_resultado_hy_v2_exp*_<serie>[_intersection].csv`, `cm_{manual,pso}_<experimento>_<serie>.png` (matrizes de confusão), `resultado_baseline_filter.csv` (RFE, `no_intersection`) e `resultado_baseline_filter_intersection.csv` (baseline do `intersection`, hoje desativado), além de `resultado_baseline_pso_{no_,}intersection.csv` (blocos PSO desativados).

**Resultados:** gerados ao executar o notebook `modelo_classification_filter_no_intersection.ipynb` (arquivos sem `_intersection`) e `modelo_classification_filter_intersection.ipynb` (arquivos com `_intersection`). Os CSVs já presentes estão em [`results/ic-parkinson/`](results/ic-parkinson/); descrição completa e origens a confirmar em [`results/README.md`](results/README.md).

**Citação**

> SILVA, B. Y. C. Machine learning para auxiliar no diagnóstico de Parkinson a partir de dados de marcha. Relatório final de Iniciação Científica (orientadora: Solange da Silva) — Pontifícia Universidade Católica de Goiás, 2026.

O relatório faz parte do projeto de pesquisa *Aprendizado de máquina aplicado à saúde diagnóstica: um estudo focado em doenças neurodegenerativas* e não é redistribuído aqui.

---

## 5. Resultados presentes em `results/`

Todos os valores abaixo foram **lidos diretamente dos CSVs**: F1 **macro** em LOGO-CV (paciente como grupo), sempre o **maior valor encontrado entre todas as séries, estratégias e classificadores** daquela linha. É uma seleção do melhor entre muitas configurações avaliadas nos mesmos dados, portanto **otimista** (ver Limitações). Janela: 10 s.

### 5.1 IC — experimentos H&Y (`results/ic-parkinson/`)

**Sem sobreposição (passo 10 s)**

| Comparação | Estratégia | F1 macro | Série | Classificador | N° caract. |
|---|---|---|---|---|---|
| leve × moderado × severo | Manual + SMOTE | 0,5290 | left_only | SVM | 27 |
| leve × moderado × severo | PSO + SMOTE | 0,5019 | left_right | SGD | 11 |
| controle × leve | Manual + SMOTE | 0,6212 | left_right_assimetria | SGD | 81 |
| controle × leve | PSO + SMOTE | 0,6280 | right_only | DecisionTree | 5 |
| controle × leve × severo | Manual + SMOTE | 0,4818 | right_only | XGBoost | 27 |
| controle × leve × severo | PSO + SMOTE | 0,5191 | right_only | SGD | 6 |
| controle × severo | Manual + SMOTE | 0,6618 | right_only | XGBoost | 27 |
| controle × severo | PSO + SMOTE | 0,7534 | right_only | MLP | 4 |

**Com 50% de sobreposição (passo 5 s)**

| Comparação | Estratégia | F1 macro | Série | Classificador | N° caract. |
|---|---|---|---|---|---|
| leve × moderado × severo | Manual + SMOTE | 0,5379 | left_only | SVM | 27 |
| leve × moderado × severo | PSO + SMOTE | 0,4007 | left_right_assimetria | KNN | 13 |
| controle × leve | Manual + SMOTE | 0,6006 | right_only | XGBoost | 27 |
| controle × leve | PSO + SMOTE | 0,6551 | right_only | SGD | 5 |
| controle × leve × severo | Manual + SMOTE | 0,4911 | right_only | XGBoost | 27 |
| controle × leve × severo | PSO + SMOTE | 0,3683 | left_right_assimetria | DecisionTree | 13 |
| controle × severo | Manual + SMOTE | 0,6157 | left_right_assimetria | MLP | 81 |
| controle × severo | PSO + SMOTE | 0,6297 | left_right_assimetria | XGBoost | 14 |

### 5.2 Etapa parcial (`results/etapa_parcial/`)

São resultados de **versões anteriores** dos notebooks: apenas as estratégias **Manual (142 características)**, **RFE (60)** e **Tsfresh Select**, **sem PSO, sem SMOTE e sem H&Y**. **Não são os resultados do artigo nem os finais da IC.** O sufixo `_5s` / `_10s` (adicionado à mão) indica o tamanho da janela; `intersection` indica 50% de sobreposição. Melhor F1 macro por arquivo:

| Arquivo | Janela | ELA × controle | DH × controle | DP × controle |
|---|---|---|---|---|
| `resultado_baseline_filter_5s.csv` | 5 s, passo 5 s | 0,9218 (RFE, LightGBM, 60 car.) | 0,7925 (RFE, SVM, 60) | 0,6521 (Manual, SGD, 142) |
| `resultado_baseline_filter_10s.csv` | 10 s, passo 10 s | 0,9374 (RFE, SVM, 60) | 0,8146 (Tsfresh Select, SGD, 568) | 0,7023 (Manual, XGBoost, 142) |
| `resultado_baseline_filter_intersection_5s.csv` | 5 s, passo 2,5 s | 0,9250 (RFE, SVM, 60) | 0,7952 (RFE, MLP, 60) | 0,6714 (Manual, ExtraTree, 142) |
| `resultado_baseline_filter_intersection_10s.csv` | 10 s, passo 5 s | 0,8828 (RFE, SVM, 60) | 0,8067 (RFE, SVM, 60) | 0,7409 (Manual, DecisionTree, 142) |

---

## 6. Estrutura de pastas

```
.
├── articles/cbis26-ela/        código do artigo CBIS'26 (ELA; Manual, RFE, Tsfresh Select)
├── ic-parkinson/               código da IC (H&Y, PSO binário, SMOTE; com e sem sobreposição)
├── notebooks/exploratory/      exploração: df_ts, graficos, graficos_ts
├── archive/                    baselines antigos e exploratórios que só alimentavam o baseline
├── results/                    CSVs e figuras (ver results/README.md)
│   ├── etapa_parcial/
│   └── ic-parkinson/{sem_sobreposicao, com_sobreposicao, matrizes_confusao/com_sobreposicao}
├── scripts/download_data.py    download da GaitNDD
├── data/                       (não versionado) sinais WFDB
├── ts/                         (não versionado) séries .ts
├── requirements.txt, LICENSE, README.md
```

`archive/` contém `modelo_classification` e `modelo_classification_filter` (baselines com regressão logística) e `df_als`, `df_control`, `df_hunt`, `df_park` (geravam os CSVs de características lidos por `modelo_classification`). Seus caminhos relativos (`../data`, `../results`) valem para essa pasta.

---

## 7. Limitações

- **Amostra pequena:** 64 sujeitos (15 com DP); os grupos de H&Y são ainda menores. Estimativas de F1 têm alta variância entre pacientes.
- **Seleção otimista:** os valores citados são o máximo sobre várias séries, estratégias e classificadores, avaliados com o mesmo LOGO-CV; não há conjunto de teste externo nem correção para múltiplas comparações. O PSO usa validação interna aninhada, mas a escolha final entre configurações não.
- **Janelas não são independentes:** várias janelas por paciente (e janelas sobrepostas, no caso de 50%); a validação por paciente evita vazamento direto, mas as métricas são por janela.
- **Base única, coleta de 2000:** sem validação externa; diferenças de idade, velocidade e protocolo não foram controladas.
- **Reprodutibilidade parcial:** blocos desativados, arquivos CSV gravados em *append*, nomes de arquivos legados (`rfe` = Manual) e matrizes de confusão **sem sobreposição ausentes** do repositório. Os resultados do artigo e os resultados binários finais da IC não estão aqui.
- **Custo computacional:** PSO + LOGO-CV e tsfresh exigem várias horas.
- Os notebooks foram salvos sem saídas; figuras e tabelas só aparecem ao executá-los.

## 8. Ambiente

Python 3.12.5. Dependências com versões fixadas em [`requirements.txt`](requirements.txt).
