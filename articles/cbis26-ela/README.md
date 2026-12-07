# Artigo CBIS'26 — ELA vs. controle

Código do artigo apresentado no XXI Congresso Brasileiro de Informática em Saúde (CBIS 2026) e publicado no *Journal of Health Informatics*.

**Citação**

> SILVA, B. Y. C.; CHAGAS, A. L. B.; SILVA, S.; CARNEIRO, M. L.; SOARES, F.; FELIX, J. P. Análise automática de sinais brutos de marcha no diagnóstico de esclerose lateral amiotrófica. *Journal of Health Informatics*, v. 18, n. Especial, 2026. DOI: [10.59681/2175-4411.v18.iEspecial.2026.1862](https://doi.org/10.59681/2175-4411.v18.iEspecial.2026.1862)

O artigo está em acesso aberto (CC BY 4.0, copyright dos autores) e o PDF **não** é redistribuído aqui: use o link do DOI.

## Conteúdo

| Arquivo | O que é |
|---|---|
| `cbis26_ela_classificacao.ipynb` | Classificação ELA × controle: janelas de 10 s sem sobreposição, tsfresh (`ComprehensiveFCParameters`), seleção Manual, RFE e Tsfresh Select, LOGO-CV com o paciente como grupo e 9 classificadores |

O que o notebook executa hoje, o que está desativado e o que mudar para os outros cenários do artigo está na seção 3 do [README principal](../../README.md).

## Antes de executar

- Baixe os dados a partir da raiz do repositório: `pip install -r requirements.txt` e `python scripts/download_data.py` (cria `data/` na raiz).
- Abra o notebook **a partir desta pasta**: ele lê de `../../data` (`DATA_PATH`, célula 0) e grava em `../../results/resultado_baseline_als_antigo.csv` (célula 17), ou seja, `data/` e `results/` da raiz.
- A gravação do CSV é em modo *append*: reexecutar acrescenta linhas ao arquivo existente.

## Resultados

O CSV gerado pelo notebook (`resultado_baseline_als_antigo.csv`) **não está** no repositório, e a origem dos números do artigo está a confirmar. Os resultados em `results/etapa_parcial/` vêm de versões anteriores dos notebooks e **não são** os do artigo.
