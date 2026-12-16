# Opportunity Engine: suporte a mais de um controle (`opportunity-engine-2controles`)

**Objetivo:** permitir mais de uma variável de controle (ex.: sinal de calendário + GQV de marca) no baseline, em vez de uma só (`trends_col`).
**Escopo:** 2 arquivos, 2 trechos. Nenhuma outra mudança. Com 1 controle, o resultado é idêntico ao do motor original.
**Patch aplicável:** `ALTERACOES_2CONTROLES.patch` (nesta pasta), `git apply` ou `patch -p1` a partir da raiz do motor.

## Como usar no config

```json
"column_mapping": {
  "generic_trends_file": {
    "date_col": "data",
    "trends_cols": ["sinal_calendario", "gqv_brand"]
  }
}
```

- `trends_cols` (lista) é novo. `trends_col` (texto, 1 controle) continua funcionando.
- O 1º controle da lista é renomeado para `Generic Searches` (mesmo nome do motor original); os demais viram `Generic <nome da coluna>`.
- O log passa a mostrar: `INFO: controles no baseline: ['Generic Searches', 'Generic gqv_brand']`.

## Alteração 1: `scripts/data_preprocessor.py` (função `load_and_prepare_data`, ~linhas 83–99)

Leitura do arquivo de controles: aceita uma lista de colunas.

**Antes (motor original):**
```python
trends_df.rename(columns={
    trends_map.get('date_col', 'Start Date'): 'Date',
    trends_map.get('trends_col', 'Ad Opportunities'): 'Generic Searches'
}, inplace=True)
trends_df['Date'] = robust_date_parsing(trends_df['Date'], date_format=date_formats.get('generic_trends_file'))
trends_df.dropna(subset=['Date'], inplace=True)
trends_df = trends_df[['Date', 'Generic Searches']].sort_values(by='Date').reset_index(drop=True)
```

**Depois:**
```python
# [2CONTROLES] aceita 'trends_cols' (lista) além de 'trends_col'.
# O 1º controle vira 'Generic Searches' (compatível com o motor original);
# os demais viram 'Generic <nome>'. Todos entram no baseline.
cols_ctrl = trends_map.get('trends_cols') or [trends_map.get('trends_col', 'Ad Opportunities')]
ren = {trends_map.get('date_col', 'Start Date'): 'Date'}
nomes_ctrl = []
for i, c in enumerate(cols_ctrl):
    novo = 'Generic Searches' if i == 0 else f'Generic {c}'
    ren[c] = novo; nomes_ctrl.append(novo)
trends_df.rename(columns=ren, inplace=True)
trends_df['Date'] = robust_date_parsing(trends_df['Date'], date_format=date_formats.get('generic_trends_file'))
trends_df.dropna(subset=['Date'], inplace=True)
trends_df = trends_df[['Date'] + nomes_ctrl].sort_values(by='Date').reset_index(drop=True)
print(f"   - INFO: controles no baseline: {nomes_ctrl}")
```

## Alteração 2: `scripts/analysis.py` (função `_train_response_model`, linha 330)

Baseline do modelo de projeção dos eventos: usa todos os controles, não só `Generic Searches`.

**Antes:**
```python
baseline_features = [col for col in model_data_featured.columns if 'day_' in col or col in ['is_weekend', 'is_payday_period', 'is_holiday', 'Generic Searches']]
```

**Depois:**
```python
baseline_features = [col for col in model_data_featured.columns if 'day_' in col or col in ['is_weekend', 'is_payday_period', 'is_holiday'] or col.startswith('Generic ')]  # [2CONTROLES] todos os controles
```

## O que NÃO precisou mudar (já aceitava vários controles)

- `scripts/elasticity_analysis.py` (curvas de saturação, ~linhas 177–198): o baseline usa `context_cols = [todas as colunas de trends_df exceto 'Date']`, então os novos controles entram automaticamente.
- `scripts/analysis.py`, `run_causal_impact_analysis` (modelo de cada evento, ~linha 216): a seleção de variáveis já pega toda coluna com `'generic'` no nome (`'generic' in col.lower()`).

## Observações para o programador

- O Streamlit (`streamlit_app.py`) não foi alterado: o setup dele grava `trends_col` padrão e sobrescreve `trends_cols`. Para usar 2 controles, rodar pela linha de comando (`rodar.sh`).
- Sem arquivo de controles (`generic_trends_file_path` vazio), os dois motores criam um `trends_df` vazio com `Date` em texto; o merge com datas em `analysis.py` (~linha 149) pode falhar. Contorno usado: uma coluna constante (`sem_controle = 1`), descartada pelo `VarianceThreshold` dos eventos e zerada pelo MinMax no baseline.
