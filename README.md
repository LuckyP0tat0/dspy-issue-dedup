# Поиск дубликатов GitHub Issues

## Датасеты

Исходные архивы и распакованные данные хранятся в `datasets/raw/<название>/`. Файлы, сформированные нашим пайплайном, будут сохраняться в `datasets/processed/`.

```text
datasets/
├── raw/
│   ├── gitbugs/
│   │   ├── gitbugs-main.zip
│   │   └── gitbugs-main/
│   └── tosem_dbrd/
│       ├── TOSEM-DBRD-Dataset.zip
│       └── TOSEM-DBRD-Dataset/
└── processed/
```

### GitBugs

- Источник: [github.com/av9ash/gitbugs](https://github.com/av9ash/gitbugs)
- [Скачать ZIP](https://codeload.github.com/av9ash/gitbugs/zip/refs/heads/main)
- Размер архива: **40,28 МиБ**.
- Расположение: `datasets/raw/gitbugs/`.
- Статус: **скачан и распакован**.

```bash
curl -L "https://codeload.github.com/av9ash/gitbugs/zip/refs/heads/main" \
  -o datasets/raw/gitbugs/gitbugs-main.zip
python -m zipfile -e datasets/raw/gitbugs/gitbugs-main.zip datasets/raw/gitbugs/
```

### TOSEM-DBRD

- Источник: [github.com/soarsmu/TOSEM-DBRD](https://github.com/soarsmu/TOSEM-DBRD)
- [Скачать архив](https://smu-my.sharepoint.com/personal/tingzhang_2019_phdcs_smu_edu_sg/Documents/Research-Open-Source/TOSEM-DBRD-Dataset.zip?download=1)
- Размер архива: **1,26 ГиБ**.
- Расположение: `datasets/raw/tosem_dbrd/`.
- Статус: **скачан и распакован**; целостность ZIP проверена. При повторном скачивании может потребоваться авторизация Microsoft.

После скачивания распаковать можно командой:

```bash
python -m zipfile -e datasets/raw/tosem_dbrd/TOSEM-DBRD-Dataset.zip datasets/raw/tosem_dbrd/
```


## Пайплайн

Предобработка формирует `documents.jsonl`, `archive.jsonl` и сбалансированные `train/val/test` для обоих источников. В каждом split по 50% дубликатов; кандидаты ограничены документами, созданными раньше запроса. IDF для BM25 вычисляется только по archive.

```bash
python src/preprocess.py
python src/retrieval.py --retriever bm25
```

Результаты сохраняются в `datasets/processed/<source>/`:

- `train_cand.jsonl`, `val_cand.jsonl`, `test_cand.jsonl` — топ-10 кандидатов и Non-LLM baseline;
- `metrics.json` — Recall@10, MRR@10, Hit@3, MRR@3, Abstention Accuracy и FPR;
- `test_errors.jsonl` — примеры ошибок retrieval и порога;
- `stats.json` — статистика до и после очистки.

Анализ с визуализациями: `notebooks/01_data_analysis.ipynb`.

```bash
python -m jupyter nbconvert --execute --inplace notebooks/01_data_analysis.ipynb
```


## Результаты BM25

Оценка выполнена на 200 позитивных и 200 негативных test-примерах для каждого источника. Порог выбран только по validation.

| Источник | Recall@10 | MRR@10 | Hit@3 | Abstention | FPR | Hit@3 без отказа |
|---|---:|---:|---:|---:|---:|---:|
| GitBugs VS Code | 0,205 | 0,134 | 0,000 | 1,000 | 0,000 | 0,165 |
| TOSEM VS Code | 0,155 | 0,095 | 0,000 | 0,995 | 0,005 | 0,120 |

`Hit@3`, `Abstention` и `FPR` относятся к baseline с выбранным порогом. Последний столбец показывает отдельный вариант «всегда вернуть топ-3». При текущей весовой метрике `0,6 × Hit@3 + 0,4 × Abstention` на слабом BM25 выбирается почти полный отказ от предсказаний; поэтому retrieval Recall@10 является основным результатом для следующих этапов.

Для повторного расчёта baseline без повторного поиска:

```bash
python src/retrieval.py --reuse-candidates
```
