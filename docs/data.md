# Dataset guide

Download [datasets.zip](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/datasets.zip) from the model release. The archive contains six UTF-8 CSV files. [The manifest](../datasets.json) gives row counts and SHA-256 checksums for individual tables.

## Training and validation

| Table | Supervised training | Validation | Excluded |
| --- | ---: | ---: | ---: |
| train30.csv | 217,985 | 10,423 | 25,328 |
| train100.csv | 222,987 | 10,580 | 25,492 |
| hit-ec-pocket-data.csv | 199,055 | 8,849 | 113 |

Use the `split` field to select `train`, `validation` or `excluded`. The two EC-Bench tables reflect the reconstructed cohorts used by Pocket-EC. Keep them separate because proteins can occur in both. Excluded rows preserve source membership for audit. These rows either lack a usable pocket, fall outside the retained partitions or have no compatible supervised target. A row excluded from supervised learning may still have a usable structure.

## Evaluation

| Table | Model family | Source rows | Rows with eligible pockets |
| --- | --- | ---: | ---: |
| test_ec.csv | Train30 and Train100 | 468 | 440 |
| price-149.csv | Train30 and Train100 | 149 | 146 |
| new-28245.csv | HIT-EC Pocket | 16,343 | 16,343 |

New-28245 denotes the parent benchmark. The CSV contains its formal pocket evaluation subset. For EC-Bench, `pocket_available` is 1 for an eligible pocket and 0 otherwise. A partial annotation such as `3.2.1.-` provides evidence at the first three levels only. The number of evaluable rows can therefore depend on the EC level.

## Columns

- `id` identifies a record within its source. Preserve the original string.
- `seq` contains the amino acid sequence. `ec_number` preserves source annotations, including partial and multiple labels. Read with a CSV parser to retain quoted delimiters.
- HIT-EC Pocket also supplies `accession`, `pdb` and `n` (pocket residue count).

These are sequence and annotation tables. Coordinates are required separately for inference. The expanded training collection is outside the scope of this archive. There is no independent evaluation cohort for the expanded model.

```python
import csv
from pathlib import Path

with Path("data/train30.csv").open(newline="", encoding="utf-8") as stream:
    print(sum(row["split"] == "train" for row in csv.DictReader(stream)))
# 217985
```
