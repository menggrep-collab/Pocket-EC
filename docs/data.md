# Dataset guide

For the separate collection of 135 designed enzymes, see the [CSV](../datasets/designed-enzymes.csv) and [evidence guide](designed-enzymes.md).

Download [datasets.zip](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/datasets.zip) from the model release. The archive contains six UTF-8 CSV files. [The manifest](../datasets.json) gives row counts and SHA-256 checksums for individual tables.

## License and attribution

Pocket-EC's original dataset contributions are available under the [MIT License](../LICENSE). The source records retain their upstream terms. Keep the [third-party notices](../THIRD_PARTY_NOTICES.md) with the CSV files when sharing them.

## Training and validation

| Table | Supervised training | Validation | Excluded |
| --- | ---: | ---: | ---: |
| train30.csv | 217,985 | 10,423 | 25,328 |
| train100.csv | 222,987 | 10,580 | 25,492 |
| hit-ec-pocket-data.csv | 199,055 | 8,849 | 113 |

The split column identifies training, validation and excluded records. Keep the two reconstructed EC-Bench cohorts separate because proteins can occur in both. Excluded records preserve source membership. They may lack a usable pocket, fall outside the retained partitions or have no compatible supervised target.

## Evaluation

| Table | Model family | Source rows | Rows with eligible pockets |
| --- | --- | ---: | ---: |
| test_ec.csv | Train30 and Train100 | 468 | 440 |
| price-149.csv | Train30 and Train100 | 149 | 146 |
| new-28245.csv | HIT-EC Pocket | 16,343 | 16,343 |

New-28245 denotes the parent benchmark. The CSV contains its formal pocket evaluation subset. For EC-Bench, `pocket_available` is 1 for an eligible pocket and 0 otherwise. A partial annotation such as `3.2.1.-` provides evidence at the first three levels only. The number of evaluable rows can therefore depend on the EC level.

## Columns

| Field | Meaning |
| --- | --- |
| `id` | Record identifier within the source table |
| `seq` | Amino acid sequence |
| `ec_number` | Source annotations, including partial and multiple EC labels |
| `split` | Membership in the training cohort (train, validation or excluded) |
| `pocket_available` | Eligible pocket indicator for EC-Bench |
| `accession` | Source accession for HIT-EC Pocket |
| `pdb` | PDB identifier for HIT-EC Pocket, when available |
| `n` | Pocket residue count for HIT-EC Pocket |

Read the tables with a CSV parser to preserve quoted delimiters and keep identifiers as strings.

These are sequence and annotation tables. Coordinates are required separately for inference. The expanded training collection is outside the scope of this archive. There is no independent evaluation cohort for the expanded model.

```python
import csv
from pathlib import Path

with Path("data/train30.csv").open(newline="", encoding="utf-8") as stream:
    print(sum(row["split"] == "train" for row in csv.DictReader(stream)))
# 217985
```
