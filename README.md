# Pocket-EC

[![License: MIT](https://img.shields.io/badge/License-MIT-147D73.svg)](LICENSE)

Predict **Enzyme Commission (EC) numbers** from the three-dimensional structure of a protein pocket. Pocket-EC scores every complete EC path in a model's vocabulary and returns ranked predictions and calibrated multi-label calls.

![Pocket-EC inference workflow](docs/overview.svg)

[Quick start](#quick-start) · [Model downloads](#choose-a-model) · [Scaling](#model-scaling) · [Your own structure](#predict-from-your-own-structure) · [Residue attention](#optional-residue-attention) · [Datasets](docs/data.md) · [Checksums](SHA256SUMS) · [License](#license) · [Contact](#contact)

## Choose a model

### Main paper and expanded models

The [250M + 100M release](https://github.com/menggrep-collab/Pocket-EC/releases/tag/models-250m-100m) contains the three main paper checkpoints and the expanded model. Each file includes its EC vocabulary and validation-calibrated threshold.

| Checkpoint | Intended use | Complete EC paths | Threshold |
| --- | --- | ---: | ---: |
| [train30.pt](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/train30.pt) | Paper main results · EC-Bench Train30 | 4,012 | 0.30 |
| [train100.pt](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/train100.pt) | Paper main results · EC-Bench Train100 | 4,395 | 0.35 |
| [hit-ec-pocket.pt](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/hit-ec-pocket.pt) | Paper main results · HIT-EC Pocket | 3,394 | 0.40 |
| [expanded.pt](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/expanded.pt) | Expanded data · broad EC coverage | 5,608 | 0.36 |

**Paper models.** Use the corresponding checkpoint for each reported benchmark. Each contains 349,533,632 parameters. The release provides one validation-selected model for each training cohort.

**Expanded model.** This checkpoint uses the latest data available for the December 20, 2026 export. It contains 349,563,328 parameters. Pocket pretraining used 247,960 distinct unlabeled graphs, including 9,524 validation-side graphs. Supervised learning used labels from 238,136 training proteins. We used internal validation to select the checkpoint and calibrate the prediction threshold. No independent test set was held out for this model.

### Model scaling

The [scaling release](https://github.com/menggrep-collab/Pocket-EC/releases/tag/models-scaling) adds nine smaller checkpoints. Each column compares the four model sizes on the same training cohort. We provide the validation winner from the seed 42 run for each size and cohort.

Each link downloads one checkpoint. The number shown is its validation-calibrated multi-label threshold. The first size covers the encoders and input projections. The second covers the fusion decoder and prediction head. Parameter counts are exact.

| Encoders + decoder | Parameters | Train30 | Train100 | HIT-EC Pocket |
| --- | ---: | ---: | ---: | ---: |
| 50M + 50M | 100,011,984 | [0.33](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-scaling/train30-50m-50m.pt) | [0.26](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-scaling/train100-50m-50m.pt) | [0.29](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-scaling/hit-ec-pocket-50m-50m.pt) |
| 50M + 100M | 150,011,984 | [0.29](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-scaling/train30-50m-100m.pt) | [0.34](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-scaling/train100-50m-100m.pt) | [0.40](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-scaling/hit-ec-pocket-50m-100m.pt) |
| 100M + 100M | 200,000,000 | [0.29](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-scaling/train30-100m-100m.pt) | [0.28](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-scaling/train100-100m-100m.pt) | [0.34](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-scaling/hit-ec-pocket-100m-100m.pt) |
| 250M + 100M | 349,533,632 | [0.30](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/train30.pt) | [0.35](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/train100.pt) | [0.40](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/hit-ec-pocket.pt) |

Use **Pocket-EC 1.2.0 or later** for the smaller checkpoints. After the [installation steps](#quick-start), choose any file from the table. The loader selects the architecture automatically. The following example runs Train100 at 50M + 50M with residue attention.

```bash
gh release download models-scaling -p train100-50m-50m.pt -D weights
grep ' train100-50m-50m.pt$' SHA256SUMS | (cd weights && sha256sum -c -)
python -m pocket_ec weights/train100-50m-50m.pt examples/pocket.npz --attention --device cpu
```

## Quick start

Use Python 3.9 or newer with a compatible PyTorch 2.8 installation. The example runs on CPU. For GPU inference, use a CUDA installation with BF16 support. See [requirements.txt](requirements.txt) for dependencies.

```bash
git clone https://github.com/menggrep-collab/Pocket-EC.git
cd Pocket-EC
python -m venv .venv
source .venv/bin/activate
python -m pip install .
mkdir -p weights
gh release download models-250m-100m -p train100.pt -p LICENSE -p THIRD_PARTY_NOTICES.md -D weights
grep ' train100.pt$' SHA256SUMS | (cd weights && sha256sum -c -)
python -m pocket_ec weights/train100.pt examples/pocket.npz --device cpu
```

The download command uses the GitHub CLI. You can also save any checkpoint from the release page into `weights/`. The 250M + 100M files are about 1.4 GB each. The smaller files range from 400 to 800 MB. The sample pocket comes from LbBgl3 ([PMID 42646301](https://pubmed.ncbi.nlm.nih.gov/42646301/)). The example is a smoke test. Its expected result is shown below with the output shortened.

```json
{"model":"train100","threshold":0.35,"top1":"3.2.1.21","selected":["3.2.1.21"]}
```

## Predict from your own structure

### Detect the pocket from a full PDB or mmCIF chain

Use [Pythia-Pocket](https://github.com/Wublab/Pythia/tree/400d89ff0bb1b66ec5906ba4843d17fe68ff2d44/pythia-pocket) to score residues, then run Pocket-EC on the extracted pocket. From the Pocket-EC directory, install the optional dependencies and obtain the upstream code and `model-fl-b.pt` weights once.

```bash
python -m pip install '.[pythia]'
git clone https://github.com/Wublab/Pythia.git ../Pythia
git -C ../Pythia checkout 400d89ff0bb1b66ec5906ba4843d17fe68ff2d44
export PYTHIA_DIR=../Pythia/pythia-pocket
```

Try the PDB included with Pythia or substitute your own file and chain ID.

```bash
python -m pocket_ec.prepare "$PYTHIA_DIR/aes72_af3.pdb" --chain A \
  --pythia-dir "$PYTHIA_DIR" --output pocket.npz
python -m pocket_ec weights/train100.pt pocket.npz --attention > predictions.jsonl
```

The converter uses the first structural model and one author chain. It verifies the upstream files, scores standard residues with complete backbone coordinates on CPU in FP32 and retains all residues with probability **≥ 0.60** as one pocket. The output must contain **11–253 residues**. The example yields 36. The converter stops if the count is outside this range or the output file already exists. Sequence offsets follow the order of residues in the structure file. Missing stretches without coordinate records can affect these offsets.

### Select known residues manually

Supply comma-separated author residue IDs, including insertion codes such as `25A`. This mode works with the base installation.

```bash
# Supply the comma-separated residue IDs of your pocket in residues.txt
python -m pocket_ec.prepare enzyme.cif --chain A \
  --residues "$(cat residues.txt)" --output query.npz
python -m pocket_ec weights/train100.pt query.npz --all > predictions.jsonl
```

Each residue needs N, CA, C and O coordinates in ångströms. The converter retains observed side-chain atoms and constructs a virtual Cβ where necessary. Manually selected regions can differ from the pockets used for benchmarking.

The predictor accepts either the [example atom graph](examples/pocket.npz) or a numeric NPZ from the converter. Pass multiple files after the checkpoint to process them in order. Each input produces one JSON line.

<details>
<summary>Numeric NPZ fields for a pocket of N residues</summary>

| Array | Shape | Contents |
| --- | --- | --- |
| `aa` | N | Residue codes in [template order](pocket_ec/atom_templates.py) |
| `coords5` | N × 5 × 3 | Coordinates of N, Cα, C, O and Cβ |
| `xyz14` | N × 14 × 3 | Heavy-atom coordinates in residue-specific slots |
| `observed` | N × 14 | Boolean mask of observed atoms |
| `geometry_mask` | N × 14 | Boolean mask of atoms used for geometry features |
| `cb_source` | N | Cβ status (0 unavailable, 1 observed, 2 virtual) |

</details>

## Reading predictions

- `top1` maximizes the product of four conditional probabilities over complete paths. `conditionals` gives those four factors for the winner.
- `top10` lists the ten highest scoring paths and their joint probabilities. `--all` adds a probability for every path in the vocabulary.
- `selected` contains paths meeting the checkpoint threshold. If none passes, it contains the highest scoring path.

Pocket-EC assumes the input protein is an enzyme and always returns at least one complete EC number from the checkpoint vocabulary. The paper models use FP32 on CPU. The expanded model uses BF16 autocast on CPU and all models use BF16 autocast on CUDA. Hardware and precision can affect close rankings.

### Optional residue attention

Add `--attention` to include `attention.ec` and `attention.residues` for the winning complete path. Use it alone or with `--all`. See the [sample output](examples/attention.json) for the Train100 CPU run.

```bash
python -m pocket_ec weights/train100.pt examples/pocket.npz --attention --device cpu > example.jsonl
python - <<'PY'
import json
with open("example.jsonl") as stream:
    attention = json.loads(next(stream))["attention"]
print(attention["ec"])
for row in sorted(attention["residues"], key=lambda r: r["rank"])[:5]:
    print(row)
PY
```

#### Reading the four EC levels

In the [Train100 example](examples/attention.json), **W231** has the highest mean attention among 17 pocket residues. The model predicts **EC 3.2.1.21**. Each row shows how much attention W231 receives when the model predicts the next part of that EC number.

| JSON field | Known EC prefix | Predicted part | W231 attention |
| --- | --- | ---: | ---: |
| `L1` | Root | 3 | 21.05% |
| `L2` | 3 | 2 | 21.42% |
| `L3` | 3.2 | 1 | 15.91% |
| `L4` | 3.2.1 | 21 | 16.58% |

The JSON stores these weights as fractions. At each level, the weights across all pocket residues sum to one. We compute the cross-attention softmax in FP32 from the prediction pass and average across all heads in all 8 fusion blocks. The 50M decoder uses 11 heads per block and the 100M decoder uses 16. Attention describes which residues the model focuses on. Establishing a residue's effect on enzyme activity requires experimental evidence.

#### Residue identifiers and ranking

| JSON field | Meaning |
| --- | --- |
| `mean` | Average of the four attention weights, 18.74% for W231 |
| `rank` | Rank by descending mean, starting at 1. Ties follow input order. |
| `node_index` | Zero-based row in the pocket graph |
| `aa` | One-letter amino acid code |
| `chain` | Author chain ID, when available |
| `author_residue_id` | Author residue number with any insertion code |
| `position` | Sequence position supplied by the input graph |
| `label_seq_id` | Sequence identifier from the structure file |
| `pythia_probability` | Pocket membership probability from automatic extraction |

Structure identifiers and pocket scores appear when supplied by the input. Older numeric NPZ files may only contain pocket indices. Re-run the converter on the original structure to preserve author IDs.

## Data and verification

### Designed enzymes

[Browse the CSV](datasets/designed-enzymes.csv) · [Download the CSV](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/designed-enzymes.csv) · [Annotations and evidence](docs/designed-enzymes.md)

The collection contains **135 distinct protein sequences** from enzyme design studies. Each row links a construct to its source, supported EC number or prefix, and sequence identity to its closest retrieved training match in each of the three paper cohorts. Use the cohort and evaluation depth fields to reproduce the corresponding analyses.

```bash
grep ' designed-enzymes.csv$' SHA256SUMS | (cd datasets && sha256sum -c -)
```

### Training and benchmark data

```bash
gh release download models-250m-100m -p datasets.zip
grep ' datasets.zip$' SHA256SUMS | sha256sum -c -
unzip datasets.zip -d data
cp LICENSE THIRD_PARTY_NOTICES.md data/
POCKET_EC_WEIGHTS=weights/train100.pt python -m unittest discover -s tests -v
```

The [dataset guide](docs/data.md) describes the six CSV tables in the archive, supervised splits and pocket availability. The [model](models.json) and [benchmark](datasets.json) manifests provide checksums and counts. The designed enzyme CSV is distributed separately.

## License

The [MIT License](LICENSE) covers Pocket-EC's original source code, documentation, all released Pocket-EC checkpoints and our contributions to the datasets, including the splits and pocket annotations.

Third-party data and software retain their original terms. Please include the license and [third-party notices](THIRD_PARTY_NOTICES.md) when redistributing these materials.

## Contact

If you have any questions about Pocket-EC, feel free to email me at [menggr25@tib.cas.cn](mailto:menggr25@tib.cas.cn).
