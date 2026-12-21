# Pocket-EC

Predict **Enzyme Commission (EC) numbers** from the three-dimensional structure of a protein pocket. Pocket-EC scores every complete EC path in a model's vocabulary and returns ranked predictions and calibrated multi-label calls.

![Pocket-EC inference workflow](docs/overview.svg)

[Model downloads](https://github.com/menggrep-collab/Pocket-EC/releases/tag/models-250m-100m) · [Dataset guide](docs/data.md) · [Input example](examples/pocket.npz) · [Checksums](SHA256SUMS)

## Choose a model

All four checkpoints use the **250M + 100M** configuration, with a pair of encoders and an eight-block fusion decoder. Each file includes its EC vocabulary and validation-calibrated threshold.

| Checkpoint | Intended use | Complete EC paths | Threshold |
| --- | --- | ---: | ---: |
| [train30.pt](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/train30.pt) | Paper main results · EC-Bench Train30 | 4,012 | 0.30 |
| [train100.pt](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/train100.pt) | Paper main results · EC-Bench Train100 | 4,395 | 0.35 |
| [hit-ec-pocket.pt](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/hit-ec-pocket.pt) | Paper main results · HIT-EC Pocket | 3,394 | 0.40 |
| [expanded.pt](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/expanded.pt) | Expanded data · broad EC coverage | 5,608 | 0.36 |

**Paper models.** Use the corresponding checkpoint for each reported benchmark. Each contains 349,533,632 parameters. The release provides one validation-selected model for each training cohort.

**Expanded model.** This checkpoint uses the latest data available for the December 20, 2026 export. It contains 349,563,328 parameters. Pocket pretraining used 247,960 distinct unlabeled graphs, including 9,524 validation-side graphs. Supervised learning used labels from 238,136 training proteins. **No independent test set was held out.** Internal validation guided model selection and threshold calibration. It cannot establish generalization to unseen structures.

## Quick start

Use Python 3.9 or newer with a compatible PyTorch 2.8 installation. The example runs on CPU. For GPU inference, use a CUDA installation with BF16 support. See [requirements.txt](requirements.txt) for dependencies.

```bash
git clone https://github.com/menggrep-collab/Pocket-EC.git
cd Pocket-EC
python -m venv .venv
source .venv/bin/activate
python -m pip install .
mkdir -p weights
gh release download models-250m-100m -p train100.pt -D weights
grep ' train100.pt$' SHA256SUMS | (cd weights && sha256sum -c -)
python -m pocket_ec weights/train100.pt examples/pocket.npz --device cpu
```

The download command uses the GitHub CLI. You can also save any checkpoint from the release page into `weights/`. Each file is about 1.4 GB. The sample pocket comes from LbBgl3 ([PMID 42646301](https://pubmed.ncbi.nlm.nih.gov/42646301/)). The example is a smoke test. Its expected result is shown below with the output shortened.

```json
{"model":"train100","threshold":0.35,"top1":"3.2.1.21","selected":["3.2.1.21"]}
```

## Predict from your own structure

Start with **11–253 pocket residues** from one chain. The study used Pythia residue scores of at least 0.60 with valid backbone coordinates. The optional converter accepts your own selection of standard residues from the first model of a PDB or mmCIF file. It uses author chain and residue IDs, including insertion codes. It does not locate pockets automatically.

```bash
# Supply the comma-separated residue IDs of your pocket in residues.txt
python -m pocket_ec.prepare enzyme.cif --chain A \
  --residues "$(cat residues.txt)" --output query.npz
python -m pocket_ec weights/train100.pt query.npz --all > predictions.jsonl
```

Each residue needs N, CA, C and O coordinates in ångströms. The converter retains observed side-chain atoms and constructs a virtual Cβ where necessary. Manually selected regions can differ from the pockets used for benchmarking.

The predictor accepts the atom graph shown in [examples/pocket.npz](examples/pocket.npz) or the converter's numeric NPZ with `aa`, `coords5`, `xyz14`, `observed`, `geometry_mask` and `cb_source`. Give multiple files after the checkpoint to process them in order, one at a time.

## Reading predictions

- `top1` maximizes the product of four conditional probabilities over complete paths. `conditionals` gives those four factors for the winner.
- `top10` lists the ten highest scoring paths and their joint probabilities. `--all` adds a probability for every path in the vocabulary.
- `selected` contains paths meeting the checkpoint threshold. If none passes, it contains the highest scoring path.

The model always returns an EC prediction and cannot determine whether a protein is an enzyme. It cannot generate a complete EC outside the checkpoint vocabulary. The paper models use FP32 on CPU. The expanded model uses BF16 autocast on CPU and all models use BF16 autocast on CUDA. Hardware and precision can affect close rankings.

## Data and verification

```bash
gh release download models-250m-100m -p datasets.zip
grep ' datasets.zip$' SHA256SUMS | sha256sum -c -
unzip datasets.zip -d data
POCKET_EC_WEIGHTS=weights/train100.pt python -m unittest discover -s tests -v
```

The [dataset guide](docs/data.md) describes the six CSV tables, supervised splits and pocket availability. [Model](models.json) and [dataset](datasets.json) manifests provide checksums and counts.
