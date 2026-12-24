# Designed enzymes

[Browse all 135 records](../datasets/designed-enzymes.csv) · [Download the CSV](https://github.com/menggrep-collab/Pocket-EC/releases/download/models-250m-100m/designed-enzymes.csv) · [Checksums](../SHA256SUMS)

Each row represents one published construct. All 135 amino acid sequences are distinct. The collection includes de novo designs, engineered derivatives and family-conditioned designs. Multiple constructs can share a scaffold. The table contains reference annotations and their supporting evidence. Model predictions are excluded.

## Cohorts

| Cohort | Sequences | Source and interpretation |
| --- | ---: | --- |
| `pdb` | 16 | Experimental structures. Two constructs have limited or conflicting evidence and are retained for context. |
| `pinal_article` | 6 | Five alcohol dehydrogenase designs and one PET hydrolase from the [Pinal article](https://doi.org/10.1038/s41586-026-11205-z). |
| `pinal_preprint` | 15 | Designs meeting the pNPB screen criterion in [the preprint, Fig. 5d and Table 10](https://www.biorxiv.org/content/10.1101/2024.08.01.606258v7.full.pdf). These belong to a separate experiment from the journal article. |
| `literature_98` | 98 | 48 retro-aldolases, 28 luciferases, 14 cysteine endopeptidases and 8 ester hydrolases. |

Use `literature_98` alone to reproduce the 98-construct comparison. The initial 22 constructs comprise the PDB and Pinal article cohorts. Repeated structure predictions, model seeds and training cohorts do not create extra records.

## Reading the labels

The EC field records the reaction assignment used in the study. A dash marks an unknown level. For example, `3.1.1.-` supports three levels. The desB construct has two comma-separated prefixes in one quoted field. Use a CSV parser to preserve that field.

| Field | Interpretation |
| --- | --- |
| `id` | Unique identifier within this collection |
| `seq` | Amino acid sequence used for the construct |
| `ec_number` | Complete reference or supported reaction prefix, independent of model predictions |
| `ec_depth` | Number of known EC levels. Two records reach level 2, 130 reach level 3 and three reach level 4. |
| `evaluation_depth` | Deepest level used for scoring in the corresponding panel. Zero marks a context-only record. |
| `construct` | Construct name or source identifier |
| `cohort` | Source group in the table above |
| `family` | Design series or family label within the source study |
| `length` | Number of residues in the sequence |
| `sequence_basis` | PDB polymer, published sequence table, reported variant or author-provided design model |
| `evidence` | Assay or evidence category used to assign the reaction class |
| `pdb` | Experimental entry when matched, including two core-sequence matches in the literature cohort |
| `chain` | Author chain identifier for that PDB entry |
| `source_url` | Source publication, preprint or structure record |
| `source_location` | Figure, table or chain supporting the record |
| `note` | Additional evidence, conflicts or scoring qualifications |
| `train30_identity_pct` | Closest retrieved Pocket-EC Train30 training match, in percent |
| `train100_identity_pct` | Closest retrieved Pocket-EC Train100 training match, in percent |
| `hit_ec_pocket_identity_pct` | Closest retrieved Pocket-EC HIT-EC Pocket training match, in percent |
| `sequence_sha256` | SHA-256 of the uppercase amino acid sequence without whitespace |

Identity is the number of identical residues divided by the full alignment length, including terminal gaps, multiplied by 100. Matches were selected from retrieved candidates for each training cohort. These are candidate-based estimates.

## Evidence and reuse

- The constructs **super** and **RAD17** have evaluation depth zero. **Syn-F4 K4T** retains its complete EC annotation and was evaluated through level 3 in the panel.
- A positive pNPB screen supports ester hydrolysis. PET activity requires separate evidence. For proteases, the evidence field distinguishes cleavage of a linked substrate from measured activity on a separate substrate.
- Some sequences were read from deposited design models or reconstructed from explicitly reported variants. A structure can include tags outside the matched sequence. Verify the alignment before transferring residue numbers.

Please cite the sources linked in the rows you use. The [MIT License](../LICENSE) covers Pocket-EC's original curation and annotations. Source material retains its respective terms. See the [third-party notices](../THIRD_PARTY_NOTICES.md).
