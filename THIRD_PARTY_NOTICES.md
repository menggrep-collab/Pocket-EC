# Pocket-EC third-party notices

Pocket-EC distributes its original code, documentation, trained model weights and original dataset contributions under the MIT License. The following notices apply to material from other sources. Keep the applicable notices with redistributed copies.

## Benchmark datasets

The Train30, Train100, test_ec and Price-149 tables use cohorts from [EC-Bench](https://github.com/dsaeedeh/EC-Bench). The HIT-EC Pocket and New-28245 tables use data from [HIT-EC](https://github.com/datax-lab/HIT-EC). Pocket-EC reconstructed training cohorts, selected eligible pockets, prepared splits and processed annotations as described in the [dataset guide](https://github.com/menggrep-collab/Pocket-EC/blob/main/docs/data.md).

Both upstream projects use the MIT License. Their copyright notices and shared license text follow.

~~~
MIT License

Copyright (c) 2025 Saeedeh Davoudi
Copyright (c) 2025 DataX Lab@University of Nevada, Las Vegas (UNLV)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~

## Protein sequences, annotations and structures

The UniProt Consortium provides [UniProt](https://www.uniprot.org/help/license) sequences and annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for copyrightable database content. Pocket-EC selected records and processed EC labels for its benchmark tables. The UniProt distribution notice follows.

~~~
We have chosen to apply the Creative Commons Attribution 4.0 International
(CC BY 4.0) License (https://creativecommons.org/licenses/by/4.0/) to all
copyrightable parts of our databases.

All databases and documents in the UniProt FTP directory may be copied and
redistributed freely, without advance permission, provided that this copyright
statement is reproduced with each copy.
~~~

Structural sources include the [Protein Data Bank](https://www.wwpdb.org/about/usage-policies) and [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/). Pocket-EC uses derived pocket features. The sample pocket is associated with [LbBgl3](https://pubmed.ncbi.nlm.nih.gov/42646301/).

## Geometry and external software

The ideal heavy-atom coordinates in `pocket_ec/atom_ideal_geometry.json` were generated using Rosetta fa_standard geometry via PyRosetta 2025.25. See [Rosetta Commons licensing information](https://rosettacommons.org/software/licensing-faq/) for the upstream software.

The optional [Pythia-Pocket](https://github.com/Wublab/Pythia/tree/400d89ff0bb1b66ec5906ba4843d17fe68ff2d44/pythia-pocket) detector and its weights are obtained separately. The upstream repository uses the [Apache License 2.0](https://github.com/Wublab/Pythia/blob/400d89ff0bb1b66ec5906ba4843d17fe68ff2d44/LICENSE). Other external dependencies retain their respective licenses.
