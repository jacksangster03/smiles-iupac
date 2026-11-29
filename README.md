# SMILES-IUPAC Bi-directional Translation

A lightweight encoder-decoder transformer for bi-directional translation between SMILES strings and IUPAC chemical names. Built as a prototype for a proposed [DeepChem GSoC 2026](https://github.com/deepchem/deepchem/discussions/4703) project on robust chemical name-structure conversion.

## Status

Early prototype. The data pipeline, tokenisers, model, training loop and evaluation script are implemented. The repository does **not** include trained weights or benchmark results (`checkpoints/` is gitignored), so it makes no accuracy claim. Only the tokenisers have automated tests (7 pass; they do not exercise the model or training).

For transparency: the only checkpoint produced so far (local, epoch 3 of a short run, validation loss 4.73) was evaluated on 29 November 2026 with `evaluate/metrics.py` on 200 held-out test pairs (SMILES to IUPAC, greedy decoding). It reproduced 0 of 200 names exactly and its outputs degenerate into repeated characters, so the prototype has no validated translation accuracy. Full training and evaluation are pending.

## Architecture

- **Model**: Encoder-decoder transformer (PyTorch `nn.Transformer`)
  - 4 encoder layers, 4 decoder layers, 8 attention heads, d_model=256
  - Sinusoidal positional encoding, teacher forcing during training
  - Greedy decoding for inference (beam search planned)
  - Warmup learning rate schedule (4000 warmup steps)

- **SMILES Tokeniser**: Regex-based using the [Schwaller pattern](https://doi.org/10.1039/C8SC02339E) — splits SMILES into chemically meaningful tokens (two-letter elements, bracket atoms, ring closures, stereochemistry markers). Vocab: ~242 tokens.

- **IUPAC Tokeniser**: Character-level for MVP (vocab: ~84 tokens). Word-level tokeniser with IUPAC-aware regex planned for the full implementation.

## Data

- **Source**: PubChem CID-SMILES and CID-IUPAC (public domain)
- **Size**: the preprocessing script samples 500,000 pairs (reservoir sampling over the matched PubChem entries); the sample itself is not committed
- **Filters**: SMILES length ≤ 150, IUPAC length ≤ 200
- **Split**: 90/5/5 train/val/test (seed=42)

## Usage

### Setup

```bash
conda env create -f environment.yml
conda activate smiles-iupac
```

### Download and preprocess data

```bash
python data/download.py      # downloads PubChem files (~2.5 GB)
python data/preprocess.py    # joins, filters, samples, splits
```

### Train

```bash
# SMILES -> IUPAC
python model/train.py --direction smiles2iupac --epochs 10 --batch-size 64

# IUPAC -> SMILES
python model/train.py --direction iupac2smiles --epochs 10 --batch-size 64

# Quick test with limited data
python model/train.py --max-pairs 10000 --epochs 5
```

### Evaluate

```bash
python evaluate/metrics.py --checkpoint checkpoints/best_smiles2iupac.pt --direction smiles2iupac
```

### Run tests

```bash
python -m pytest tests/    # tokeniser tests only
```

## Project Structure

```
smiles-iupac/
├── data/
│   ├── download.py          # PubChem FTP download script
│   └── preprocess.py        # Two-pass streaming join + reservoir sampling
├── model/
│   ├── config.py            # ModelConfig dataclass
│   ├── train.py             # Training loop with warmup schedule
│   └── transformer.py       # Seq2SeqTransformer (encoder-decoder)
├── tokeniser/
│   ├── smiles_tokeniser.py  # Schwaller regex tokeniser
│   └── iupac_tokeniser.py   # Character-level tokeniser
├── evaluate/
│   └── metrics.py           # Exact match, SMILES validity, canonical match
├── tests/
│   └── test_tokenisers.py   # Unit tests for both tokenisers
├── checkpoints/             # Saved vocabularies and model weights
├── notebooks/               # (planned) analysis and demo notebooks
├── scripts/                 # (planned) benchmark and utility scripts
└── environment.yml          # Conda environment specification
```

## Planned improvements

- Word-level IUPAC tokeniser with chemistry-aware regex
- Beam search decoding with length normalisation
- SMILES augmentation via RDKit random enumeration
- DeepChem integration (`TorchModel` subclass)
- Comprehensive benchmarking against OPSIN, STOUT, and frontier LLMs
- Pre-trained weights and Colab tutorial

## Licence

The source code in this repository is released under the [MIT License](LICENSE).

- The SMILES tokeniser regex follows the pattern published by Schwaller et al. (2018), [doi:10.1039/C8SC02339E](https://doi.org/10.1039/C8SC02339E); please cite that work if you use the tokeniser.
- PubChem data is not included. `data/download.py` fetches it from NCBI, and its use is subject to [PubChem's data policies](https://www.ncbi.nlm.nih.gov/home/about/policies/).
