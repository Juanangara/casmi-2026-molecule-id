# External Data Disclosure (Enveda CASMI 2026)

Draft to post in the competition Discussion (to be posted by the participant, not by Claude).

## Compliance summary

- All MS/MS spectra used come exclusively from the official `train.parquet`. External sources are used for chemical structures only.
- No NIST data (any version), no METLIN, mzCloud, Wiley, DrugBank, HMDB/YMDB/ECMDB or MarinLit.
- No third-party pretrained models and no in-silico / predicted spectra. The spectrum-to-fingerprint network is trained from scratch on `train.parquet` only (code in `src/fpmodel.py`).
- All external data is public and free, and downloaded directly from the official sources.

## External data

| Resource | Use | License / status |
|---|---|---|
| COCONUT 2.0 (Zenodo 13897048, `coconut-10-2024.csv`) | candidate structures | CC0 1.0 |
| PubChem Compound: `CID-Mass.gz`, `CID-SMILES.gz` (NCBI FTP `Extras/`) | candidate structures (neutral, 150-1200 Da, CHNOPS + halogens) | public domain |
| PubChem Compound: `CID-Synonym-filtered.gz` (NCBI FTP `Extras/`) | popularity prior (number of synonyms per CID) | public domain |
| RDKit 2026.9.x wheels (PyPI) | InChIKey, Morgan fingerprints | BSD-3-Clause |

## Tools

RDKit, NumPy, SciPy, pandas, scikit-learn, PyTorch (all open source).

## Reproducibility

Everything is generated from the scripts in `src/` and `notebooks/` (see `README.md`): `prep.py`, `build_fps.py`,
`fpmodel.py`, `pubchem_filter.py`, `pubchem_blocks.py`, `pipeline.py`. The submission notebook runs offline on CPU.
