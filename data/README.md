## Dataset Construction

The benchmark dataset is constructed from [the PPB-Affinity dataset](https://zenodo.org/doi/10.5281/zenodo.11070823).

**Preprocessing pipeline:**

1. **Extract** — Parse native PDB entries from PPB-Affinity and filter valid structures (`extract.py`)
2. **Deduplicate** — Remove sequence-redundant entries via MMseqs2 (`mmseqs2_deduplication.py`, `test1_deduplication.py`)

The above two steps produce the full benchmark dataset `benchmark_final.csv`.

3. **Remove overlaps** — Ensure no training-test data leakage (`remove_training_data.py`)
4. **Split** — Stratified 3D splitting by ΔG bins, subgroup, and chain count (`split.py`)

The final dataset splits are located in the `data/` folder:

| Split | File | Samples |
|-------|------|---------|
| Train | `train.csv` | 1,736 |
| Validation | `val.csv` | 217 |
| Test 1 | `test1.csv` | 76 |
| Test 2 | `test2.csv` | 81 |

## AlphaFold 3 Predicted Structures

The AlphaFold 3 predicted structures for the test sets are available on Zenodo: 10.5281/zenodo.19968333. The corresponding affinity predictions (predicted ΔG) are provided in result/af3_test1_result.csv and result/af3_test2_result.csv.