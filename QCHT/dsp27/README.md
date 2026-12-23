# DSP 2027 results

Open the notebooks from this folder; they import code from `QCHT/` and `CIFAR10/exp/`.

| Notebook | Result |
|---|---|
| `offset_recovers_signs.ipynb` | The offset recovers the signs; without it about half are wrong (simulator) |
| `simulator_10of10_correct.ipynb` | 10 of 10 images correct with the first Haar layer on simulated circuits, with and without gate noise, at 1562 shots per block |
| `ibm_tests_error_37_to_29pct.ipynb` | Small tests on `ibm_kingston`: coefficient error from 37% to 29% with better settings |
| `ibm_run_10of10_correct.ipynb` | Full 10-image run on `ibm_kingston`: 10 of 10 correct, coefficient error 28.6% |
| `svd_loading_7cx_not_11.ipynb` | Exact loading with 7 CX (SVD) instead of 11 (`StatePreparation`); approximate loading is not worth it |
| `chip_noisier_than_model_network_76pct.ipynb` | Haar circuits alone on `ibm_kingston` vs `noisy_channel.py`: 4 qubits fit once readout is added (TVD 0.028, shot floor 0.020); 6 qubits only half explained (0.064 vs 0.031). Chip-sized noise in every transform: accuracy 90.4% to about 76% (estimate). Uses `emulate_matched.py` and `emulation_results/` |
| `heavy_hex_haar4x4_stays_2cx.ipynb` | The 4x4 Haar transform needs no extra CX on the heavy-hex layout (free swaps) |

`ibm_jobs/` holds the IBM job IDs and measured results. Keep it next to the notebooks: without it, `ibm_tests_error_37_to_29pct` and `ibm_run_10of10_correct` would submit new jobs and use QPU time.

