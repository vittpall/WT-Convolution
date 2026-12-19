# DSP 2027 TODO results

Open the notebooks from this folder; they import code from `QCHT/` and `CIFAR10/exp/`.

| TODO | Notebook | Result |
|---|---|---|
| 1 | `todo1a_offset_recovers_signs.ipynb` | The offset recovers the signs; without it about half are wrong (simulator) |
| 1 | `todo1b_simulator_10of10_correct.ipynb` | 10 of 10 images correct with the first Haar layer on simulated circuits, with and without gate noise, at 1562 shots per block |
| 1 | `todo1c_ibm_tests_error_37_to_29pct.ipynb` | Small tests on `ibm_kingston`: coefficient error from 37% to 29% with better settings |
| 1 | `todo1d_ibm_run_10of10_correct.ipynb` | Full 10-image run on `ibm_kingston`: 10 of 10 correct, coefficient error 28.6% |
| 2 | `todo2_svd_loading_7cx_not_11.ipynb` | Exact loading with 7 CX (SVD) instead of 11 (`StatePreparation`); approximate loading is not worth it |
| 4 | `todo4_heavy_hex_haar4x4_stays_2cx.ipynb` | The 4x4 Haar transform needs no extra CX on the heavy-hex layout (free swaps) |

`ibm_jobs/` holds the IBM job IDs and measured results. Keep it next to the notebooks: without it, `todo1c` and `todo1d` would submit new jobs and use QPU time.

Not done yet: TODO 3, 5, 6, 7, 8.
