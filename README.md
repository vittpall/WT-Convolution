# Block Haar Wavelet Layers for Shot-Efficient Hybrid Quantum–Classical CNNs

Code for the DSP 2027 submission. Transform-domain layers (transform → scaling → 1×1 channel mixing → soft
threshold → inverse transform) with an L-level Haar wavelet, which splits into (n/2^L)² independent 2L-qubit
circuits, and the quantum emulation and hardware experiments of the paper.

## Layout

| Path | Content |
|---|---|
| `CIFAR10/exp/layers.py`, `models.py` | Haar / Hadamard (HT) transform layers, block levels `L`, ResNet-20 configs |
| `CIFAR10/exp/run.py` | CIFAR-10 training, one shared protocol for every model (Table II) |
| `CIFAR10/exp/aggregate.py` | Mean ± std over seeds and Welch t-tests |
| `CIFAR10/exp/emulate.py` | Trained networks with every forward and inverse transform replaced by a measured circuit: offset encoding, shot sampling, gate and state-preparation noise, subband offset (Fig. 2, Tables III–IV) |
| `CIFAR10/exp/mse_check.py` | Coefficient MSE vs. shots, global vs. block (Prop. 2) |
| `CIFAR10/exp/circuit_costs.py` | Transpiled CNOT counts: transform, inverse, state preparation, all-to-all and heavy-hex (Table I) |
| `CIFAR10/exp/plot_emulation.py` | Fig. 2 |
| `CIFAR10/exp/paper_results/` | Raw JSON results of the emulation and MSE runs used in the paper |
| `TinyImageNet/unified/train.py` | Mini-ImageNet (100 classes, 224 px) training, ResNet-50 v1.5 with transform layers |
| `QCHT/haar_circuit.py`, `noisy_channel.py`, `sign_recovery.py` | Haar circuits in Qiskit, exact noisy channels (Qiskit-Aer), offset sign recovery |
| `QCHT/dsp27/` | Notebooks for the hardware run on `ibm_kingston`, SVD loading, heavy-hex routing, and the chip-matched noise emulation (see its README) |

## Reproducing

Requirements: Python ≥ 3.10, PyTorch, torchvision, numpy, scipy, qiskit, qiskit-aer (and qiskit-ibm-runtime for
the hardware notebooks).

```bash
cd CIFAR10/exp
# train (configs: resnet20, ht_p3, htpan_p3, haar_p3, haar_p3_L{1,2,3}, ht_p3_L{1,2,3}); seeds 42 123 777 1234 9999
python run.py --config haar_p3_L2 --seed 42
python aggregate.py

# quantum emulation (needs the trained checkpoints in results/)
python emulate.py --noise shots --seeds 42 123 777 --configs ht_p3 haar_p3 haar_p3_L3 haar_p3_L2 haar_p3_L1 \
    --shots 1e3 2e3 5e3 1e4 2e4 5e4 1e5 2e5 5e5 1e6 2e6 5e6 1e7 2e7 5e7 1e8 --out results/emulation_fine.json
python emulate.py --sp-noise --noise gates --tag _sp --shots 1e4 1e5 1e6 1e7 1e8 inf --out results/emulation_v2.json \
    --configs haar_p3_L2 ht_p3_L2 haar_p3_L1 haar_p3_L3 ht_p3_L3 ht_p3 haar_p3
python emulate.py --offset subband --sp-noise --noise gates --tag _sub_sp --shots 1e4 1e5 1e6 1e7 1e8 \
    --configs haar_p3_L2 haar_p3_L3 haar_p3 --out results/emulation_v2.json
python mse_check.py
python circuit_costs.py
python plot_emulation.py

# Mini-ImageNet
cd ../../TinyImageNet/unified
python train.py --kind haar --levels 2 --seed 42
```

The `QCHT/dsp27/ibm_jobs/` folder stores the IBM job IDs and measured counts, so the hardware notebooks reload the
results instead of submitting new jobs.

## License

MIT (see `LICENSE`).
