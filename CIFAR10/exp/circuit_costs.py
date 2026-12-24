#!/usr/bin/env python3
"""Reviewer items: state-prep CNOTs, inverse-transform CNOTs, heavy-hex routing overhead."""
import os, sys, numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit.transpiler import CouplingMap
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'QCHT'))
from haar_circuit import haar_circuit
B = ['cx', 'rz', 'sx', 'x']
hh = CouplingMap.from_heavy_hex(5)
def cx(qc, cmap=None):
    t = transpile(qc, basis_gates=B, coupling_map=cmap, optimization_level=3, seed_transpiler=0)
    return t.count_ops().get('cx', 0)
rng = np.random.default_rng(0)
print('q  stateprep(all2all)  stateprep(heavyhex)  haar fwd  haar inv  haar fwd heavyhex  haar inv heavyhex')
for m in (1, 2, 3, 4, 5):
    q = 2 * m
    v = rng.random(2 ** q); v /= np.linalg.norm(v)            # offset-encoded inputs are nonnegative-ish; real amplitudes
    sp = QuantumCircuit(q); sp.append(StatePreparation(v), range(q))
    h = QuantumCircuit(q); haar_circuit(m, 0, h, q); haar_circuit(m, m, h, q)
    hi = h.inverse()
    r = [cx(sp) if q <= 10 else -1, cx(sp, hh) if q <= 6 else -1, cx(h), cx(hi), cx(h, hh), cx(hi, hh)]
    print(q, *r, flush=True)
