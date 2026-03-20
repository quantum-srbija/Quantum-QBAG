"""
QBAG - Quantum Bagging
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from scipy.optimize import minimize as scipy_minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap, TwoLocal
from qiskit.quantum_info import Statevector, Pauli
from qiskit_machine_learning.utils import algorithm_globals

SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

CSV_DRAWN = "/Users/4c/Desktop/GHQ/data/loto7hh_4582_k22.csv"
CSV_ALL   = "/Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv"

MIN_VAL = [1, 2, 3, 4, 5, 6, 7]
MAX_VAL = [33, 34, 35, 36, 37, 38, 39]
NUM_QUBITS = 5
LAMBDA_REG = 0.01
MAXITER = 150
NUM_MODELS = 5


def load_draws():
    df = pd.read_csv(CSV_DRAWN)
    return df.values


def build_empirical(draws, pos):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    for row in draws:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    return freq / freq.sum()


def value_to_features(v):
    theta = v * np.pi / 31.0
    return np.array([theta * (k + 1) for k in range(NUM_QUBITS)])


def model_kernel(X_feats):
    fmap = ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=1)
    n = len(X_feats)
    svs = []
    for feat in X_feats:
        circ = fmap.assign_parameters(feat)
        sv = Statevector.from_instruction(circ)
        svs.append(sv)
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            fid = abs(svs[i].inner(svs[j])) ** 2
            K[i, j] = fid
            K[j, i] = fid
    return K


def model_qkr(K, y):
    n = K.shape[0]
    alpha = np.linalg.solve(K + LAMBDA_REG * np.eye(n), y)
    return K @ alpha


def model_born(target, theta0):
    ansatz = TwoLocal(NUM_QUBITS, 'ry', 'cz', 'linear', reps=2)

    def cost(theta):
        circ = ansatz.assign_parameters(theta)
        sv = Statevector.from_instruction(circ)
        born = sv.probabilities()
        kl = 0.0
        for i, pt in enumerate(target):
            if pt > 0:
                pb = max(born[i], 1e-10)
                kl += pt * np.log(pt / pb)
        return float(kl)

    res = scipy_minimize(cost, theta0, method='COBYLA',
                         options={'maxiter': MAXITER, 'rhobeg': 0.5})
    circ = ansatz.assign_parameters(res.x)
    sv = Statevector.from_instruction(circ)
    return sv.probabilities()


def model_estimator(X_feats, y, theta0):
    fmap = ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=1)
    ansatz = TwoLocal(NUM_QUBITS, 'ry', 'cz', 'linear', reps=2)
    circuit = fmap.compose(ansatz)
    obs = Pauli("Z" * NUM_QUBITS)

    def predict_one(x, theta):
        pd_ = {}
        for p, val in zip(fmap.parameters, x):
            pd_[p] = float(val)
        for p, val in zip(ansatz.parameters, theta):
            pd_[p] = float(val)
        bound = circuit.assign_parameters(pd_)
        sv = Statevector.from_instruction(bound)
        return float(sv.expectation_value(obs).real)

    def loss(theta):
        preds = np.array([predict_one(x, theta) for x in X_feats])
        return float(np.mean((preds - y) ** 2))

    res = scipy_minimize(loss, theta0, method='COBYLA',
                         options={'maxiter': MAXITER, 'rhobeg': 0.3})
    return np.array([predict_one(x, res.x) for x in X_feats])


def model_reservoir(X_feats, y):
    rng = np.random.RandomState(SEED + 100)
    res_angles = rng.uniform(0, 2 * np.pi, 3 * NUM_QUBITS * 2)

    feat_rows = []
    for x in X_feats:
        qc = QuantumCircuit(NUM_QUBITS)
        for i in range(NUM_QUBITS):
            qc.ry(x[i], i)
        idx = 0
        for d in range(3):
            for i in range(NUM_QUBITS):
                qc.rz(res_angles[idx], i)
                idx += 1
            for i in range(NUM_QUBITS - 1):
                qc.cx(i, i + 1)
            for i in range(NUM_QUBITS):
                qc.ry(res_angles[idx], i)
                idx += 1
        sv = Statevector.from_instruction(qc)
        feat_rows.append(sv.probabilities())

    F = np.array(feat_rows)
    alpha = np.linalg.solve(F.T @ F + LAMBDA_REG * np.eye(F.shape[1]),
                            F.T @ y)
    return F @ alpha


def model_gpr(K, y, noise=0.01):
    n = K.shape[0]
    L = np.linalg.cholesky(K + noise * np.eye(n))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return K @ alpha


def greedy_combo(dists):
    combo = []
    used = set()
    for pos in range(7):
        ranked = sorted(enumerate(dists[pos]),
                        key=lambda x: x[1], reverse=True)
        for mv, score in ranked:
            actual = int(mv) + MIN_VAL[pos]
            if actual > MAX_VAL[pos]:
                continue
            if actual in used:
                continue
            if combo and actual <= combo[-1]:
                continue
            combo.append(actual)
            used.add(actual)
            break
    return combo


def main():
    draws = load_draws()
    print(f"Ucitano izvucenih kombinacija: {len(draws)}")

    df_all_head = pd.read_csv(CSV_ALL, nrows=3)
    print(f"Graf svih kombinacija: {CSV_ALL}")
    print(f"  Primer: {df_all_head.values[0].tolist()} ... "
          f"{df_all_head.values[-1].tolist()}")

    n_states = 1 << NUM_QUBITS
    X_feats = np.array([value_to_features(v) for v in range(n_states)])

    print(f"\n--- Kvantni kernel ---")
    K = model_kernel(X_feats)
    print(f"  Kernel: {K.shape}, rang={np.linalg.matrix_rank(K)}")

    n_params_born = TwoLocal(NUM_QUBITS, 'ry', 'cz', 'linear',
                             reps=2).num_parameters
    n_params_est = len(TwoLocal(NUM_QUBITS, 'ry', 'cz', 'linear',
                                reps=2).parameters)

    print(f"\n--- QBAG Ensemble ({NUM_MODELS} modela) po pozicijama ---")
    dists = []
    for pos in range(7):
        print(f"  Poz {pos+1}...", end=" ", flush=True)
        y = build_empirical(draws, pos)

        theta_born = np.random.uniform(0, 2 * np.pi, n_params_born)
        theta_est = np.random.uniform(0, 2 * np.pi, n_params_est)

        p1 = model_qkr(K, y)
        p2 = model_born(y, theta_born)
        p3 = model_estimator(X_feats, y, theta_est)
        p4 = model_reservoir(X_feats, y)
        p5 = model_gpr(K, y)

        preds = np.array([p1, p2, p3, p4, p5])
        ensemble = np.mean(preds, axis=0)
        ensemble = ensemble - ensemble.min()
        if ensemble.sum() > 0:
            ensemble /= ensemble.sum()
        dists.append(ensemble)

        top_idx = np.argsort(ensemble)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{ensemble[i]:.3f}" for i in top_idx)
        print(f"top: {info}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QBAG Ensemble, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()

"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- Kvantni kernel ---
  Kernel: (32, 32), rang=32

--- QBAG Ensemble (5 modela) po pozicijama ---
  Poz 1... top: 1:0.121 | 2:0.113 | 3:0.089
  Poz 2... top: 8:0.074 | 11:0.069 | 6:0.064
  Poz 3... top: 10:0.058 | 15:0.057 | 9:0.056
  Poz 4... top: 23:0.061 | 12:0.060 | 21:0.057
  Poz 5... top: 24:0.060 | 27:0.057 | 32:0.054
  Poz 6... top: 32:0.071 | 28:0.067 | 33:0.067
  Poz 7... top: 7:0.101 | 38:0.095 | 37:0.089

==================================================
Predikcija (QBAG Ensemble, deterministicki, seed=39):
[1, 8, 10, 23, 24, 32, 38]
==================================================
"""



"""
QBAG - Quantum Bagging

5 razlicitih kvantnih modela glasaju zajedno:
QKR - kernel ridge regresija
QCBM - Born machine distribucija
QNNR-Estimator - Pauli Z ekspektacija
QRC - reservoir computing
QGPR - Gaussian process
Finalna predikcija = prosek svih 5 modela (bagging/ensemble averaging)
Kombinuje razlicite kvantne pristupe u jednu robusnu predikciju
Deterministicki, Statevector, sporiji ali najrobusniji do sad
"""
