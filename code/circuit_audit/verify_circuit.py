"""Independent dense-matrix and parameter-shift verification of the fitted four-qubit head."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIZE = 16
TARGETS = ("Z0", "Z1", "Z2", "Z3")


def load_networks(code):
    spec = importlib.util.spec_from_file_location("verified_networks", code / "segmentation/networks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gate_on_qubit(local, position):
    # Basis ordering is |q3 q2 q1 q0>; q0 is the least significant bit.
    result = np.array([[1.0]])
    for q in reversed(range(4)):
        result = np.kron(result, local if q == position else np.eye(2))
    return result


def dense_cnot(control, target):
    p0 = np.diag([1.0, 0.0])
    p1 = np.diag([0.0, 1.0])
    xgate = np.array([[0., 1.], [1., 0.]])
    return gate_on_qubit(p0, control) + gate_on_qubit(p1, control) @ gate_on_qubit(xgate, target)


CNOTS = [dense_cnot(i, (i + 1) % 4) for i in range(4)]
OBSERVABLES = [gate_on_qubit(np.diag([1., -1.]), i) for i in range(4)]


def dense_expectations(parameters):
    """Independent state-vector simulation, with rotation layers applied via Kronecker products."""
    state = np.eye(SIZE, dtype=np.float64)[:, 0]
    for layer, four_angles in enumerate(parameters.reshape(3, 4)):
        matrix = np.array([[1.]])
        for angle in reversed(four_angles):
            c, s = np.cos(angle / 2), np.sin(angle / 2)
            matrix = np.kron(matrix, np.array([[c, -s], [s, c]]))
        state = matrix @ state
        if layer:
            for mat in CNOTS:
                state = mat @ state
    return np.array([state @ z @ state for z in OBSERVABLES])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--code", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    checkpoint = args.code / "segmentation/results/hybrid_vqc/weights.npz"
    network = load_networks(args.code)
    with np.load(checkpoint, allow_pickle=False) as record:
        theta = record["theta"]
    rng = np.random.default_rng(20261212)
    angles = np.vstack([np.zeros(4), np.array([-np.pi, np.pi, -np.pi, np.pi]),
                           rng.uniform(-np.pi, np.pi, (62, 4))]).astype("f")
    rows = []
    max_output = 0.
    max_jacobian = 0.
    for case, angle in enumerate(angles):
        inputs = np.concatenate([angle, theta.ravel()]).astype("d")
        direct = dense_expectations(inputs)
        observed, tape = network.circuit(angle[None, :], theta)
        max_output = max(max_output, float(np.max(np.abs(direct - observed[0]))))
        for j in range(12):
            shift = np.zeros(12)
            shift[j] = np.pi / 2
            exact = (dense_expectations(inputs + shift) - dense_expectations(inputs - shift)) / 2
            for k, name in enumerate(TARGETS):
                gradient_input, gradient_theta = network.circuit_back(np.eye(4, dtype="f")[k:k+1], tape)
                actual = np.r_[gradient_input[0], gradient_theta.ravel()][j]
                error = abs(float(actual) - exact[k])
                max_jacobian = max(max_jacobian, error)
                rows.append({"probe": case, "parameter": j, "observable": name,
                             "reverse_mode": float(actual), "parameter_shift": exact[k],
                             "absolute_difference": error})
    with (args.out / "derivatives.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  software_probes=64, clinical_samples=0, seed=20261212, observables=4,
                  differentiated_angles=12, input_angles=4, trainable_angles=8,
                  derivative_values=len(rows), maximum_output_difference=max_output,
                  maximum_derivative_difference=max_jacobian,
                  tolerance=1e-5, passed=bool(max(max_output, max_jacobian) < 1e-5),
                  scope="Deterministic rotation-angle software probes checked against independent dense simulation. No MRI cases or clinical outcomes in this check.")
    (args.out / "gradient_verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise RuntimeError("Circuit cross-implementation tolerance exceeded")


if __name__ == "__main__":
    main()
