"""End-to-end localhost segmentation + explanation benchmark. Use only authorized local MRIs."""
import argparse
import csv
import http.client
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "segmentation"))
from explain_neural import decompose, prepare_mri
from run_model import MODS, SEED, WIDTH, Model, patches, probabilities
from networks import circuit_back

COALITIONS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)


def surrogate_operator():
    """Full 16-coalition LIME-style local ridge regression; do not penalize intercept."""
    design = np.column_stack([np.ones(16), COALITIONS])
    distance_sq = (1 - COALITIONS).mean(axis=1)
    weights = np.exp(-distance_sq / (0.5 ** 2))
    normal = design.T @ (weights[:, None] * design)
    return np.linalg.solve(normal + np.diag([0, 1e-3, 1e-3, 1e-3, 1e-3]),
                           design.T * weights)


def grad_cam(model, inputs):
    """Grad-CAM of whole-tumor probability on the four final CNN activation sites."""
    logits, (branches, _, pre, _, cache) = model.forward(inputs)
    prob = probabilities(logits)
    grad_logits = prob[:, 0, None] * prob
    grad_logits[:, 0] -= prob[:, 0]
    grad = grad_logits @ model.p["out"].T
    if model.kind == "hybrid_vqc":
        grad_angles, _ = circuit_back(grad, cache)
        grad = (np.pi * grad_angles * (1 - pre**2)) @ model.p["reduce"].T
    acts = branches[0][1][1]
    # Global average pooling of four CNN activations makes their gradients identical.
    channel_weights = grad[:, :model.width] / acts.shape[1]
    return prob, np.maximum(0, (acts * channel_weights[:, None, :]).sum(axis=2))


def make_png(mask, indices, phi, surrogate, cam):
    """Construct a representative middle slice without using reference labels."""
    shape = mask.shape
    i, j, k = np.unravel_index(indices, shape)
    use = k == shape[2] // 2
    panels = []
    for values in [mask.ravel()[indices], np.abs(phi).max(1),
                   np.abs(surrogate).max(1), cam.mean(1)]:
        plane = np.zeros(shape[:2], dtype=np.float32)
        plane[i[use], j[use]] = values[use]
        plane /= max(float(plane.max()), 1e-12)
        panels.append((255 * plane.T).astype("uint8"))
    buf = io.BytesIO()
    Image.fromarray(np.concatenate(panels, axis=1)).save(buf, format="PNG")
    return np.frombuffer(buf.getvalue(), dtype="uint8")


def analyze(paths, model, operator):
    t = time.perf_counter()
    image, support, _ = prepare_mri(paths)
    ix = np.flatnonzero(support)
    prep = time.perf_counter() - t
    t = time.perf_counter()
    mask = np.zeros(support.shape, np.uint8)
    shap = np.empty((len(ix), 4), np.float32)
    lime, cams = np.empty_like(shap), np.empty_like(shap)
    for s in range(0, len(ix), 2048):
        sl = slice(s, s + 2048)
        x = patches(image, ix[sl])
        f, shap[sl], _, _ = decompose(x, model)
        lime[sl] = (f @ operator.T)[:, 1:]
        prob, cams[sl] = grad_cam(model, x)
        mask.ravel()[ix[sl]] = prob.argmax(1)
    calculate = time.perf_counter() - t
    t = time.perf_counter()
    png = make_png(mask, ix, shap, lime, cams)
    payload = io.BytesIO()
    np.savez_compressed(payload, mask=mask, indices=ix.astype(np.int32), shap=shap,
                        surrogate=lime, grad_cam=cams, preview_png=png)
    return payload.getvalue(), (prep, calculate, time.perf_counter() - t)


def run(args):
    with (ROOT / "segmentation/results/hybrid/split.csv").open() as handle:
        visits = [r["visit"] for r in csv.DictReader(handle) if r["split"] == "test"]
    if len(set(visits)) != 8:
        raise ValueError("Expected eight unique archived test visits.")
    inputs = {}
    for visit in visits:
        inputs[visit] = {}
        for mod in MODS:
            candidates = [args.data / visit / (visit + "-" + mod + ext) for ext in [".nii", ".nii.gz"]]
            paths = [p for p in candidates if p.is_file()]
            if len(paths) != 1:
                raise ValueError(f"Expected one MRI for {visit}/{mod}.")
            inputs[visit][mod] = paths[0]
    args.out.mkdir(exist_ok=False, parents=True)
    operator = surrogate_operator()
    records = []
    for kind in args.models:
        model = Model(kind, 4, WIDTH, SEED)
        checkpoint = ROOT / "segmentation/results" / kind / "weights.npz"
        with np.load(checkpoint, allow_pickle=False) as weights:
            for key, param in model.p.items():
                param[:] = weights[key]
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                visit = self.path[1:]
                if visit not in inputs:
                    self.send_error(404)
                    return
                body, stages = analyze(inputs[visit], model, operator)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Stages", json.dumps(stages))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *values):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as tmp:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                for repeat, visit in enumerate([visits[0], *visits]):
                    start = time.perf_counter()
                    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=300)
                    try:
                        conn.request("GET", "/" + visit)
                        response = conn.getresponse()
                        if response.status != 200:
                            raise ValueError(response.status)
                        payload = response.read()
                        stages = json.loads(response.getheader("X-Stages"))
                    finally:
                        conn.close()
                    target = Path(tmp) / "delivered.npz"
                    target.write_bytes(payload)
                    with np.load(target, allow_pickle=False) as result:
                        mask = result["mask"]
                        n = len(result["indices"])
                        for field in ("shap","surrogate","grad_cam"):
                            if result[field].shape != (n, 4):
                                raise ValueError(field)
                        with Image.open(io.BytesIO(result["preview_png"].tobytes())) as png:
                            png.load()
                        if mask.ndim != 3:
                            raise ValueError("mask dimension")
                    elapsed = time.perf_counter() - start
                    if repeat:
                        records.append(dict(model=kind, visit=visit, voxels=n, bytes=len(payload),
                                            read_preprocess_s=stages[0], inference_explain_s=stages[1],
                                            render_encode_s=stages[2], request_to_client_decoded_s=elapsed))
                        write_csv(args.out/"timing.csv", records)
                    print(kind, "timed" if repeat else "warmup", visit, round(elapsed, 3), flush=True)
            finally:
                server.shutdown()
                worker.join()
    summary = []
    for kind in args.models:
        x = np.array([r["request_to_client_decoded_s"] for r in records if r["model"] == kind])
        if len(x) != 8:
            raise ValueError("Incomplete experiment")
        summary.append(dict(model=kind, n=len(x), min_s=x.min(), median_s=np.median(x),
                            p95_s=np.quantile(x,.95), max_s=x.max(), below_200ms=int((x<.2).sum())))
    write_csv(args.out/"summary.csv", summary)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", nargs="+", choices=["hybrid","hybrid_vqc"], default=["hybrid","hybrid_vqc"])
    with threadpool_limits(1):
        run(ap.parse_args())
