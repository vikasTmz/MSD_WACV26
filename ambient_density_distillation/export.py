"""Publish an entirely static set of display tracks, with no model dependency at runtime."""
import base64
import json
import zlib
from dataclasses import asdict

import numpy as np

from experiments import (DIMS, FORMS, KINDS, PREDICTIONS, ROOT, SOLVERS,
                         Run, atomic_save, canonical, combinations, digest, jobs)
from distillation import METHODS
import landscapes
from references import export_references
from train import BROAD, LOW_NOISE, TIME_BOUNDS

WEB = ROOT/"web"/"data"
CODEC = "asinh-delta16-v1"


def encode(values):
    """Quantize, apply reversible modulo-16-bit time differences and shuffle bytes."""
    v = np.arcsinh(values.astype(np.float64))
    scale = min(8192., 32766/max(1., np.abs(v).max()))
    q = np.rint(v*scale).astype("<i2")
    q[1:] = np.diff(q, axis=0)
    raw = q.view("u1").reshape(-1, 2).T.tobytes()
    return float(scale), base64.b64encode(zlib.compress(raw, 6)).decode("ascii")


def write_if_changed(path, data):
    if not path.exists() or path.read_bytes() != data:
        atomic_save(path, lambda out: out.write(data))


def export_landscapes(paths, target):
    # Relative loss only. Float64 losses and the projected vector fields stay local.
    grids = {}
    for job, path in paths.items():
        with np.load(path, allow_pickle=False) as cache:
            loss = cache["loss"]
        if loss.shape != (landscapes.SIDE, landscapes.SIDE) or not np.isfinite(loss).all():
            raise ValueError(path)
        span = np.ptp(loss)
        relative = (loss-loss.min())/span if span else np.zeros_like(loss)
        pixels = np.rint(relative*65535).astype("<u2")
        grids[job.name] = base64.b64encode(pixels.tobytes()).decode("ascii")
    payload = json.dumps(grids, indent=1)
    revision = digest(payload)
    write_if_changed(target/"landscapes.js",
                     ("const lossGrids = "+payload+";\n").encode())
    return dict(side=landscapes.SIDE, bounds=landscapes.BOUNDS, revision=revision)


def export(run=Run(), target=WEB):
    manifest = target/"manifest.js"
    prefix = "const experiment = "
    old = {}
    if manifest.exists():
        old = json.loads(manifest.read_text().removeprefix(prefix).rstrip(";\n"))["tracks"]
    tracks = {}
    paths = {job: job.path(run) for job in jobs()}
    grids = {j: landscapes.path_for(j, run) for j in paths if j.method in METHODS}
    if any(not p.exists() for p in grids.values()):
        raise FileNotFoundError("Missing loss landscapes. Run landscapes.py first.")
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing tracks. Run experiments.py first. Example: {missing[0]}")

    export_references(target)
    changed = 0
    for job, path in paths.items():
        output = target/(job.name+".js")
        rev = digest(CODEC, path)
        if old.get(job.name) == rev and output.exists():
            tracks[job.name] = rev
            continue
        values = np.load(path, allow_pickle=False)
        expected = ((run.steps+1, run.count, 2) if job.method in SOLVERS else
                    (run.optimization.iterations+1, run.optimization.side**2, 2))
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(path)
        scale, data = encode(values)
        args = [job.name, rev, *values.shape[:2], scale, data]
        blob = ("receiveTrack("+json.dumps(args, separators=(",", ":"))+");\n").encode()
        write_if_changed(output, blob)
        tracks[job.name] = rev
        changed += 1

    schedule = dict(distribution="stratified_logit_normal", bounds=TIME_BOUNDS,
                    components=[dict(weight=.5, mean=m, std=s) for m, s in (BROAD, LOW_NOISE)])
    info = dict(codec=CODEC, run=asdict(run), training_time=schedule,
                landscapes=export_landscapes(grids, target), dimensions=DIMS, forms=FORMS,
                kinds=KINDS, predictions=PREDICTIONS, solvers=SOLVERS, methods=METHODS,
                tracks=tracks, lookup={"-".join(map(str,c)):canonical(*c).name for c in combinations()})
    write_if_changed(manifest, (prefix+json.dumps(info, indent=1)+";\n").encode())
    print(f"{changed} tracks exported, {len(tracks)-changed} unchanged")


if __name__ == "__main__":
    export()
