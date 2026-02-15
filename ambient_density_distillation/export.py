"""Publish an entirely static set of display tracks, with no model dependency at runtime."""
import base64
import json
import zlib
from dataclasses import asdict

import numpy as np

from experiments import (DIMS, FORMS, KINDS, PREDICTIONS, ROOT, SOLVERS,
                         Run, atomic_save, canonical, combinations, digest, jobs)
from distillation import METHODS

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


def export(run=Run(), target=WEB):
    manifest = target/"manifest.js"
    prefix = "const experiment = "
    old = {}
    if manifest.exists():
        old = json.loads(manifest.read_text().removeprefix(prefix).rstrip(";\n"))["tracks"]
    tracks = {}
    paths = {job: job.path(run) for job in jobs()}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing tracks. Run experiments.py first. Example: {missing[0]}")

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

    info = dict(codec=CODEC, run=asdict(run), dimensions=DIMS, forms=FORMS,
                kinds=KINDS, predictions=PREDICTIONS, solvers=SOLVERS, methods=METHODS,
                tracks=tracks, lookup={"-".join(map(str,c)):canonical(*c).name for c in combinations()})
    write_if_changed(manifest, (prefix+json.dumps(info, indent=1)+";\n").encode())
    print(f"{changed} tracks exported, {len(tracks)-changed} unchanged")


if __name__ == "__main__":
    export()
