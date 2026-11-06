"""Check the SynthMorph weights file before use: size, md5, h5 contents (read-only), then load as VxmDense.

    ~/.venvs/bifrost/bin/python synthmorph_check_weights.py <weights.h5>
"""
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import h5py  # noqa: E402

path = sys.argv[1]
h = hashlib.md5()
with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
info = {"path": path, "bytes": os.path.getsize(path), "MiB": round(os.path.getsize(path) / 2 ** 20, 1),
        "md5": h.hexdigest()}
with h5py.File(path, "r") as f:
    info["h5_top_keys"] = list(f.keys())
    info["h5_attrs"] = {k: (v.decode() if isinstance(v, bytes) else str(v))[:300] for k, v in f.attrs.items()}
print(json.dumps(info, indent=2), flush=True)

import tensorflow as tf  # noqa: E402
import voxelmorph as vxm  # noqa: E402

with tf.device("/CPU:0"):
    model = vxm.networks.VxmDense.load(path)
print(json.dumps({"class": type(model).__name__, "input_shapes": [str(i.shape) for i in model.inputs],
                  "output_shapes": [str(o.shape) for o in model.outputs], "n_params": int(model.count_params()),
                  "config": {k: str(v) for k, v in model.config.params.items()}}, indent=2))
