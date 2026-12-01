"""Loop variants for the board check (plan, V6): a trained base run with the loop settings switched on, the new
memory projections random (their value projection scaled up, so the memory visibly changes the logits), or a whole
random model when the layer layout differs. Writes <out>/<name>/config.json and model.safetensors for
scripts/export_mq4.py.

    PYTHONPATH=. python scripts/loop_variants.py runs/key-5x192-muon-ng23-h32-key1 build/loopvar
"""
import argparse, json
from pathlib import Path

import mlx.core as mx

from micro_qwen4.model import Config, Model, init_weights

VARIANTS = {                                    # name: (config changes, from the trained base)
    "base": ({}, True),
    "kv": ({"loops": 2}, True),
    "kv-exit3": ({"loops": 2, "loop_exit": 3}, True),
    "kv-attn1": ({"loops": 2, "full_attention_layers": [1]}, False),
    "res2": ({"loops": 2, "loop_mode": "residual"}, True),
    "kv-gdn": ({"loops": 2, "loop_readers": [0, 1, 2, 3, 4]}, True),     # every layer reads the memory
    "kv-moda": ({"loops": 2, "loop_depth": True}, True),                 # + depth key/value of layers 0-2
    "umolt": ({"loops": 2, "loop_decoder": 1, "full_attention_layers": [3, 4]}, True),   # layer 4: cross-only decoder
}

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("out")
ap.add_argument("--mem-scale", type=float, default=5.0)
ap.add_argument("--only", default="", help="comma-separated variant names")
a = ap.parse_args()
cfg = json.load(open(Path(a.run) / "config.json"))
base = {k: v for k, v in cfg.items() if k in Config.__dataclass_fields__}
for name, (ch, trained) in VARIANTS.items():
    if a.only and name not in a.only.split(","):
        continue
    c = Config(**{**base, **ch})
    m = init_weights(Model(c), seed=1)
    if trained:
        m.load_weights(str(Path(a.run) / "model.safetensors"), strict=False)
    for i in m.readers:
        mp = getattr(m.layers[i].mixer, "mem_v_proj", None) or m.layers[i].mixer.mem_in
        mp.weight = mp.weight * a.mem_scale
    d = Path(a.out) / name
    d.mkdir(parents=True, exist_ok=True)
    m.save_weights(str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps(c.to_dict(), indent=1))
    print(name, c.layer_types(), "readers", m.readers, "trained" if trained else "random")
