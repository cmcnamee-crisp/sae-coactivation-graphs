#!/usr/bin/env python3
"""setup/fetch_models.py — download the model and the SAE into the HF cache,
with a log of exactly what landed. Run it before the forward pass, on a
machine with network access.

WHY THIS IS A SEPARATE STEP
---------------------------
On a cluster, compute nodes often have no outbound network, and where they do,
a cold download inside a GPU allocation spends GPU-hours on bandwidth. Warming
the cache first makes the dump cache-only. It also moves the one failure that a
retry cannot fix -- a gated-repo 401 -- to a cheap place.

    python setup/fetch_models.py                       # from config.sh defaults
    python setup/fetch_models.py --model gemma-2-2b --layers 12
    python setup/fetch_models.py --model gemma-2-2b --layers all   # all 26 SAEs

*** A 401 OR 403 MEANS THE LICENSE WAS NOT ACCEPTED. *** Open the model page,
accept, `huggingface-cli login`. Retrying without that changes nothing.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger("fetch")


def _gb(p: Path) -> float:
    if not p.exists():
        return 0.0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1024 ** 3


def main() -> int:
    import model_registry as R

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "gemma-2-2b"))
    ap.add_argument("--sae_width", default=os.environ.get("SAE_WIDTH") or None,
                    help="default: the registry's width for this model")
    ap.add_argument("--layers", default=os.environ.get("DUMP_LAYERS")
                    or os.environ.get("LAYER", "12"),
                    help='"all" or a comma list, e.g. "14" or "10,14,20"')
    ap.add_argument("--manifest", default="setup/fetch_manifest.json")
    args = ap.parse_args()

    spec = R.get(args.model)
    args.sae_width = args.sae_width or sorted(spec.widths)[0]
    model_id, sae_release = spec.hf_model_id, sae_release(args.sae_width)
    layers = list(range(spec.n_layers)) if args.layers == "all" \
        else [int(x) for x in args.layers.split(",")]

    cache = Path(os.environ.get("HF_HOME")
                 or os.environ.get("TRANSFORMERS_CACHE")
                 or Path.home() / ".cache/huggingface")

    log.info("=" * 72)
    log.info("model      %s", model_id)
    log.info("sae        %s  width=%s", sae_release, args.sae_width)
    log.info("layers     %s", layers if len(layers) <= 8 else
             f"{layers[0]}..{layers[-1]} ({len(layers)})")
    log.info("hf cache   %s  (currently %.2f GiB)", cache, _gb(cache))
    log.info("=" * 72)

    record: dict = {"model_id": model_id, "sae_release": sae_release,
                    "sae_width": args.sae_width, "layers": layers,
                    "d_model": spec.d_model, "arch": spec.arch,
                    "center_resid": spec.center_resid, "items": []}

    # ── the base model ───────────────────────────────────────────────────────
    t0 = time.time()
    log.info("fetching base model %s ...", model_id)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        AutoTokenizer.from_pretrained(model_id)
        AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto",
                                             device_map=None, low_cpu_mem_usage=True)
    except Exception as e:
        msg = str(e)
        log.error("FAILED to fetch %s: %s", model_id, msg)
        if "401" in msg or "403" in msg or "gated" in msg.lower():
            log.error("")
            log.error("  This is a LICENSE problem, not a network problem.")
            log.error("  Open https://huggingface.co/%s, accept the license,", model_id)
            log.error("  then run `huggingface-cli login`. STOP and do that now.")
        return 1
    dt = time.time() - t0
    log.info("  base model ok in %.0fs", dt)
    record["items"].append({"kind": "model", "id": model_id, "seconds": round(dt, 1)})

    # ── the SAEs, one per layer ──────────────────────────────────────────────
    from sae_lens import SAE
    for i, L in enumerate(layers):
        sae_id = spec.sae_id(L, args.sae_width)
        t0 = time.time()
        try:
            sae = SAE.from_pretrained(sae_release, sae_id)
            sae = sae[0] if isinstance(sae, tuple) else sae
        except Exception as e:
            log.error("FAILED layer %d (%s): %s", L, sae_id, e)
            return 1
        dt = time.time() - t0
        d_in = int(getattr(sae.cfg, "d_in", -1))
        d_sae = int(getattr(sae.cfg, "d_sae", -1))
        log.info("  [%2d/%2d] layer %-3d %-42s d_in=%d d_sae=%d  %.0fs",
                 i + 1, len(layers), L, sae_id, d_in, d_sae, dt)
        if d_in != spec.d_model:
            log.error("    d_in %d != model d_model %d — wrong SAE for this model",
                      d_in, spec.d_model)
            return 1
        record["items"].append({"kind": "sae", "layer": L, "id": sae_id,
                                "d_in": d_in, "d_sae": d_sae, "seconds": round(dt, 1)})
        del sae

    log.info("=" * 72)
    log.info("cache now %.2f GiB", _gb(cache))
    out = Path(args.manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))
    log.info("wrote %s", out)
    log.info("")
    log.info("NEXT: sanity-check the GPU memory budget WITHOUT touching the pile:")
    log.info("    python setup/dump_sparse_acts.py --check_saes --model %s "
             "--sae_width %s --layers %s", spec.key, args.sae_width, args.layers)
    log.info("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
