#!/usr/bin/env python3
"""setup/check_env.py — preflight. Run this before the forward pass.

Everything here is cheap and local. An `ImportError` or a `401 gated repo` an
hour into a job is a bad way to find out the environment is wrong, and every
one of these failures is knowable in advance.

    python setup/check_env.py
    python setup/check_env.py --model llama-3.1-8b --layers all

Exit code 0 = every REQUIRED check passed. Non-zero = at least one did not, and
the summary names which. Warnings never fail the run.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path

OK, WARN, FAIL = "  ok  ", " warn ", " FAIL "
_results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    _results.append((status, name, detail))
    print(f"[{status}] {name}" + (f"\n         {detail}" if detail else ""))


def check_python() -> None:
    v = sys.version_info
    s = f"{v.major}.{v.minor}.{v.micro} at {sys.executable}"
    record(OK if v >= (3, 9) else FAIL, "python >= 3.9", s)


def check_packages() -> None:
    required = {
        "numpy": "arrays everywhere",
        "scipy": "sparse matrices, the CSR graph",
        "torch": "the forward pass",
        "transformers": "loads the base model",
        "sae_lens": "loads the SAEs",
        "datasets": "streams the pile",
        "joblib": "parallelises the node-wise fit",
        "networkx": "Louvain modularity and maximal cliques in graph_analysis/",
        "zstandard": "the pile stream dies inside fsspec without it",
    }
    optional = {

        "tqdm": "progress bars",
        "igraph": "~50x faster degree-preserving rewiring null (networkx otherwise)",
    }
    for mod, why in required.items():
        try:
            m = importlib.import_module(mod)
            record(OK, f"import {mod}", f"{getattr(m, '__version__', '?')} — {why}")
        except Exception as e:
            record(FAIL, f"import {mod}", f"{type(e).__name__}: {e} — {why}")
    for mod, why in optional.items():
        try:
            importlib.import_module(mod)
            record(OK, f"import {mod} (optional)", why)
        except Exception:
            record(WARN, f"import {mod} (optional)", f"MISSING — {why}")


def check_gpu() -> None:
    try:
        import torch
    except Exception:
        record(WARN, "cuda", "torch not importable; skipping")
        return
    if not torch.cuda.is_available():
        record(WARN, "cuda",
               "no CUDA GPU visible. Fine for the fit and the analysis (CPU "
               "only) and for a gpt2-small dump (--device cpu/mps); the "
               "gemma/llama dumps want a CUDA GPU.")
        return
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        gib = p.total_memory / 1024 ** 3
        record(OK, f"cuda:{i}", f"{p.name}, {gib:.2f} GiB")


def check_hf_auth(model_id: str) -> None:
    """gemma and llama are gated: a cold cache without a token is a 401."""
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
           or (Path.home() / ".cache/huggingface/token").exists())
    if tok:
        record(OK, "huggingface auth", "token present")
    else:
        record(WARN, "huggingface auth",
               f"no HF_TOKEN and no cached token. {model_id} is a GATED repo: "
               "accept its license on the model page, then `huggingface-cli login`. "
               "A 401/403 at load time means the license was never accepted — "
               "that is not something a retry fixes.")


def check_cache_and_disk(out_dir: str, n_tokens: int, n_layers: int) -> None:
    hf = os.environ.get("HF_HOME") or os.environ.get("TRANSFORMERS_CACHE") \
        or str(Path.home() / ".cache/huggingface")
    record(OK, "hf cache", hf)
    # ~4.5 bytes/nnz (uint16 idx + fp16 val + framing), ~88 nnz per token per
    # layer measured on gemma-2-2b/16k (other models differ; see
    # model_registry.dump_sizing). One layer at 2M tokens is ~0.8 GB.
    est_gb = n_tokens * 88 * n_layers * 4.47 / 1024 ** 3
    try:
        free = shutil.disk_usage(Path(out_dir).parent if Path(out_dir).parent.exists()
                                 else ".").free / 1024 ** 3
        status = OK if free > 3 * est_gb else WARN
        record(status, "disk for the dump",
               f"~{est_gb:.2f} GiB needed for {n_tokens:,} tokens x {n_layers} layer(s); "
               f"{free:.1f} GiB free")
    except Exception as e:
        record(WARN, "disk for the dump", str(e))


def check_registry(model_size: str, sae_width: str) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import model_registry as R
        spec = R.get(model_size)
    except Exception as e:
        record(FAIL, "model registry", f"{type(e).__name__}: {e}")
        return
    record(OK, "model registry",
           f"key={spec.key} d_model={spec.d_model} widths={sorted(spec.widths)} "
           f"center_resid={spec.center_resid} arch={spec.arch}")
    if sae_width not in spec.widths:
        record(FAIL, "sae width",
               f"{sae_width!r} not available for {spec.key}; have {sorted(spec.widths)}")
    else:
        record(OK, "sae width", f"{sae_width} available")
    if spec.center_resid:
        record(WARN, "activation centering",
               f"{spec.key}'s SAEs were trained on CENTERED residuals. The dump "
               "handles this, but any activation you compute outside it must centre "
               "too or the codes are wrong (not noisy — wrong).")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "gemma-2-2b"))
    ap.add_argument("--sae_width", default=os.environ.get("SAE_WIDTH") or None)
    ap.add_argument("--n_tokens", type=int,
                    default=int(os.environ.get("N_TOKENS", 2_000_000)))
    ap.add_argument("--layers", default=os.environ.get("DUMP_LAYERS")
                    or os.environ.get("LAYER", "12"))
    ap.add_argument("--out_dir", default=os.environ.get("ACTS_DIR", "results/acts"))
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import model_registry as R
    try:
        _spec = R.get(args.model)
        args.sae_width = args.sae_width or sorted(_spec.widths)[0]
        n_layers = _spec.n_layers if args.layers == "all" else len(args.layers.split(","))
    except Exception:
        args.sae_width = args.sae_width or "?"
        n_layers = 1

    print("=" * 72)
    print(f"PREFLIGHT  model={args.model}  sae_width={args.sae_width}  "
          f"layers={args.layers}  n_tokens={args.n_tokens:,}")
    print("=" * 72)
    check_python()
    check_packages()
    check_registry(args.model, args.sae_width)
    check_gpu()
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import model_registry as R
        check_hf_auth(R.get(args.model).hf_model_id)
    except Exception:
        check_hf_auth("the base model")
    check_cache_and_disk(args.out_dir, args.n_tokens, n_layers)

    n_fail = sum(1 for s, _, _ in _results if s == FAIL)
    n_warn = sum(1 for s, _, _ in _results if s == WARN)
    print("=" * 72)
    print(f"{len(_results)} checks: {len(_results) - n_fail - n_warn} ok, "
          f"{n_warn} warning(s), {n_fail} failure(s)")
    if n_fail:
        print("\nFAILED:")
        for s, name, detail in _results:
            if s == FAIL:
                print(f"  - {name}: {detail}")
        print("\nFix these before running the dump.")
    else:
        print("\nREADY. Next: python setup/fetch_models.py  (warms the HF cache "
              "before the forward pass)")
    print("=" * 72)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
