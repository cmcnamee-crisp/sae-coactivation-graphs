"""dump_sparse_acts.py — ONE forward pass -> sparse SAE codes for every requested
layer (see sparse_acts.py for the on-disk format).

    python setup/dump_sparse_acts.py --model gemma-2-2b --layers all \
        --n_tokens 2000000 --out_dir results/acts_gemma-2-2b_pile
    python setup/dump_sparse_acts.py --model gpt2-small --layers 6 \
        --n_tokens 200000 --device cpu --out_dir results/acts_gpt2-small_pile
    python setup/dump_sparse_acts.py --check_saes --model gemma-2-2b --layers all
    python setup/dump_sparse_acts.py --smoke      # tiny synthetic, no GPU, no hub

WHAT IS HELD FIXED (and is what the paper's graphs were built on)
  * corpus      monology/pile-uncopyrighted, `train`, streamed in its native
                order with no shuffle and no seed: row N is the same text on
                every run, which is also what makes resume exact
  * sequences   one per document, truncated to MAX_SEQ_LEN = 128 tokens
  * BOS         dropped: h = resid[l][0, 1:]
  * hook        resid_post of block l on every model (see model_registry.py)
  * codes       z = sae.encode(h), and a feature fires iff z > 0
  * stopping    at the end of the document that crosses --n_tokens, so a run
                overshoots by < 128 tokens (2,000,054 for gemma at 2M)

WHY ONE PASS FOR ALL LAYERS. Model and every requested SAE stay resident, so
the corpus is read exactly once however many layers are dumped. On gemma-2-2b
that is ~4.9 GiB of model plus 26 x 16k SAEs held ENCODER-ONLY (see
`_encoder_only`): this script never decodes, and W_dec is half of every SAE.

MEMORY IS CHECKED BEFORE THE CORPUS IS TOUCHED. `--check_saes` loads everything,
reports residency and exits in about a minute. Leave real headroom: the CUDA
context (0.3-0.6 GiB) does not appear in torch.cuda.memory_allocated(), so a
configuration that "fits by 0.1 GiB" does not fit.

SIZE ON DISK. Only nonzero codes are stored, as uint16 index + fp16 value
(~4.5 bytes per nonzero, framing included). gemma-2-2b/16k fires ~88 features
per token per layer, so 2M tokens x 26 layers is ~20 GB.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

import model_registry as MR
from sparse_acts import MAX_N_FEATURES, N_FEATURES, ShardWriter

try:                                # optional: --smoke is numpy-only
    import torch
except ImportError:                 # pragma: no cover
    torch = None

MAX_SEQ_LEN = 128
LOG_EVERY = 25_000
# Retained so the smoke path and any caller that imports it keep working; the
# real layer count now comes from model_registry, which covers gpt-2 and llama
# as well. tests/test_model_registry.py::test_1 asserts they still agree.
N_LAYERS = {"2b": 26, "9b": 42}

logging.basicConfig(format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)


# How many raw pile rows we have walked, and how many survived --pile_subset.
# Module-level because the generator is consumed in two places and the manifest
# needs the acceptance rate for provenance.
PILE_SEEN = 0
PILE_KEPT = 0


def iter_pile_sentences(skip: int = 0, subset: str | None = None):
    """The pile stream, optionally fast-forwarded past `skip` rows and
    optionally restricted to one pile component.

    *** RESUME DEPENDS ON THIS BEING DETERMINISTIC. *** No shuffle, no seed, a
    fixed split of a fixed dataset: row N is the same text on every run, so a
    preempted job that recorded "I consumed 41,230 rows" can skip exactly that
    many and continue with the next token it would have seen. If a shuffle is
    ever added here, resume becomes silently wrong rather than broken — the
    dump would just contain a different corpus than its manifest claims.

    *** `skip` COUNTS RAW ROWS, NOT KEPT ROWS. *** The filter is applied after
    the skip, so resume stays exact under a subset: the checkpoint records how
    many rows were *consumed from the stream*, which is the only quantity that
    identifies a position in a deterministic stream. Counting kept rows instead
    would make the resume point depend on the filter, and changing the filter
    would silently resume somewhere else.

    `subset` matches `meta.pile_set_name` case-insensitively ("FreeLaw",
    "Github", "PubMed Central", ...). A row whose meta is missing the field is
    dropped, never kept: a silent pass-through would mix components into a
    corpus whose manifest claims one.
    """
    global PILE_SEEN, PILE_KEPT
    from datasets import load_dataset
    ds = load_dataset("monology/pile-uncopyrighted", split="train",
                      streaming=True)
    if skip:
        try:
            ds = ds.skip(skip)          # server/iterator-side where supported
            skip = 0
        except AttributeError:
            pass                        # fall through to the manual drain
    want = subset.strip().lower() if subset else None
    n = 0
    for row in ds:
        if n < skip:
            n += 1
            continue
        PILE_SEEN += 1
        if want is not None:
            meta = row.get("meta") or {}
            name = meta.get("pile_set_name")
            if not isinstance(name, str) or name.strip().lower() != want:
                continue
        PILE_KEPT += 1
        yield row["text"]


CKPT = "_resume.json"


def _ckpt_identity(args, sae_release: str, n_feat: int, layers) -> dict:
    """What must match for a checkpoint to be resumable INTO this run.

    Deliberately not a hash of everything: --n_tokens may legitimately grow
    (resume a 2M run toward 4M) and the log level is nobody's business. These
    are the fields where a mismatch means the shards on disk were produced by a
    different experiment, and continuing would interleave two dumps into one
    directory with a manifest describing only the second.
    """
    # pile_subset IS part of the identity. The checkpoint stores a count of raw
    # stream rows, so resuming a FreeLaw run from an unfiltered checkpoint would
    # skip to the right stream position and then keep only legal text from there
    # on -- producing one directory holding two different corpora under a
    # manifest that names one. That is the exact failure mode this guard exists
    # for, and it is invisible in the output.
    return dict(model_size=args.model_size, sae_width=args.sae_width,
                sae_release=sae_release, n_features=int(n_feat),
                sae_dtype=args.sae_dtype, keep_decoder=bool(args.keep_decoder),
                shard_tokens=int(args.shard_tokens),
                pile_subset=(args.pile_subset or None),
                layers=[int(x) for x in layers])


def _read_ckpt(out_dir: Path, ident: dict):
    """The resumable checkpoint, or None — with the REASON logged, not swallowed."""
    p = Path(out_dir) / CKPT
    if not p.exists():
        return None
    try:
        c = json.loads(p.read_text())
    except Exception as e:                       # noqa: BLE001
        log.warning("checkpoint unreadable (%s) -> starting over", type(e).__name__)
        return None
    for k, v in ident.items():
        if c.get("identity", {}).get(k) != v:
            log.warning("checkpoint identity mismatch on `%s` (%r on disk vs "
                        "%r now) -> NOT resuming", k,
                        c.get("identity", {}).get(k), v)
            return None
    return c


def _write_ckpt(out_dir: Path, ident: dict, shard_id: int, n_tok: int,
                n_sent: int, shard_rows: list) -> None:
    """Written at EVERY flush, atomically, together with the stats.

    Atomic because a preemption signal can land mid-write, and a truncated
    checkpoint next to valid shards is worse than no checkpoint: it would send
    the resume to the wrong stream position.
    """
    p = Path(out_dir) / CKPT
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(
        identity=ident, shard_id=int(shard_id), n_tokens=int(n_tok),
        n_sentences=int(n_sent), shard_rows=[int(r) for r in shard_rows],
        updated=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2))
    os.replace(tmp, p)


WIDTHS = {"16k": 16_384, "65k": 65_536}


def _guard_out_dir(out_dir, n_feat, sae_release, args) -> None:
    """Refuse to write a dump into a directory holding a different one.

    *** THIS IS THE ANTI-CLASH GUARD, AND IT EXISTS BECAUSE THE FAILURE IS
    *** SILENT. ***
    A 65k dump written into `results/acts_2b_pile/` would overwrite
    `manifest.json` with a new width while leaving every 16k `shard*_l*.npz`
    and `stats_l*.npz` in place. Nothing errors. Readers would then take
    n_features=65536 from the manifest and reinterpret the old 16k shards —
    wrong alive masks, wrong global ids, plausible-looking numbers throughout.
    The same trap exists in a narrower form (a new LAYER overwriting the
    manifest).

    So: a directory may hold exactly one (width, n_tokens-scale, release). If it
    already holds a different one, stop and name the directory to use instead.
    Resuming or extending a dump of the SAME width is unaffected.
    """
    man_path = Path(out_dir) / "manifest.json"
    if not man_path.exists():
        return
    try:
        with open(man_path) as f:
            man = json.load(f)
    except Exception:
        return                      # unreadable: treat as absent, will be rewritten
    prev = int(man.get("n_features_per_layer", 16_384))
    if prev != n_feat:
        prev_w = man.get("sae_width", f"{prev // 1024}k")
        raise SystemExit(
            f"REFUSING TO WRITE A width_{args.sae_width} DUMP INTO {out_dir}\n"
            f"  that directory already holds a width_{prev_w} dump "
            f"({prev} features/layer).\n"
            f"  Overwriting its manifest would leave the old shards in place "
            f"and make every\n"
            f"  reader reinterpret them at the new width — silently, with no "
            f"error anywhere.\n"
            f"  Use a separate tree, e.g. "
            f"--out_dir results/acts_{args.model_size}_pile_{args.sae_width}")
    prev_rel = man.get("sae_release")
    if prev_rel and prev_rel != sae_release:
        raise SystemExit(
            f"REFUSING: {out_dir} holds a dump from release '{prev_rel}', not "
            f"'{sae_release}'. Use a separate --out_dir.")


def _encoder_only(sae) -> int:
    """Free an SAE's decoder. Returns the PARAMETER COUNT dropped.

    Count, not bytes, deliberately: the trim runs on the CPU at whatever dtype
    HF shipped (fp32 for GemmaScope), but what the caller wants to report is
    what those parameters would have cost ON THE CARD at --sae_dtype. Returning
    bytes made the log say "14.64 GiB of decoder never loaded" for a card that
    only ever saves 7.32 GiB -- the kind of off-by-a-dtype that gets quoted back
    at you three weeks later.

    THIS SCRIPT NEVER DECODES. The whole output is `sae.encode(h)`, thresholded
    to a sparse index list; `W_dec` is d_model x width -- exactly half of every
    SAE's parameters -- and is dead weight on the card from load to exit. At
    width_65k on gemma-2-2b (d_model 2304) that is 0.281 GiB per layer in bf16,
    7.31 GiB across 26 -- taking the job from 19.49 GiB to 12.18 GiB, which is
    the difference between fitting a 20 GB card and not.

    *** b_dec IS KEPT. *** sae_lens subtracts it from the input inside encode
    when cfg.apply_b_dec_to_input is set, so it is on the encode path; it is
    also 2304 numbers, which is nothing.

    *** THE DROP IS VERIFIED, NOT ASSUMED. *** encode() is run on a fixed
    random probe before and after, and compared BITWISE. A sae_lens version
    whose encode path touches W_dec (a decoder-norm fold, say) fails here, at
    load, with the decoder restored -- rather than silently poisoning a
    24-hour, 26-layer dump whose corruption would only show up as a wrong
    Ising graph weeks later.
    """
    W = getattr(sae, "W_dec", None)
    if W is None:
        return 0
    dropped = W.numel()
    d_in = sae.W_enc.shape[0]
    g = torch.Generator().manual_seed(20260911)
    probe = torch.randn(8, d_in, generator=g).to(
        device=sae.W_enc.device, dtype=torch.float32)
    with torch.no_grad():
        before = sae.encode(probe).clone()
        sae.W_dec = None                      # nn.Module allows a None param
        try:
            after = sae.encode(probe)
        except Exception as e:                # noqa: BLE001 - re-raised below
            sae.W_dec = W
            raise RuntimeError(
                "sae.encode() needs W_dec in this sae_lens version, so the "
                "encoder-only trim is not safe here. Re-run with "
                "--keep_decoder (and size the GPU for the full SAEs: 14.62 "
                f"GiB at 65k/bf16). Underlying error: {e!r}") from e
        if not torch.equal(before, after):
            sae.W_dec = W
            raise RuntimeError(
                "dropping W_dec CHANGED encode() output -- refusing to "
                "continue. Re-run with --keep_decoder.")
    del W, probe, before, after
    return dropped


def _real_activation_probe(model, tok, spec, layers, device, n_sent: int = 8):
    """A few hundred REAL residual vectors per probe layer, both ways.

    Random Gaussians cannot test a centering or normalisation mismatch: a
    standard normal is already near mean-zero along d_model, so an SAE that
    needs centered input scores about the same on it either way. The check has
    to run on real text.

    Returns {layer: {"raw": (N, d_model) fp32, "centered": same}} on the CPU.
    """
    want = {layers[0], layers[-1]}
    cache: dict[int, list] = {l: [] for l in want}
    handles = []
    for l in want:
        def mk(l):
            def hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                cache[l].append(h[0, 1:].detach().float().cpu())
            return hook
        handles.append(spec.blocks(model)[l].register_forward_hook(mk(l)))
    try:
        n = 0
        for text in iter_pile_sentences(subset=args.pile_subset):
            ids = tok(text, return_tensors="pt", truncation=True,
                      max_length=MAX_SEQ_LEN).input_ids.to(device)
            if ids.shape[1] < 2:
                continue
            with torch.no_grad():
                model(ids)
            n += 1
            if n >= n_sent:
                break
    finally:
        for h in handles:
            h.remove()
    out = {}
    for l in want:
        x = torch.cat(cache[l], 0)
        out[l] = {"raw": x, "centered": x - x.mean(-1, keepdim=True)}
    return out


def _recon_report(sae, acts, spec, sae_dtype) -> dict:
    """Explained variance and L0, computed BOTH centered and uncentered.

    *** THIS IS THE GATE THAT CATCHES A WRONG center_resid. *** The releases
    publish an expected_var_explained (0.999 for gpt2-small-res-jb). Feed an SAE
    the activations it was NOT trained on and reconstruction collapses, while
    L0 and the firing pattern still look superficially plausible — which is
    exactly the failure that would otherwise survive all the way to a finished
    Ising graph over the wrong events.

    Needs W_dec, so it MUST run before _encoder_only.
    """
    def ev_l0(x):
        with torch.no_grad():
            xs = x.to(device=sae.W_enc.device, dtype=sae_dtype)
            z = sae.encode(xs)
            xh = sae.decode(z).float()
            xf = x.float()
            num = (xf - xh).pow(2).sum()
            den = (xf - xf.mean(0, keepdim=True)).pow(2).sum()
            return (1.0 - (num / den)).item(), (z > 0).float().sum(-1).mean().item()

    ev_c, l0_c = ev_l0(acts["centered"])
    ev_r, l0_r = ev_l0(acts["raw"])
    used, other = (("centered", ev_c, l0_c), ("raw", ev_r, l0_r)) \
        if spec.center_resid else (("raw", ev_r, l0_r), ("centered", ev_c, l0_c))
    return dict(used=used[0], ev_used=used[1], l0_used=used[2],
                other=other[0], ev_other=other[1], l0_other=other[2],
                n=int(acts["raw"].shape[0]))


def run(args):
    if torch is None:
        raise SystemExit("torch required for the real dump (--smoke is "
                         "numpy-only)")
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and not args.allow_cpu:
            raise SystemExit("no CUDA GPU visible; pass --device cpu (or "
                             "--device mps on Apple silicon) to run anyway")
    else:
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda but no CUDA GPU is visible")
        if device == "mps" and not torch.backends.mps.is_available():
            raise SystemExit("--device mps but MPS is not available")
    log.info("device: %s", device)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sae_lens import SAE

    # ── WHICH MODEL ───────────────────────────────────────────────────────
    # Everything model-specific comes from model_registry, so that adding a
    # model is a table entry rather than four scattered f-strings. The gemma
    # entries reproduce the original hard-coded strings byte for byte.
    spec = MR.get(args.model or args.model_size)
    # The manifest and the resume identity record args.model_size. With
    # --model it would otherwise keep its "2b" default and label, say, a
    # gpt2-small dump as gemma. Record the resolved registry key instead.
    args.model_size = spec.key
    model_id = spec.hf_model_id
    layers = (list(range(spec.n_layers)) if args.layers == "all"
              else sorted({int(x) for x in args.layers.split(",")}))
    bad = [l for l in layers if not 0 <= l < spec.n_layers]
    if bad:
        raise SystemExit(f"{spec.key} has {spec.n_layers} layers "
                         f"(0-{spec.n_layers - 1}); got {bad}")
    width = args.sae_width or sorted(spec.widths)[0]
    n_feat = spec.n_features(width, layers=layers)   # refuses >uint16, and
                                                     # refuses a part-coverage
                                                     # width on the wrong layers
    sae_release = spec.sae_release(width)
    args.sae_width = width                # the manifest and ckpt identity read
                                          # this back; keep them consistent

    # Three-way HF split: the model may be cache-only (HF_MODEL_LOCAL_ONLY=1); pile +
    # SAEs over the wire anonymously. No global HF_HUB_OFFLINE (kills datasets).
    local_only = os.environ.get("HF_MODEL_LOCAL_ONLY") == "1"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=getattr(torch, spec.model_dtype),
        local_files_only=local_only).to(device).eval()

    # *** THE CENTERING STEP, AND WHY IT IS NOT OPTIONAL FOR GPT-2. ***
    # `gpt2-small-res-jb` is published with config_overrides
    # {'model_from_pretrained_kwargs': {'center_writing_weights': True}} — those
    # SAEs were trained on TransformerLens activations whose residual stream is
    # mean-zero along d_model. Raw HuggingFace residuals are not. LayerNorm
    # removes that mean immediately, so the difference is invisible to the model
    # and to every test OF the model, but an SAE reading the residual stream
    # directly is then off-distribution, quietly, with plausible-looking output.
    # Centering the stream == centering every write into it, because the stream
    # IS the sum of those writes. GemmaScope and Llama Scope carry no such
    # override, so this is a no-op for them and the existing dumps are unchanged.
    # --check_saes MEASURES this both ways rather than trusting the flag.
    def _center(h):
        return h - h.mean(-1, keepdim=True) if spec.center_resid else h

    log.info("[model] %s  %d layers  d_model=%d  dtype=%s  center_resid=%s",
             spec.key, spec.n_layers, spec.d_model, spec.model_dtype,
             spec.center_resid)
    if spec.d_model != model.config.hidden_size:
        raise SystemExit(
            f"registry says {spec.key} has d_model={spec.d_model} but the "
            f"loaded config says {model.config.hidden_size}. One of them is "
            f"wrong and the SAE shapes depend on it.")

    # ── SAE dtype: bf16, and this is a memory requirement, not a preference ──
    # gemma-2-2b has d_model = 2304, so one SAE is 2 * 2304 * width parameters.
    # All 26 are resident at once (that is the whole point of the single pass).
    # Totals for 26 layers, in GiB, full / encoder-only:
    #                    bf16                    fp32
    #       16k     3.66 / 1.83 GiB        7.31 /  3.66 GiB
    #       65k    14.62 / 7.32 GiB       29.25 / 14.64 GiB
    # Add ~4.86 GiB for the model itself. Only ONE of those six numbers fails
    # to fit a 40 GB A100 (65k/fp32/full). The paper's graphs use 16k/fp32/
    # encoder-only: ~8.5 GiB in all for gemma-2-2b, ~26 GiB for gemma-2-9b.
    #
    # *** fp32 IS THE DEFAULT, AND THAT IS A SCIENTIFIC CHOICE. ***
    # sae_lens `SAE.process_sae_in` opens with `sae_in.to(self.dtype)`, so the
    # SAE's weight dtype is ALSO the dtype the encode runs in -- the `h.float()`
    # in the loop below buys nothing. At bf16 the matmul, the bias, and the
    # `hidden_pre > threshold` JumpReLU comparison are all bf16, so a feature
    # sitting within bf16 rounding of its threshold FIRES OR DOES NOT FIRE
    # differently. That is not a rounding difference in a magnitude; it changes
    # the binary event matrix the entire Ising construction is built on.
    #
    # Every result in the paper rests on an fp32 dump. A bf16 dump is therefore
    # not comparable to them, and the memory it saves is memory the decoder
    # drop already saved.
    # bf16 remains available and is a fine choice for a throughput experiment
    # that is not going to be compared to anything.
    sae_dtype = torch.bfloat16 if args.sae_dtype == "bf16" else torch.float32
    log.info("loading %d SAEs: width_%s, %s%s", len(layers), args.sae_width,
             args.sae_dtype, "" if args.keep_decoder else ", encoder-only")

    # ── WILL THIS EVEN FIT? ASK BEFORE SPENDING AN HOUR LOADING. ───────────
    # Discovering the card is too small by OOMing on the 26th SAE wastes the
    # whole model load (and, on a shared machine, the queue wait). Compute it.
    if device == "cuda":
        free_b, _total_b = torch.cuda.mem_get_info()      # model already resident
        d_in = model.config.hidden_size
        per_sae = ((2 if args.keep_decoder else 1) * d_in * n_feat
                   + 2 * n_feat + d_in)
        itemsize = torch.empty(0, dtype=sae_dtype).element_size()
        need_b = len(layers) * per_sae * itemsize
        # 1.5 GiB of slack: the CUDA context does NOT appear in these numbers,
        # plus activations and allocator fragmentation. A run with 0.13 GiB of
        # nominal headroom dies anyway -- that is why this slack is not 0.
        SLACK_B = int(1.5 * 1024 ** 3)
        log.info("SAEs need %.2f GiB (%s, %s); %.2f GiB free on card",
                 need_b / 1024 ** 3, args.sae_dtype,
                 "with decoders" if args.keep_decoder else "encoder-only",
                 free_b / 1024 ** 3)
        if need_b + SLACK_B > free_b:
            raise SystemExit(
                "\nREFUSING TO START: this card is too small.\n"
                f"  need {need_b / 1024**3:.2f} GiB of SAE + "
                f"{SLACK_B / 1024**3:.2f} GiB slack, have "
                f"{free_b / 1024**3:.2f} GiB free.\n"
                "  Use a larger GPU, dump fewer layers per run (--layers), or\n"
                "  on a SLURM cluster request a specific card type with --gres.")

    # Loaded ONE AT A TIME, and trimmed ON THE CPU BEFORE the transfer, so
    # (a) the GPU peak is (kept so far) + one ENCODER rather than 26 full SAEs,
    # and (b) 7.3 GiB of decoder never crosses PCIe to be freed on arrival. A
    # dict comprehension would have built all 26 decoders on the card before
    # anything was released and peaked at exactly the number we are avoiding.
    # If --check_saes is on we need REAL activations, and we need them while the
    # decoders still exist, because the reconstruction check is the only thing
    # that can catch a centering or normalisation mismatch. Collected here, once,
    # before any SAE is loaded or trimmed.
    probe_acts = _real_activation_probe(model, tok, spec, layers, device) \
        if args.check_saes else None

    saes, dropped = {}, 0
    recon = {}
    for l in layers:
        s = SAE.from_pretrained(release=sae_release,
                                sae_id=spec.sae_id(l, width))[0]
        if probe_acts is not None and l in (layers[0], layers[-1]):
            recon[l] = _recon_report(s, probe_acts[l], spec, sae_dtype)
        if not args.keep_decoder:
            dropped += _encoder_only(s)        # on CPU, before the transfer
        saes[l] = s.to(device=device, dtype=sae_dtype)
    if device == "cuda":
        torch.cuda.empty_cache()
        itemsize = torch.empty(0, dtype=sae_dtype).element_size()
        log.info("resident: %.2f GiB on card | decoders dropped: %.0fM params "
                 "= %.2f GiB of card never used",
                 torch.cuda.memory_allocated() / 1024 ** 3, dropped / 1e6,
                 dropped * itemsize / 1024 ** 3)

    if args.check_saes:
        # Everything that competes for the card is now resident: the model and
        # every SAE. This is the number to read before committing 24 hours.
        n_par = sum(sum(q.numel() for q in x.parameters()) for x in saes.values())
        log.info("[check] %d SAEs x width_%s, %s, decoders %s: %.1fM params",
                 len(saes), args.sae_width, args.sae_dtype,
                 "kept" if args.keep_decoder else "dropped", n_par / 1e6)
        if device == "cuda":
            torch.cuda.synchronize()
            free_b, total_b = torch.cuda.mem_get_info()
            log.info("[check] model + SAEs resident: %.2f GB allocated, "
                     "%.2f GB reserved | card %.2f GB total, %.2f GB free",
                     torch.cuda.memory_allocated() / 1024 ** 3,
                     torch.cuda.memory_reserved() / 1024 ** 3,
                     total_b / 1024 ** 3, free_b / 1024 ** 3)
            log.info("[check] headroom for activations: %.2f GB "
                     "(one batch of %d tokens x %d features is %.0f MB)",
                     free_b / 1024 ** 3, MAX_SEQ_LEN, n_feat,
                     MAX_SEQ_LEN * n_feat * 2 / 1024 ** 2)
        # THE ROUND TRIP. --check_saes used to stop at "the weights are
        # resident", which is exactly the question that was NOT in doubt. A run
        # died on `encode(...).cpu().numpy()` -- numpy has no
        # bfloat16 -- a full queue wait and model load after a preflight that
        # had reported everything fine. So the check now runs the real
        # expression from the inner loop, on the first and last layer.
        probe = torch.randn(4, model.config.hidden_size, device=device,
                            dtype=torch.float32)
        for l in (layers[0], layers[-1]):
            with torch.no_grad():
                z = saes[l].encode(probe.float()).float().cpu().numpy()
            assert z.shape == (4, n_feat), z.shape
            log.info("[check] layer %d encode -> numpy OK: %s %s, %.1f%% "
                     "nonzero", l, z.shape, z.dtype, 100 * (z > 0).mean())

        # ── THE RECONSTRUCTION GATE ───────────────────────────────────────
        # Residency and a numpy round trip say the weights are there. They say
        # nothing about whether we are feeding the SAE the activations it was
        # trained on. This does, and it does it by MEASURING both options.
        bad = []
        for l, r in sorted(recon.items()):
            log.info("[check] layer %2d recon on %d real tokens: "
                     "%s EV=%.4f L0=%.1f   |   %s EV=%.4f L0=%.1f   "
                     "(using %s, center_resid=%s)",
                     l, r["n"], r["used"], r["ev_used"], r["l0_used"],
                     r["other"], r["ev_other"], r["l0_other"],
                     r["used"], spec.center_resid)
            if r["ev_used"] < 0.5:
                bad.append(f"layer {l}: EV {r['ev_used']:.4f} on the "
                           f"{r['used']} activations we would dump")
            elif r["ev_other"] > r["ev_used"] + 0.02:
                bad.append(
                    f"layer {l}: the {r['other']} activations reconstruct "
                    f"BETTER ({r['ev_other']:.4f} vs {r['ev_used']:.4f}) — "
                    f"center_resid={spec.center_resid} looks wrong for "
                    f"{sae_release}")
        if bad:
            raise SystemExit(
                "\nREFUSING: the SAEs do not reconstruct the activations this "
                "dump would feed them.\n  " + "\n  ".join(bad) +
                f"\n\n  Flip center_resid for '{spec.key}' in "
                f"model_registry.py, or check the hook site "
                f"(blocks_attr={spec.blocks_attr!r}, sae_id "
                f"{spec.sae_id(layers[0], width)!r}).\n"
                "  Nothing was written.")
        if recon:
            log.info("[check] reconstruction OK on %d layer(s)", len(recon))

        log.info("[check] OK -- exiting before touching the pile or %s",
                 args.out_dir)
        return

    out_dir = Path(args.out_dir)
    _guard_out_dir(out_dir, n_feat, sae_release, args)
    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {l: ShardWriter(out_dir, l, n_features=n_feat) for l in layers}

    # ── RESUME ────────────────────────────────────────────────────────────
    # A gemma-2-9b dump is a long job, and on a shared cluster it may be
    # preempted, so "start over on interruption" is not an option.
    # State is resumable because (a) the pile stream is deterministic, so a row
    # count is a seek position, and (b) every stats accumulator is a plain
    # running sum. Both are written at every shard flush, so a resume lands on
    # a shard boundary with nothing half-done.
    ident = _ckpt_identity(args, sae_release, n_feat, layers)
    ck = None if args.restart else _read_ckpt(out_dir, ident)
    shard_rows: list[int] = []
    shard_id0, n_tok0, n_sent0 = 0, 0, 0
    if ck:
        shard_id0 = int(ck["shard_id"])
        n_tok0 = int(ck["n_tokens"])
        n_sent0 = int(ck["n_sentences"])
        shard_rows = list(ck.get("shard_rows", []))
        # The shards on disk must agree with the checkpoint, or the two came
        # from different runs. Trust the FILES: they are what a reader sees.
        have = len(list(out_dir.glob(f"shard*_l{layers[0]:02d}.npz")))
        if have != shard_id0:
            raise SystemExit(
                f"\nCHECKPOINT DISAGREES WITH DISK: {CKPT} says {shard_id0} "
                f"shards, layer {layers[0]} has {have}.\n"
                f"  This directory holds two runs' output. Either delete "
                f"{out_dir} and start clean,\n  or pass --restart to overwrite "
                f"from shard 0.")
        for l in layers:
            if not writers[l].restore_stats():
                raise SystemExit(
                    f"\nRESUMING but stats_l{l:02d}.npz is missing. The stats "
                    f"are running sums and cannot be\n  reconstructed from the "
                    f"shards. Use --restart.")
        log.info("RESUMING: %d shards, %d tokens done, skipping %d pile rows",
                 shard_id0, n_tok0, n_sent0)
    elif any(out_dir.glob("shard*.npz")):
        log.warning("shards present but no usable checkpoint -> they will be "
                    "OVERWRITTEN from shard 0")

    resid: dict[int, torch.Tensor] = {}
    handles = []
    for l in layers:
        def mk(l):
            def hook(_m, _i, out):
                resid[l] = out[0] if isinstance(out, tuple) else out
            return hook
        handles.append(spec.blocks(model)[l].register_forward_hook(mk(l)))

    shard_id, since_flush, n_tok, last = shard_id0, 0, n_tok0, n_tok0
    n_sent, tok0 = n_sent0, n_tok0
    t0 = time.time()
    for text in iter_pile_sentences(skip=n_sent0, subset=args.pile_subset):
        n_sent += 1        # EVERY row, including the short ones skipped below:
                           # this is a stream POSITION, not a count of useful
                           # sentences, and resume seeks by it
        ids = tok(text, return_tensors="pt", truncation=True,
                  max_length=MAX_SEQ_LEN).input_ids.to(device)
        if ids.shape[1] < 2:
            continue
        with torch.no_grad():
            model(ids)
            for l in layers:
                h = _center(resid[l][0, 1:])              # drop BOS, then
                                                          # center iff the SAE
                                                          # release asks for it
                # .float() BEFORE .numpy(): numpy has no bfloat16, so a
                # bf16 SAE raises "Got unsupported ScalarType BFloat16" here.
                # This line is also the proof that the ORIGINAL dump ran fp32
                # SAEs -- it is unchanged since before --sae_dtype existed, and
                # the completed 2M-token 16k dump could not have been produced
                # if the SAEs had ever been bf16.
                z = saes[l].encode(h.float()).float().cpu().numpy()
                writers[l].add(z)
        b = ids.shape[1] - 1
        n_tok += b
        since_flush += b

        # All layers flush at the SAME token boundary -> row r means the same
        # token in every layer's file. This is the alignment invariant.
        if since_flush >= args.shard_tokens:
            rows = {l: writers[l].flush(shard_id) for l in layers}
            assert len(set(rows.values())) == 1, rows
            shard_rows.append(next(iter(rows.values())))
            shard_id += 1
            since_flush = 0
            # Stats FIRST, checkpoint LAST. The checkpoint is what claims
            # "everything before this is complete", so it must be the final
            # write. Dying between them costs one shard of rework on resume,
            # never a silently double-counted token.
            for l in layers:
                writers[l].save_stats()
            _write_ckpt(out_dir, ident, shard_id, n_tok, n_sent, shard_rows)

        if n_tok - last >= LOG_EVERY:
            log.info("%d tokens | %.0f tok/s | %d shards | pile row %d",
                     n_tok, (n_tok - tok0) / max(time.time() - t0, 1e-9),
                     shard_id, n_sent)
            last = n_tok
        if n_tok >= args.n_tokens:
            break

    if since_flush > 0:
        rows = {l: writers[l].flush(shard_id) for l in layers}
        assert len(set(rows.values())) == 1, rows
        shard_rows.append(next(iter(rows.values())))
        shard_id += 1

    for h in handles:
        h.remove()
    for l in layers:
        writers[l].save_stats()

    nnz = sum(int(writers[l].fire.sum()) for l in layers)
    man = {
        "model": model_id, "sae_release": sae_release,
        "model_size": args.model_size, "layers": layers,
        "model_key": spec.key, "d_model": spec.d_model,
        "center_resid": spec.center_resid, "sae_arch": spec.arch,
        "sae_ids": {str(l): spec.sae_id(l, width) for l in layers},
        "mode": "pile", "max_seq_len": MAX_SEQ_LEN,
        "pile_subset": args.pile_subset,
        "pile_rows_seen": PILE_SEEN, "pile_rows_kept": PILE_KEPT,
        "pile_accept_rate": (PILE_KEPT / PILE_SEEN) if PILE_SEEN else None,
        "n_tokens": n_tok, "n_shards": shard_id, "shard_rows": shard_rows,
        "n_features_per_layer": n_feat,
        "sae_width": args.sae_width,
        "global_dim": len(layers) * n_feat,
        "total_nnz": nnz,
        "mean_nnz_per_token": nnz / max(n_tok, 1),
        "density": nnz / max(n_tok * len(layers) * n_feat, 1),
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(man, f, indent=2)
    log.info("done: %d tokens, %d shards, %.2e nnz (%.3f%% dense), "
             "mean %.0f nnz/token", n_tok, shard_id, nnz,
             100 * man["density"], man["mean_nnz_per_token"])


def run_smoke(args):
    """Synthetic, CPU, tiny -- exercises the format, the alignment invariant and
    the concatenated view without touching a GPU or the hub."""
    from sparse_acts import (assert_aligned, load_concat, load_shard,
                             read_manifest)

    rng = np.random.default_rng(0)
    layers = [0, 1, 2]
    # The smoke runs at whatever --sae_width was asked for, so
    # `--smoke --sae_width 65k` exercises the uint16 ceiling itself: index
    # 65,535 is the largest value the format can hold, and this is the only
    # test that ever writes one.
    # --sae_width now defaults to None (resolved per-model in run()), so the
    # smoke path resolves it the same way rather than KeyError-ing on None.
    spec = MR.get(args.model or args.model_size)
    args.sae_width = args.sae_width or sorted(spec.widths)[0]
    n_feat = WIDTHS.get(args.sae_width) or spec.n_features(args.sae_width,
                                                           layers=layers)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {l: ShardWriter(out_dir, l, n_features=n_feat) for l in layers}

    dense = {l: [] for l in layers}
    shard_rows, shard_id, since = [], 0, 0
    for _ in range(20):
        b = int(rng.integers(5, 30))
        for l in layers:
            z = (rng.random((b, n_feat)) *
                 (rng.random((b, n_feat)) < 0.004)).astype(np.float32)
            writers[l].add(z)
            dense[l].append(z)
        since += b
        if since >= 100:
            rows = {l: writers[l].flush(shard_id) for l in layers}
            assert len(set(rows.values())) == 1
            shard_rows.append(next(iter(rows.values())))
            shard_id += 1
            since = 0
    if since:
        rows = {l: writers[l].flush(shard_id) for l in layers}
        shard_rows.append(next(iter(rows.values())))
        shard_id += 1
    for l in layers:
        writers[l].save_stats()
    n_tok = sum(shard_rows)
    with open(out_dir / "manifest.json", "w") as f:
        json.dump({"layers": layers, "n_tokens": n_tok, "n_shards": shard_id,
                   "shard_rows": shard_rows, "mode": "smoke",
                   "n_features_per_layer": n_feat,
                   "sae_width": args.sae_width}, f)

    dense = {l: np.concatenate(v) for l, v in dense.items()}
    assert_aligned(out_dir, layers)
    log.info("[smoke] alignment OK (%d shards, %d tokens)", shard_id, n_tok)

    # 1. CSR round-trip reproduces the dense codes exactly
    for l in layers:
        rebuilt = np.zeros_like(dense[l])
        r0 = 0
        for s in range(shard_id):
            indptr, idx, val = load_shard(out_dir, s, l)
            for r in range(len(indptr) - 1):
                sl = slice(indptr[r], indptr[r + 1])
                rebuilt[r0 + r, idx[sl].astype(int)] = val[sl]
            r0 += len(indptr) - 1
        assert np.allclose(rebuilt, dense[l], atol=1e-3), f"round-trip L{l}"
    log.info("[smoke] CSR round-trip OK")

    # 2. firing/act stats match a direct dense computation
    for l in layers:
        st = np.load(out_dir / f"stats_l{l:02d}.npz")
        assert st["n_tokens"] == n_tok
        assert np.array_equal(st["firing_counts"], (dense[l] > 0).sum(0))
        assert np.allclose(st["act_sum"], dense[l].sum(0), rtol=1e-5)
    log.info("[smoke] firing/act stats OK")

    # 3. the concatenated global-id view agrees with the per-layer blocks
    conc = load_concat(out_dir, layers, 0)
    n0 = shard_rows[0]
    ref = np.concatenate([dense[l][:n0] for l in layers], axis=1)
    assert conc.shape == ref.shape, (conc.shape, ref.shape)
    assert np.allclose(conc.toarray(), ref, atol=1e-3), "concat view mismatch"
    log.info("[smoke] concatenated view OK: shape %s, %.3f%% dense",
             conc.shape, 100 * conc.nnz / np.prod(conc.shape))
    log.info("[smoke] ALL PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_size", choices=["2b", "9b"], default="2b",
                    help="gemma-2 size shorthand. For any other model use "
                         "--model, which overrides this")
    ap.add_argument("--model", default=None,
                    help="model key from model_registry (gemma-2-2b, "
                         "gemma-2-9b, gpt2-small, llama-3.1-8b, or an alias). "
                         "Overrides --model_size when given")
    ap.add_argument("--sae_width", default=None,
                    help="SAE width TAG, whose meaning is per-model: gemma "
                         "16k/65k, gpt2-small 24k, llama-3.1-8b 8x (=32,768). "
                         "Defaults to that model's first listed width, which "
                         "is 16k for gemma — so existing calls are unchanged. "
                         "Widths past the uint16 index ceiling are refused by "
                         "name, and a width published on only some layers "
                         "(gemma-2-9b 65k is layer 20 only) is refused unless "
                         "--layers names exactly those")
    ap.add_argument("--sae_dtype", choices=["fp32", "bf16"], default="fp32",
                    help="weights dtype for the resident SAEs, AND the dtype "
                         "encode() actually runs in (sae_lens casts its input "
                         "to the SAE dtype, so `h.float()` does not keep the "
                         "encode in fp32). fp32 is the DEFAULT and is what every "
                         "existing dump used -- bf16 changes which features fire "
                         "and is not comparable to them")
    ap.add_argument("--check_saes", action="store_true",
                    help="load the model and every requested SAE, report GPU "
                         "residency, and exit WITHOUT reading the pile or "
                         "writing anything. The preflight for 'will 26 of "
                         "these fit on the card the scheduler gave me'")
    ap.add_argument("--keep_decoder", action="store_true",
                    help="keep W_dec resident. The dump never decodes, so this "
                         "only doubles SAE memory (7.32 -> 14.62 GiB at "
                         "65k/bf16); it exists as an escape hatch if the "
                         "verified trim ever refuses")
    ap.add_argument("--layers", default="all", help='"all" or "10,15,20"')
    ap.add_argument("--pile_subset", default=None, metavar="NAME",
                    help="restrict to one pile component by meta.pile_set_name, "
                         "e.g. FreeLaw (legal), Github, PubMed Central. "
                         "Default: no filter, the whole pile. Note this only "
                         "changes WHICH rows are read, never the reading order, "
                         "so resume stays exact.")
    ap.add_argument("--n_tokens", type=int, default=2_000_000,
                    help="the paper uses 2,000,000")
    ap.add_argument("--shard_tokens", type=int, default=20_000)
    ap.add_argument("--out_dir", default="results/acts_2b_pile")
    ap.add_argument("--restart", action="store_true",
                    help="ignore any checkpoint and overwrite from shard 0. "
                         "The DEFAULT IS TO RESUME, so an interrupted run "
                         "continues where it stopped")
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"],
                    default="auto",
                    help="auto = cuda if visible, else refuse unless "
                         "--allow_cpu. cpu/mps are fine for gpt2-small and for "
                         "small token counts; the paper's gemma/llama dumps "
                         "were run on CUDA")
    ap.add_argument("--allow_cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_smoke(args) if args.smoke else run(args)


if __name__ == "__main__":
    main()
