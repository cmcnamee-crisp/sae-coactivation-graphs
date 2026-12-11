"""model_registry.py — everything that is model-specific, in one table.

WHY THIS FILE EXISTS
====================
`dump_sparse_acts.py` was written for GemmaScope and hard-codes four things that
are not true of any other model:

    model_id    = f"google/gemma-2-{size}"
    sae_release = f"gemma-scope-{size}-pt-res-canonical"
    sae_id      = f"layer_{l}/width_{w}/canonical"
    hook        = model.model.layers[l]          # HF Gemma block path

Adding gpt-2 and llama-3.1-8b by editing those four lines in place would make
the dump silently model-dependent in ways nothing checks. So the model-specific
facts live here, as data, with the gemma entries reproducing the existing
behaviour EXACTLY (the four strings above are byte-identical to the original
hard-coded ones).

*** THE ONE FACT THAT WILL BITE YOU: ACTIVATION CENTERING. ***
============================================================
`gpt2-small-res-jb` is published with

    config_overrides = {'model_from_pretrained_kwargs':
                        {'center_writing_weights': True}}

which is SAELens recording that those SAEs were trained on TransformerLens
activations loaded with `center_writing_weights=True`. That option subtracts the
mean over d_model from every matrix that WRITES to the residual stream, so the
residual stream TransformerLens produces is mean-zero along d_model — and the
residual stream raw HuggingFace produces is not.

LayerNorm immediately removes that mean, so the difference is invisible to the
model and invisible to any test of the model. It is NOT invisible to an SAE
reading the residual stream directly: feed it uncentered activations and it is
being evaluated off-distribution, quietly, with a plausible-looking result.

    centering the residual stream == centering every write into it,
    because the residual stream IS the sum of those writes.

so `h - h.mean(-1, keepdim=True)` reproduces it, and `center_resid=True` below
turns it on for exactly the models whose SAEs ask for it. GemmaScope and Llama
Scope carry NO such override, so their entries are False and the existing gemma
dump stays bit-identical.

DO NOT TAKE THAT ON FAITH — it is measured. `--check_saes` reconstructs a real
batch and reports explained variance BOTH centered and uncentered. What decides
it is the CONTRAST, not the absolute number: the directory's
`expected_var_explained` is per-layer and partly real for res-jb (0.77-0.999)
but a flat placeholder 1.0 for GemmaScope and Llama Scope, so it is not a target
to hit. Measured on the 2026-09-17 gpt-2 dump:

    layer  0 (blocks.1.hook_resid_pre)   centered 0.9135  |  raw  0.7695
    layer 11 (blocks.11.hook_resid_post) centered 0.8439  |  raw -485.2994

Raw activations at layer 11 give NEGATIVE explained variance — worse than
predicting the mean — which is what feeding an SAE off-distribution input looks
like once the residual stream has grown a large mean component. Centered layer
11 (0.8439) also BEATS its released figure (0.770), which is the strongest
available evidence that the hook site and the centering are both right.

OTHER THINGS THAT DIFFER, AND WHY THEY ARE HERE AND NOT IN THE DUMP
  * block path: HF Gemma/Llama are `model.model.layers[l]`; HF GPT-2 is
    `model.transformer.h[l]`.
  * hook SITE. GemmaScope and Llama Scope are both resid_POST of block l, so
    layer l means the same thing in both. `gpt2-small-res-jb` is published at
    resid_PRE. Those are the same tensor one block apart —
        resid_pre(block l+1) == resid_post(block l)
    — so resid_post of blocks 0..11 is covered by resid_pre of blocks 1..11
    plus resid_post of block 11, which is 12 of that release's 13 SAEs. One
    forward hook per block, and layer l means resid_post of block l on EVERY
    model. (The 13th, resid_pre of block 0, is the embedding output; it has no
    resid_post counterpart and is dropped. A `gpt2_pre` sae_id style exists
    below for the literal resid_pre indexing Neuronpedia uses, if a dashboard
    cross-check ever needs it; no model entry selects it.)
  * width. The uint16 index in the shard format caps features at 65,536
    (sparse_acts.MAX_N_FEATURES), which rules out Llama Scope 32x (131,072) and
    the GPT-2 OAI v5 128k release. Llama Scope 8x is 32,768 and res-jb is
    24,576; both fit.
  * gating. meta-llama/Llama-3.1-8B needs an accepted licence and a token.

"""
from __future__ import annotations

from dataclasses import dataclass, field

# Kept in sync with sparse_acts.MAX_N_FEATURES; duplicated as a literal here
# only so this module imports with no dependencies. test_2 asserts they agree.
_UINT16_CEILING = 65_536


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_model_id: str
    n_layers: int                     # transformer blocks == dumpable layers
    d_model: int
    blocks_attr: str                  # dotted path from the HF model to the
                                      # indexable list of blocks
    widths: dict[str, int]            # tag -> d_sae
    release: str                      # SAELens release, or a {width} template
    arch: str                         # jumprelu | standard | topk
    center_resid: bool                # see the module docstring
    model_dtype: str = "bfloat16"
    gated: bool = False               # HF licence acceptance + token required
    expected_l0: float = 0.0          # mean active features per token PER
                                      # LAYER. gemma's 87.8 is MEASURED
                                      # (2,284 nnz/token over 26 layers,
                                      # 2026-07-27); gpt-2's and llama's
                                      # are the releases' own expected_l0
                                      # and are PREDICTIONS until a dump
                                      # lands -- setup/inspect_acts.py
                                      # compares the dump against them
    l0_measured: bool = False         # True: expected_l0 came from one of
                                      # OUR dumps and beats the release
                                      # card. False: use the release's own
                                      # PER-LAYER figures when SAELens has
                                      # them (see expected_nnz_per_token)
    neuronpedia: str = ""             # {l} -> dashboard id
    notes: str = ""
    _sae_id_style: str = "gemma"      # gemma | llama | gpt2_post | gpt2_pre
    aliases: tuple[str, ...] = field(default_factory=tuple)
    # Widths published on only SOME layers: tag -> (d_sae, (layers,)). Kept out
    # of `widths` so a full-array run at such a width fails at parse time
    # instead of on the first missing download, but reachable with --layers.
    single_layer_widths: dict[str, tuple[int, tuple[int, ...]]] = \
        field(default_factory=dict)

    # ── the four strings the dump needs ───────────────────────────────────
    def sae_release(self, width: str) -> str:
        return self.release.format(width=width)

    def sae_id(self, layer: int, width: str) -> str:
        """SAELens sae_id for `layer`, where layer l ALWAYS means resid_post of
        block l (except style gpt2_pre, which means resid_pre of block l)."""
        if self._sae_id_style == "gemma":
            return f"layer_{layer}/width_{width}/canonical"
        if self._sae_id_style == "llama":
            return f"l{layer}r_{width}"
        if self._sae_id_style == "gpt2_pre":
            return f"blocks.{layer}.hook_resid_pre"
        if self._sae_id_style == "gpt2_post":
            # resid_post of block l == resid_pre of block l+1, and the last
            # block has no successor so it uses the release's one resid_post.
            if layer == self.n_layers - 1:
                return f"blocks.{layer}.hook_resid_post"
            return f"blocks.{layer + 1}.hook_resid_pre"
        raise ValueError(f"unknown sae_id style {self._sae_id_style!r}")

    def n_features(self, width: str, layers=None) -> int:
        if width in self.widths:
            n = self.widths[width]
        elif width in self.single_layer_widths:
            n, ok = self.single_layer_widths[width]
            got = sorted(set(layers or ()))
            if not got or any(l not in ok for l in got):
                raise SystemExit(
                    f"{self.key}: width '{width}' is published on "
                    f"layer(s) {', '.join(map(str, ok))} ONLY, not on all "
                    f"{self.n_layers}. Requested: "
                    f"{got or 'all layers'}.\n"
                    f"  Run it as:  --layers {','.join(map(str, ok))} "
                    f"--sae_width {width}\n"
                    f"  Full-coverage widths here: "
                    f"{', '.join(sorted(self.widths))}")
        else:
            avail = sorted(self.widths) + [
                f"{w} (layer {','.join(map(str, l))} only)"
                for w, (_, l) in sorted(self.single_layer_widths.items())]
            raise SystemExit(
                f"{self.key}: no width '{width}'. Available: "
                f"{', '.join(avail)}")
        if n > _UINT16_CEILING:
            raise SystemExit(
                f"{self.key} width '{width}' is {n:,} features, past the "
                f"uint16 index ceiling of {_UINT16_CEILING:,} that the shard "
                f"format stores. Widen the index dtype in sparse_acts.py "
                f"first, or use a narrower release.")
        return n

    def blocks(self, model):
        """The indexable block list, for register_forward_hook."""
        obj = model
        for part in self.blocks_attr.split("."):
            obj = getattr(obj, part)
        return obj

    # ── sizing, for the fail-fast card guard ──────────────────────────────
    def encoder_gib(self, width: str, n_layers: int, dtype: str = "float32",
                    layers=None) -> float:
        """Encoder-only SAE footprint. W_enc dominates; b_enc/b_dec/threshold
        together are under 0.1% and are included for honesty, not effect.

        `layers` is forwarded to n_features so a PART-COVERAGE width (9b 65k,
        layer 20 only) can be sized. Without it this raised for every such
        width, which made dump_sizing unusable there."""
        b = {"float32": 4, "bfloat16": 2, "float16": 2}[dtype]
        n = self.n_features(width, layers=layers)
        per = (self.d_model * n + n + self.d_model + n) * b
        return n_layers * per / 2**30

    def model_gib(self) -> float:
        """Approximate weight footprint of the LM itself, from its parameter
        count. Deliberately a lookup, not a formula: a wrong formula here would
        under-predict the OOM this guard exists to prevent."""
        params = {"google/gemma-2-2b": 2.61e9, "google/gemma-2-9b": 9.24e9,
                  "gpt2": 0.124e9, "meta-llama/Llama-3.1-8B": 8.03e9,
                  "google/gemma-2-2b-it": 2.61e9}
        b = {"bfloat16": 2, "float16": 2, "float32": 4}[self.model_dtype]
        return params[self.hf_model_id] * b / 2**30


MODELS: dict[str, ModelSpec] = {
    # ── GEMMA: THESE TWO MUST REPRODUCE THE EXISTING DUMP EXACTLY ─────────
    "gemma-2-2b": ModelSpec(
        key="gemma-2-2b", hf_model_id="google/gemma-2-2b",
        n_layers=26, d_model=2304, blocks_attr="model.layers",
        widths={"16k": 16_384, "65k": 65_536},
        release="gemma-scope-2b-pt-res-canonical",
        arch="jumprelu", center_resid=False, expected_l0=87.8,
        l0_measured=True, neuronpedia="gemma-2-2b/{l}-gemmascope-res-16k",
        _sae_id_style="gemma", aliases=("2b",),
        notes="per-feature JumpReLU threshold; 16k dump at "
              "results/acts_2b_pile, 65k at results/acts_2b_pile_65k"),
    "gemma-2-9b": ModelSpec(
        key="gemma-2-9b", hf_model_id="google/gemma-2-9b",
        n_layers=42, d_model=3584, blocks_attr="model.layers",
        widths={"16k": 16_384},
        release="gemma-scope-9b-pt-res-canonical",
        arch="jumprelu", center_resid=False, expected_l0=87.8,
        l0_measured=True, neuronpedia="gemma-2-9b/{l}-gemmascope-res-16k",
        _sae_id_style="gemma", aliases=("9b",),
        single_layer_widths={"65k": (65_536, (20,)), "32k": (32_768, (20,))},
        notes="width_131k covers all 42 layers but exceeds the uint16 shard "
              "index; width_65k/32k exist on layer 20 only. See "
              "single_layer_widths."),

    # ── GPT-2 SMALL ──────────────────────────────────────────────────────
    # Chosen over the OAI v5 releases because it is the set Neuronpedia hosts
    # (gpt2-small/{l}-res-jb), which the ME-pair labelling needs for
    # max-activating examples, and because a ReLU threshold is closer in kind
    # to GemmaScope's JumpReLU than TopK's fixed per-token count.
    "gpt2-small": ModelSpec(
        key="gpt2-small", hf_model_id="gpt2",
        n_layers=12, d_model=768, blocks_attr="transformer.h",
        widths={"24k": 24_576},
        release="gpt2-small-res-jb",
        arch="standard", center_resid=True,     # <- THE ONE THAT MATTERS
        model_dtype="float32",                  # 124M params; fp32 costs 0.5 GiB
        # 44.7 = the MEAN of the release's own per-layer expected_l0 over the
        # 12 sae_ids this dump actually uses. It is NOT flat: res-jb runs 10 at
        # block 1 up to 70 at block 11. An earlier value of 14.0 here was me
        # reading the first two or three layers (10, 10, 18) as the average,
        # which made the post-dump check fire a false alarm on a perfectly good
        # 2026-09-17 dump (measured 631 nnz/token against a bogus 168 reference;
        # the honest reference is 536, an 18% miss in the direction the Pile/
        # OpenWebText corpus mismatch predicts). expected_nnz_per_token() now
        # prefers the per-layer figures and only falls back to this scalar.
        expected_l0=44.7,
        neuronpedia="gpt2-small/{l}-res-jb",
        _sae_id_style="gpt2_post", aliases=("gpt2", "gpt-2"),
        notes="published at resid_pre; layer l is remapped to resid_pre of "
              "block l+1 so that layer l means resid_post of block l as it "
              "does on every other model. center_resid=True because the "
              "release asks for center_writing_weights=True"),

    # ── LLAMA-3.1-8B ─────────────────────────────────────────────────────
    "llama-3.1-8b": ModelSpec(
        key="llama-3.1-8b", hf_model_id="meta-llama/Llama-3.1-8B",
        n_layers=32, d_model=4096, blocks_attr="model.layers",
        widths={"8x": 32_768},                  # 32x is 131,072 -> uint16
        release="llama_scope_lxr_{width}",
        arch="jumprelu", center_resid=False, gated=True, expected_l0=50.0,
        neuronpedia="llama3.1-8b/{l}-llamascope-res-32k",
        _sae_id_style="llama", aliases=("llama", "llama3", "llama-8b", "8b"),
        notes="TopK-trained, released as JumpReLU with a SCALAR threshold "
              "shared across features (GemmaScope's is per-feature). "
              "normalize_activations='expected_average_only_in': SAELens folds "
              "the norm scaling into W_enc at load and scales the threshold to "
              "match, so encode() is self-contained -- but --check_saes must "
              "confirm it, because a silently unfolded scaling would shift "
              "every firing rate"),
}

_BY_ALIAS = {a: k for k, s in MODELS.items() for a in (k, *s.aliases)}


def get(name: str) -> ModelSpec:
    key = _BY_ALIAS.get(name) or _BY_ALIAS.get(name.lower())
    if key is None:
        raise SystemExit(
            f"unknown model '{name}'. Known: "
            f"{', '.join(sorted(MODELS))} (aliases: "
            f"{', '.join(sorted(a for a in _BY_ALIAS if a not in MODELS))})")
    return MODELS[key]


def sizing_table(width_by_model: dict[str, str] | None = None) -> str:
    """The table to read BEFORE asking for a GPU. Encoder-only, fp32 SAEs."""
    w = width_by_model or {"gemma-2-2b": "16k", "gemma-2-9b": "16k",
                           "gpt2-small": "24k", "llama-3.1-8b": "8x"}
    out = [f"{'model':14s} {'L':>3s} {'d_sae':>7s} {'SAEs':>7s} "
           f"{'model':>7s} {'total':>7s}  card",
           "-" * 66]
    for k, wid in w.items():
        s = MODELS[k]
        sae = s.encoder_gib(wid, s.n_layers)
        m = s.model_gib()
        tot = sae + m
        card = ("fits a 20-24 GiB card" if tot < 17 else
                "needs a 40-80 GiB card" if tot < 70 else "needs >80 GiB")
        out.append(f"{k:14s} {s.n_layers:3d} {s.n_features(wid):7,d} "
                   f"{sae:6.2f}G {m:6.2f}G {tot:6.2f}G  {card}")
    return "\n".join(out)


def expected_nnz_per_token(spec: "ModelSpec", width: str, layers=None
                           ) -> tuple[float, str]:
    """Predicted nnz/token, EXACTLY where the release tells us, per layer.

    A single scalar L0 per model is a bad approximation and it burned us once:
    `gpt2-small-res-jb`'s L0 is not flat, it runs 10 at block 1 to 70 at block
    11, so an "average" taken from the first few layers under-predicted the real
    dump by 3.2x and fired a false alarm on good data.

    SAELens ships those per-layer figures in its bundled directory — a YAML in
    the installed package, NOT a network call — so the honest reference is just
    the sum over the sae_ids this dump will actually use. Falls back to the
    scalar when the release has no figures, and always defers to the scalar when
    it is one of OUR measurements (`l0_measured`), which beats a release card.

    Returns (nnz_per_token, provenance).
    """
    lay = list(layers) if layers else list(range(spec.n_layers))
    if spec.l0_measured:
        return spec.expected_l0 * len(lay), f"measured ({spec.expected_l0}/layer)"
    try:
        from sae_lens.loading.pretrained_saes_directory import (
            get_pretrained_saes_directory)
        rel = spec.sae_release(width)
        l0 = getattr(get_pretrained_saes_directory()[rel], "expected_l0", None)
        if l0:
            vals = [l0[spec.sae_id(l, width)] for l in lay
                    if spec.sae_id(l, width) in l0]
            if len(vals) == len(lay):
                return float(sum(vals)), (
                    f"release per-layer L0, {min(vals):.0f}-{max(vals):.0f} "
                    f"(mean {sum(vals)/len(vals):.1f})")
    except Exception:                            # noqa: BLE001
        pass
    return spec.expected_l0 * len(lay), f"registry scalar ({spec.expected_l0}/layer)"


def dump_sizing(key: str, width: str, n_tokens: int, layers=None,
                gpu_gib: float | None = None) -> dict:
    """Predicted dump size and GPU residency, from ONE place, so the run
    scripts and the post-run manifest check cannot drift apart. Pass the
    usable memory of your card as `gpu_gib` to get a fits/does-not-fit.

    4.47 bytes/nnz is MEASURED, not derived: the 2026-07-27 gemma-2-2b run put
    1.14e9 nnz into 5.1 GB. The format stores uint16 idx + float16 val = 4 B,
    plus indptr and npz framing, which is where the other 0.47 comes from.
    """
    s = MODELS[key]
    n_l = len(layers) if layers else s.n_layers
    nnz_per_tok, prov = expected_nnz_per_token(s, width, layers)
    gb = nnz_per_tok * n_tokens * 4.47 / 1e9
    tot = s.encoder_gib(width, n_l, layers=layers) + s.model_gib()
    return dict(
        model_key=s.key, hf_model_id=s.hf_model_id, n_layers=n_l,
        width=width, n_features=s.n_features(width, layers=layers),
        nnz_per_token=round(nnz_per_tok), nnz_provenance=prov,
        expect_gb=max(1, round(gb)),
        need_free_gb=max(5, round(3 * gb)), gpu_gib=round(tot, 2),
        gated=s.gated, center_resid=s.center_resid,
        min_gib=round(tot + 1.5, 2),
        gpu_gib_available=gpu_gib,
        fits=(None if gpu_gib is None else bool(tot + 1.5 <= gpu_gib)))


if __name__ == "__main__":
    import shlex as _shlex
    import sys as _s
    if len(_s.argv) > 1 and _s.argv[1] == "--sh":
        # eval-able by a shell wrapper: model, width, n_tokens [, layers [, gpu_gib]]
        key, wid, ntok = _s.argv[2], _s.argv[3], int(_s.argv[4])
        lay = ([int(x) for x in _s.argv[5].split(",")]
               if len(_s.argv) > 5 and _s.argv[5] != "all" else None)
        part = float(_s.argv[6]) if len(_s.argv) > 6 else None
        # EVERY value is shell-quoted. The shell wrapper `eval`s this, and on
        # a run died with "syntax error near unexpected token
        # `('" because NNZ_PROVENANCE carried "(mean 44.7)" -- parentheses are
        # shell metacharacters. An earlier .replace(" ", "_") papered over
        # spaces only, which is exactly the kind of half-fix that survives
        # until the next value grows a comma. shlex.quote handles all of it.
        for k, v in dump_sizing(_BY_ALIAS[key], wid, ntok, lay,
                                part).items():
            print(f"{k.upper()}={_shlex.quote(str(v))}")
        raise SystemExit(0)
    print(sizing_table())
    print()
    for k, s in MODELS.items():
        w = sorted(s.widths)[0]
        print(f"{k:14s} release={s.sae_release(w):34s} "
              f"l0={s.sae_id(0, w):28s} lN={s.sae_id(s.n_layers - 1, w)}")
