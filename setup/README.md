# setup/ — model, data, activations

Everything that happens before there is a graph to fit. This is the only stage
that needs a GPU.

```
check_env.py  →  fetch_models.py  →  run_dump.sh  →  inspect_acts.py
 preflight       warm the HF cache    the forward     did it come
                                      pass            out right?
```

## Files

| file | role |
|---|---|
| `check_env.py` | Preflight: packages, registry, GPU, HF auth, disk. Exits non-zero on a real problem. |
| `fetch_models.py` | Downloads the base model and the SAEs into the HF cache, logging each one's `d_in`/`d_sae` and failing if they mismatch the model. On a cluster, run it where there is network before the GPU job. |
| `model_registry.py` | Every model-specific fact as data: HF id, SAE release, SAE id template, residual hook path, `d_model`, and `center_resid`. |
| `dump_sparse_acts.py` | One forward pass → sparse SAE codes for the requested layers. |
| `sparse_acts.py` | The shard format and its readers. |
| `inspect_acts.py` | Post-dump checks. |
| `run_dump.sh` | Runs the memory check, the dump and the inspection with the settings in `config.sh`. |

## The decisions this stage makes

**Which model and which SAE.** `MODEL` picks a registry row. The field that
causes silent wrongness is `center_resid`: `gpt2-small-res-jb` was trained on
TransformerLens activations loaded with `center_writing_weights=True`, so its
residual stream is mean-zero along `d_model` and raw HuggingFace's is not. The
registry records this per model and the dump honours it.

**Which layer(s).** One forward pass yields every requested layer at no extra
corpus read, because model and all SAEs stay resident. `--layers all` costs
little more than `--layers 12` in time; it costs disk.

**Which corpus.** `monology/pile-uncopyrighted`, streamed in fixed order, no
shuffle, no seed; the paper uses the whole Pile (no subset). `--pile_subset` matches `meta.pile_set_name` — `FreeLaw` for
legal text. A row whose meta lacks the field is dropped, never kept: a silent
pass-through would mix components into a corpus whose manifest claims one.

**How many tokens.** `N_TOKENS`. The run is resumable and additive, so raising
this and re-submitting extends the dump rather than restarting it.

## Two things that will bite you

**The budget check is not optional.** `--check_saes` reproduces the GPU
residency arithmetic and exits in about a minute:

```bash
python setup/dump_sparse_acts.py --check_saes --model gemma-2-2b --layers all
```

The headroom that matters is not the one you compute. The CUDA context is
0.3–0.6 GiB and does not appear in `torch.cuda.memory_allocated()` at all, so a
configuration that fits "by 0.14 GiB" does not fit. SAEs are held encoder-only
(`W_dec` is half of every SAE and this pipeline never decodes); `--keep_decoder`
turns that off if you need it.

**`--pile_subset` is part of the resume identity.** The checkpoint records how
many *raw stream rows* were consumed. Resuming a FreeLaw run from an unfiltered
checkpoint would skip to the right stream position and then keep only legal text
from there on, producing one directory holding two different corpora under a
manifest naming one. `_ckpt_identity()` includes the subset so that cannot
happen.

## Output

```
results/acts_gemma-2-2b_pile/
├── manifest.json                    corpus, model, SAE, token count, subset accounting
├── stats_l12.npz                    per-feature firing counts
└── shard0000_l12.npz …              indptr / idx uint16 / val fp16
```

`manifest.json` carries `pile_subset`, `pile_rows_seen`, `pile_rows_kept` and
`pile_accept_rate`, so the corpus a graph was fitted on is always recoverable
from the artifacts.
