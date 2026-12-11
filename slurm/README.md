# slurm/ — optional, for a SLURM cluster

Nothing else in the repo needs SLURM. These two scripts run the same stages as
`setup/run_dump.sh` and `ising_train/run_fit.sh`, as cluster jobs. All
site-specific flags come from two environment variables: no partition, account
or GPU type is hard-coded.

```bash
source .venv/bin/activate        # jobs inherit this shell's environment

# 1. the forward pass, one GPU job (all layers of a model in one pass)
python setup/fetch_models.py --model gemma-2-2b --layers all   # where there is network
SBATCH_GPU="--partition=gpu --account=mylab --gres=gpu:1" \
    MODEL=gemma-2-2b DUMP_LAYERS=all bash slurm/submit_dump.sh

# 2. one layer's fit: PARTS array tasks + a merge gated on all of them,
#    then the analysis
SBATCH_CPU="--partition=cpu --account=mylab" \
    MODEL=gemma-2-2b LAYER=12 PARTS=8 CORES=8 bash slurm/submit_fit.sh

# every layer of a model
for L in $(seq 0 25); do
    SBATCH_CPU="..." MODEL=gemma-2-2b LAYER=$L bash slurm/submit_fit.sh
done
```

Add `--test-only` to either script to check that the scheduler would accept the
job without running it.

**Splitting.** The node set is split into `PARTS` strides (`i::PARTS`), one
array task each. Strides rather than contiguous blocks, because a node's cost
scales with its active set and the hub features cluster in id order.
`merge_node_shards.py` refuses unless the parts cover every node exactly once,
and the merge runs only `afterok` on the whole array. A split fit gives the same
graph as a single-process fit: `tests/synthetic_e2e.py` checks this.

**Memory per task.** The design matrix is shared between workers (memory
mapped), but each worker holds its own per-node caches. For gemma-2-2b at 2M
tokens, `CORES=8` with `FIT_MEM=72G` is comfortable. Dense layers (early
gemma-2-9b) need more. The fit lowers its worker count to fit the allocation
and logs that it did.

**Offline compute nodes.** Warm the model and SAE cache with
`setup/fetch_models.py` first. The corpus is streamed from Hugging Face during
the dump, so the GPU job must be able to reach huggingface.co.

**Never put a comma-containing value inside `--export=`**: sbatch splits that
list on commas and silently drops the rest. These scripts export everything
with `--export=ALL`.
