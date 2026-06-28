# Bilevel RAG Loss Landscape Visualization

This folder contains code and configuration for measured loss-landscape figures.
Figures should use `BRIDGE` as the method name for bilevel RAG.
Generated artifacts should not live in the repository or in `/tmp`.

Default large-output root:

```text
/ephemeral/quan/loss_landscape/bilevel_a2a_step0_100_225
```

The intended sequence is:

```text
step 0   = base LLM + default/fresh eta
step 100 = saved bilevel checkpoint global_step_100
step 225 = latest-best saved bilevel checkpoint global_step_225
```

Use fixed projection axes across all three panels so the landscape-change figure is
interpretable. Surface values must be measured from real checkpoints and cached before
plotting; the plotting step may polish the rendering but should not handcraft or
smooth away the measured grid.

Before launching evaluation jobs, run:

```bash
python visualization/loss_landscape/scripts/00_check_paths.py \
  --config visualization/loss_landscape/configs/bilevel_a2a_step0_100_225.yaml \
  --create
```

That preflight checks that generated directions, subsets, surfaces, figures, and logs
will be placed under `/ephemeral/quan/loss_landscape/...`.


## Runner

Dry-run the data/path setup without loading models:

```bash
cd /home/quan/quan/verl-tool
PYTHONDONTWRITEBYTECODE=1 python visualization/loss_landscape/scripts/run_landscape.py   --config visualization/loss_landscape/configs/bilevel_a2a_step0_100_225.yaml   --centers step0 step100 step225   --grid-size 3   --max-events 8   --max-validation-examples 8   --dry-run
```

Smoke-test on GPUs 4-7 with real measured surfaces:

```bash
cd /home/quan/quan/verl-tool
CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=/home/quan/quan/verl-tool PYTHONDONTWRITEBYTECODE=1 python visualization/loss_landscape/scripts/run_landscape.py   --config visualization/loss_landscape/configs/bilevel_a2a_step0_100_225.yaml   --centers step0 step100 step225   --objectives rag_eta_loss rl_fixed_batch_surrogate   --grid-size 3   --max-events 16   --max-validation-examples 16   --hydrate-docs   --merge-missing-actors
```

For the first real pass, increase to `--grid-size 11`, `--max-events 128`, and
`--max-validation-examples 128`. The final paper-quality pass can use the config
limits or explicit `--grid-size 21 --max-events 512 --max-validation-examples 256`.

The runner writes merged actor weights, sampled subsets, raw surfaces, and metadata
under the configured `/ephemeral/quan/loss_landscape/...` output root. It does not
write large generated artifacts into this repository or `/tmp`.

## Enhanced Eta Projection

If the joint theta/eta surface is too flat along eta, use an eta-only 2D plane built
from the real eta adapter trajectory. This fixes theta at each center and scans two
LoRA adapter directions such as PCA1/PCA2, with per-tensor normalization analogous
to filter normalization in neural loss-landscape plots:

```bash
cd /home/quan/quan/verl-tool
CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=/home/quan/quan/verl-tool PYTHONDONTWRITEBYTECODE=1 python visualization/loss_landscape/scripts/run_landscape.py   --config visualization/loss_landscape/configs/bilevel_a2a_step0_100_225.yaml   --centers step0 step100 step225   --objectives rag_eta_loss   --eta-surface-mode eta2d   --eta-dir-x pca1   --eta-dir-y pca2   --eta-direction-normalization trajectory_tensor   --grid-size 21   --max-events 512   --max-validation-examples 1   --hydrate-docs   --merge-missing-actors
```

Useful alternatives are `--eta-dir-y update_100_225` for a recent training-update
axis, or `--eta-dir-y random1` as a sanity comparison.

## Requested Plot Families

The runner now has three explicit surface modes. Together they produce the requested
families:

- RL: fixed theta over two eta projections (`eta2d`).
- RL: fixed eta over two theta projections (`theta2d`).
- RL: joint theta/eta with one projection each (`joint`).
- RAG: fixed theta over two eta projections (`eta2d`).
- RAG: joint theta/eta with one projection each (`joint`).

Recommended smoke-test suite on GPUs 4-7:

```bash
cd /home/quan/quan/verl-tool

CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=/home/quan/quan/verl-tool PYTHONDONTWRITEBYTECODE=1 python visualization/loss_landscape/scripts/run_landscape.py   --config visualization/loss_landscape/configs/bilevel_a2a_step0_100_225.yaml   --centers step0 step100 step225   --objectives rag_eta_loss rl_fixed_batch_surrogate   --surface-mode eta2d   --eta-dir-x pca1   --eta-dir-y pca2   --grid-size 5   --max-events 32   --max-validation-examples 32   --hydrate-docs   --merge-missing-actors

CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=/home/quan/quan/verl-tool PYTHONDONTWRITEBYTECODE=1 python visualization/loss_landscape/scripts/run_landscape.py   --config visualization/loss_landscape/configs/bilevel_a2a_step0_100_225.yaml   --centers step0 step100 step225   --objectives rl_fixed_batch_surrogate   --surface-mode theta2d   --theta-dir-x step0_to_step100   --theta-dir-y step100_to_step225   --grid-size 5   --max-events 32   --max-validation-examples 32   --hydrate-docs   --merge-missing-actors

CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=/home/quan/quan/verl-tool PYTHONDONTWRITEBYTECODE=1 python visualization/loss_landscape/scripts/run_landscape.py   --config visualization/loss_landscape/configs/bilevel_a2a_step0_100_225.yaml   --centers step0 step100 step225   --objectives rag_eta_loss rl_fixed_batch_surrogate   --surface-mode joint   --theta-dir-x step0_to_step225   --eta-dir-x pca1   --grid-size 5   --max-events 32   --max-validation-examples 32   --hydrate-docs   --merge-missing-actors
```

For final figures, increase eta2d and joint to `--grid-size 21`. For theta2d, try
`--grid-size 7` or `--grid-size 11` first because each theta grid point re-applies
actor weights and re-scores the fixed batch.

Render all cached surfaces afterward:

```bash
PYTHONDONTWRITEBYTECODE=1 python visualization/loss_landscape/scripts/plot_surfaces.py   --config visualization/loss_landscape/configs/bilevel_a2a_step0_100_225.yaml   --pattern '*.npz'
```
