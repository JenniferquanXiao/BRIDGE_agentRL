# Loss landscapes

Use a completed BRIDGE run to measure how the objectives change as you perturb the reasoner and retriever. The scripts resolve model and data paths from the run’s `plan.json`. Set `BRIDGE_ASSETS` if you move the shared assets.

Keep the policy weights at initialization and steps 100 and 225, the saved E5 adapters along the training trajectory, and the validation and retrieval audit JSONL files at step 225. The initial policy comes from the original model download. If only FSDP shards are available, `--merge-missing-actors` can create the missing Hugging Face exports.

From the repository root, inspect the inputs and run a small grid first. Use the same `BRIDGE_RUNS` setting as for training. Replace `bridge-3b-instruct` with your run name.

```bash
run="${BRIDGE_RUNS:-./runs}/bridge-3b-instruct"
python visualization/loss_landscape/scripts/run_landscape.py --run "$run" --dry-run
python visualization/loss_landscape/scripts/run_landscape.py --run "$run" --surface-mode joint --centers step225 --grid-size 3 --max-events 8 --max-validation-examples 16
python visualization/loss_landscape/scripts/plot_surfaces.py --run "$run"
```

For the full view, run both surface families and regenerate the gallery.

```bash
python visualization/loss_landscape/scripts/run_landscape.py --run "$run" --surface-mode joint --grid-size 11 --hydrate-docs
python visualization/loss_landscape/scripts/run_landscape.py --run "$run" --surface-mode theta2d --grid-size 11
python visualization/loss_landscape/scripts/plot_surfaces.py --run "$run"
```

- **Joint** varies the policy along a checkpoint difference and the E5 adapter along a principal component of the saved retriever trajectory. It measures the retrieval loss and a fixed-batch RL surrogate.
- **Theta only** varies the policy along two checkpoint differences with retrieval fixed.

The default sample uses up to 64 retrieval events and 256 validation examples from step 225. `--hydrate-docs` retrieves full passages from the local Wikipedia file when the audit contains truncated text. A dry run reads and samples the logs without loading the models. The measured surfaces use fixed data and do not estimate fresh rollout accuracy.

Open `$run/landscape/figures/surface_gallery.html`. Numerical grids and metadata are in `$run/landscape/surfaces/`.
