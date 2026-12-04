# Reproducing the held-out benchmark

The benchmark command trains independent PPO checkpoints, freezes a fixed-leaf baseline, and evaluates each checkpoint and the fixed baseline in matched runs on held-out MulRan drives.

## Local pilot

Mount KAIST01 and Riverside01 as described in the [setup guide](../Readme.md).

```bash
docker compose -f compose.yaml run --rm thesis slam-rl benchmark --spec configs/benchmark/pilot.yaml --plan
docker compose -f compose.yaml run --rm thesis slam-rl benchmark --spec configs/benchmark/pilot.yaml
```

The pilot runs 32 PPO transitions per seed on KAIST01 and evaluates each of the two checkpoints on Riverside01 with a paired 0.4 m fixed baseline. The baseline is predefined because the pilot uses two drives. These short runs check the full workflow and the held-out split.

## Research configuration

The [research specification](../configs/benchmark/research.yaml) uses KAIST01 for training, KAIST02 for fixed-leaf validation, and Riverside01 and DCC01 for the final comparison. Obtain all four sequences from the [MulRan dataset](https://sites.google.com/view/mulran-pr/download) and place them under the same dataset root. Inspect the resolved plan before training.

```bash
docker compose -f compose.yaml run --rm thesis slam-rl benchmark --spec configs/benchmark/research.yaml --plan
docker compose -f compose.yaml run --rm thesis slam-rl benchmark --spec configs/benchmark/research.yaml
```

The benchmark checks that each split uses distinct sequences and that the resolved datasets are distinct. It selects the fixed leaf size with the lowest mean validation APE among candidates that completed every validation run. It freezes that choice before opening the held-out evaluation runs. The three independent 4,096-step training runs require several hours at real-time playback. Keep the test drives separate when tuning PPO or its reward.

## Run records and metrics

- `benchmark.json` records every attempted run, its outcome, its relative artifact path, and the paired summary for each test drive. Failed runs and policy pairs skipped after failed training stay visible.
- `protocol/` records the original study specification, a portable version referencing the saved experiment files, and the requested SLAM parameters. To reuse the protocol with the dataset mounted, pass `protocol/benchmark.yaml` as the benchmark spec and point the environment config to `protocol/slam-parameters.yaml`.
- Each pair compares policy minus fixed using matching trajectory intervals, dataset identities, hardware metadata and SLAM settings. Negative APE means lower error under the policy. The benchmark aggregates repeated pairs per training seed, then reports the mean and sample standard deviation across seed means for each test drive. The summaries use completed, compatible pairs and report how many contributed.
- Mapping processing time is a sample-weighted mean from the estimator's scored mapping samples. Wall time includes each job's startup, replay and shutdown. The two measurements describe different parts of the workflow. Compare timing on the same hardware and container architecture.
