# Farm

**Last updated:** 2026-12-01

The scripts of `../../../do_the_headline_results_hold_on_the_cubic_map/farm/`, copied on 2026-12-01. `make_code.sh`, `wrapper.sh` and `jobs.sub` are identical; `keeper.sh` differs only in `HERE` and `EXPERIMENT` (`high_momentum_drop/t5_signed_scale`). One job is one run. See that folder's README for the contract.

| Name | What it does |
|---|---|
| `runs.txt` | the two runs: configuration, cpus, memory in MB (4 cpus, 16 GB, as the Broyden runs they are compared with) |
| `make_code.sh` | checks the project out at one commit, for the jobs to run from |
| `jobs.sub` | one job for the farm |
| `wrapper.sh` | the job: makes or resumes the run |
| `keeper.sh` | submits the runs and keeps them going |

## To run

```bash
cd /data/bfys/gscriven/worktrees/high_momentum_drop
CODE=$(experiments/high_momentum_drop/t5_signed_scale/farm/make_code.sh <commit> /data/bfys/gscriven/rkpinn_code)
LOGS=/data/bfys/gscriven/rkpinn_farm_logs/high_momentum_drop_t5_signed_scale
setsid nohup $CODE/experiments/high_momentum_drop/t5_signed_scale/farm/keeper.sh \
    $CODE /data/bfys/gscriven/rkpinn_store $LOGS > /dev/null 2>&1 &
```
