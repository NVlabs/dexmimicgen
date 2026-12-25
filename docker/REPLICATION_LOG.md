---
venue: ICRA
year: 2025
repo: NVlabs__dexmimicgen
url: https://github.com/NVlabs/dexmimicgen
commit: 940e8a1
paper: "DexMimicGen: Automated Data Generation for Bimanual Dexterous Manipulation via Imitation Learning"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.py, docker/run_demo.py, docker/analyse_segments.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: "downloaded: 100 random demos (+3 for calibration) of each of the 9 released datasets, complete but without images, by HTTP ranges (about 1 GB read of 60 GB)"
demo: replays released generated demos in the released environments by states, by open-loop actions, and with the actions in the scene of another demo
run_command: "docker build -t dexmimicgen:demo . && docker run --rm -v $PWD/data:/data dexmimicgen:demo python docker/fetch_data.py /data && docker run --rm -v $PWD/data:/data:ro -v $PWD/results:/results dexmimicgen:demo"
result: partial
result_detail: "9 tasks, 900 demos: open-loop action replay succeeds in 900/900, bit-exact with MuJoCo 3.2.6 (on CPUs with AVX-512 only with the settings of the Dockerfile); state replay 895/900; actions in a mismatched scene 29/450; 1006-1033 demos per file (paper: 1000). The data generator, the human source demos and policy weights are not released, so generation and Tables I-III were not tested"
fixes: "robosuite 1.5.1 from source (the PyPI wheel lacks robosuite.examples, needed for the GR-1 IK); MuJoCo pinned to 3.2.6; numpy and OpenBLAS kernels limited to AVX2; asset folders writable for BlenderObject's temporary XML; can colour of the can-sorting demos taken from the stored scene; images skipped by HTTP range reads"
image_size: 2.21 GB
build_minutes: 4
work_minutes: 330
date: "2026-12-24"
---

## Summary

The repository releases nine bimanual simulation environments (robosuite/MuJoCo) and points to nine
generated datasets. It does **not** contain DexMimicGen itself: the data generation code (paper Sec. IV),
the 60 human source demos, the D1/D2 task variants and trained policies are missing. Policy
results need training, which is out of scope here. This replication therefore tests the released data in
the released environments.

For each task, 100 random demos were replayed. All 900 reach the task's success condition when their
actions are applied open loop, and every one reproduces the recorded simulator states bit for bit. A second run on another
computer gave the same table (see "Test of this branch", which also corrects some points of this log). The
same actions in the scene of another demo succeed in 29 of 450 cases. The demos also carry the
trace of the method: they fall into groups roughly consistent with 10 source demos (parallel-jaw) or 5 (dexterous hands).

The result is `partial`: the paper's method (the generator) was not run, and the only
paper numbers that could be compared are dataset sizes and, indirectly, the number of source demos.

## Repository

- `dexmimicgen/environments/`: nine tasks, each with its `_check_success()`; `scripts/`: random actions,
  dataset download, playback, robomimic training configs.
- Generator: not in any branch or release. GitHub issues #19, #25, #27, #28, #29 and #30 ask for it; #26 asks for the raw human
  demos, #18 for D1/D2. In #19 the authors answer that data generation
  will be part of a release of NVIDIA Isaac Lab, without a separate release. Issue #31 announces a third-party reimplementation; it is not the authors' code and was not used.
- Data: Hugging Face `MimicGen/dexmimicgen_datasets`, 59.9 GB, only a `generated/` folder.
- Licences: code under the NVIDIA licence (non-commercial research). For the data the two sources disagree: the README says
  CC BY 4.0, the Hugging Face page CC BY-NC-SA 4.0. No data are redistributed here.

## Steps

1. **Triage.** Read the paper, listed the files, and inspected the HDF5 layout over HTTP. Nearly all of the 60 GB is camera
   images. `states`, `actions`, `datagen_info` and the scene XML take about 0.6 MB per demo.
2. **Criterion**, written before any simulation. PASS needs all of:
   - C1: at least 1000 demos per file (paper: 1000 per task).
   - C2: state playback meets the environment's success check in at least 95 % of the demos of every task, at some recorded state
     or after the last action (the paper keeps only successful demos, i.e. 100 %).
   - C3: open-loop action playback succeeds in at least 50 % in every task. There is no paper number; issue #10 reports about 62 %
     for one unnamed task.
   - C4: our own baseline, the actions of demo *i* in the scene of demo *j*, does worse than C3 in every task.
3. **Fetch.** Three parallel downloads hit the Hugging Face rate limit (HTTP 429). The fetcher now resolves each file once, runs
   sequentially and waits when asked. Sample: `random.Random(0).sample` over all demo names, 100 per task, plus 3 for calibration.
4. **Image.** Upstream has no Docker file. Problems met:
   - `[robosuite WARNING] Could not load the mink-based whole-body IK` with `robosuite==1.5.1` from PyPI
     (`ModuleNotFoundError: No module named 'robosuite.examples'`). Installed from the v1.5.1 tag, the version stored in the datasets.
   - `PermissionError: ... objaverse/cup_2/1798065549_4927833_173.xml`: `BlenderObject` (`xml_objects.py:79-80`) writes next to its
     assets, which fails for a non-root user. The folders were made writable.
5. **MuJoCo version.** Upstream does not pin it. The first choice, 3.2.6 (December 2024, just before robosuite 1.5.1), replayed the
   calibration demos of Threading, Box Cleanup and Pouring bit-exactly, so it was kept.
6. **Upstream script.** `scripts/playback_datasets.py --use-actions` ran unmodified on three Threading demos, with no divergence or
   failure warning, and wrote its video.
7. **Amendment, before can sorting was run.** Its `env_args` name `TwoArmCanSortBlue`, but 57 of the 103 fetched demos have a red can.
   The success check depends on `env.is_red`, so the evaluator takes the colour from the stored scene. Both counts
   are given below. Thresholds unchanged.
8. **Main run.** One container per task, 2 CPUs, 18-45 minutes each. Simulation is not real time and
   every step is compared with the recording, so the load of the computer cannot change the results. Threading and Box Cleanup ran before two evaluator
   changes (can colour, resumable output), which do not affect them.
9. **Extra, exploratory:** MuJoCo 3.3.1 on two tasks, and the segment analysis.

## Result

```
task                          demos  states   actions  bit-exact  mismatch
two_arm_box_cleanup            1016 100/100  100/100     100       2/50   ok
two_arm_can_sort_random        1020 100/100  100/100     100       5/50   ok
two_arm_coffee                 1014 100/100  100/100     100       0/50   ok
two_arm_drawer_cleanup         1026  99/100  100/100     100       4/50   ok
two_arm_lift_tray              1033 100/100  100/100     100       0/50   ok
two_arm_pouring                1009 100/100  100/100     100      17/50   ok
two_arm_threading              1025  96/100  100/100     100       0/50   ok
two_arm_three_piece_assembly   1006 100/100  100/100     100       0/50   ok
two_arm_transport              1029 100/100  100/100     100       1/50   ok
[demo] demos: C1 >= 1000 per file; states: C2 >= 95 %; actions: C3 >= 50 %; mismatch: C4 below actions
[demo] 9 of 9 tasks, 900 demos replayed
[demo] RESULT: PASS
```

Bit-exact means that every recorded simulator state equals the replayed one (`first_divergence` = -1 in the CSV files). With 100 of 100,
the 95 % confidence interval for a whole dataset is 96.3-100 % (Wilson).

| Quantity | Paper | Here |
| --- | --- | --- |
| Demos per task (Sec. VI-A) | 1000 | 1006-1033 |
| Kept demos that are successful (Sec. IV) | all | 900 of 900 sampled, by actions |
| Source demos, parallel-jaw tasks (Sec. VI-A) | 10 | 8-10 distinct demo lengths in 100 demos |
| Source demos, dexterous-hand tasks (Sec. VI-A) | 5 | 3-5 distinct demo lengths (five of the six tasks; can sorting: 10, namely 5 for the red and 5 for the blue can) |
| Generation success rates (BiGym: 29.1, 43.6, 76.4 %) | given | not testable; failed attempts are not released |
| Policy success rates (Tables I-III, Fig. 5) | given | not tested (training) |

**State playback failures (5).** In the four Threading cases, action playback succeeds only after the very last action, and the file
stores no state after it. The one Drawer Cleanup case (demo_626) also succeeds by actions; the cause is in "Test of this branch".

**Can sorting.** Without the colour correction only 47 of 100 demos count as successful, by states and by actions. Users who run
`playback_datasets.py` with the file's own settings will see "playback did not success" for the red cans.

**MuJoCo version (exploratory).** Same demos, actions only:

| Task | 3.2.6 | 3.3.1 |
| --- | --- | --- |
| Threading | 100/100, 100 bit-exact | 82/100, 0 bit-exact |
| Pouring | 100/100, 100 bit-exact | 89/100, 0 bit-exact |

So an unpinned MuJoCo lowers the replay success. Is this the cause of the 62 % in issue #10? Not confirmed: the issue
gives neither the task nor the version.

**Source segments (exploratory, `docker/analyse_segments.py`).** The method moves a human segment rigidly with its object, so demos
from the same source should agree in the object's frame. Steps 30-50, commanded positions, grouped at 8 mm:

| Task | Arm / frame | Distance to the nearest demo, object frame (world frame) | Groups in 100 demos | Distinct lengths | Paper's source demos |
| --- | --- | --- | --- | --- | --- |
| Three Piece Assembly | 0 / piece_1 | 4.8 mm (15.1) | 10 | 10 | 10 |
| Threading | 1 / needle | 4.9 mm (18.2) | 11 | 9 | 10 |
| Transport | 0 / lid | 4.7 mm (5.4) | 8 | 8 | 10 |
| Box Cleanup | 0 / lid | 5.0 mm (5.8) | 4 | 4 | 5 |
| Drawer Cleanup | 0 / world | 4.8 mm (4.8) | 5 | 5 | 5 |
| Lift Tray | 0 / obj0 | 4.8 mm (12.4) | 7 | 5 | 5 |

Group counts depend on the threshold and are less clean for other arms. For Pouring and Coffee the commanded positions are too noisy to
group; their distinct lengths are 5 and 3. The can-sorting file has no `datagen_info`; its red and blue
demos have 5 distinct lengths each, none in common, so there may be 5 source demos per colour (not confirmed; the paper says 5 per
dexterous-hand task). The rest agrees with the paper but does not prove it.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/NVlabs__dexmimicgen.git
cd NVlabs__dexmimicgen
docker build -t dexmimicgen:demo .
mkdir -p data results && chmod 777 data results
# about 1 GB of range requests; add "--n 5 --tasks two_arm_threading" for a quick try
docker run --rm -v "$PWD/data:/data" dexmimicgen:demo python docker/fetch_data.py /data
# all tasks: 2 to 5 hours on 2 cores; a second call continues an interrupted run
docker run --rm -v "$PWD/data:/data:ro" -v "$PWD/results:/results" dexmimicgen:demo
docker run --rm -v "$PWD/data:/data:ro" dexmimicgen:demo python docker/analyse_segments.py /data
```

These are the commands of the first run. On a CPU with AVX-512, add the two settings of the `Dockerfile` of this branch
(`OPENBLAS_CORETYPE`, `NPY_DISABLE_CPU_FEATURES`) to get the bit-exact replay. In this branch the default is 10 demos for each task.

No GPU is needed. On a machine with the NVIDIA runtime as default, add `-e NVIDIA_VISIBLE_DEVICES=void`. For the version comparison, build
with `--build-arg MUJOCO_VERSION=3.3.1` and run `python docker/run_demo.py /data --modes actions`.

## Limitations / notes

- Not run: the DexMimicGen generator (not released), training or evaluation of policies, D1/D2 variants, BiGym tasks, the real robot.
- Replaying recorded demos shows that the released data and environments are consistent. It says nothing about how often generation
  succeeds or how well policies learn from the data.
- The human source demos could not be replayed: they are not released.
- C4 and the segment analysis are ours, not the paper's. In can sorting the baseline also changes the can colour in part of the pairs.
- Success means "at any step", as in the upstream script. At the last step it is lower for some tasks (for example 88/100 in Threading by actions).
- Images were not downloaded or compared.

## Test of this branch

Made on 2026-12-25 on another computer (Intel Core i7-11700KF, a CPU with AVX-512), with 2 CPU cores and no GPU.

**Changes to the first version.** Two settings in the `Dockerfile` (`OPENBLAS_CORETYPE`, `NPY_DISABLE_CPU_FEATURES`); 10 demos for each
task by default (`--n 100` for all); a smaller sample is now a part of the larger one; results of different versions are not mixed in one
folder; every criterion is printed. The limits of C1-C4 are the same, and the exit code is 0 only if all four are met.

**Full test, 900 demos (2 hours).** The same table as above in every column: states 895/900, actions 900/900, mismatch 29/450, and
900 demos equal to the recorded states bit by bit.

**Correction: bit-exact also needs the same CPU kernels.** Without the two settings, no demo was exact on this computer, with the same
versions of all packages. On a CPU with AVX-512, numpy and OpenBLAS choose other kernels, with other rounding. Three demos of each of three tasks:

| Setting | Threading | Pouring | Can sorting |
| --- | --- | --- | --- |
| none | 0 of 3 exact | 0 of 3 | 0 of 3 |
| `OPENBLAS_CORETYPE=Haswell` | 3 of 3 | 0 of 3 | 0 of 3 |
| numpy without AVX-512 (`NPY_DISABLE_CPU_FEATURES`) | 0 of 3 | 0 of 3 | 0 of 3 |
| both (and numba for the same CPU, which changes nothing alone) | 3 of 3 | 3 of 3 | 3 of 3 |

The full test ran with the first two settings only, so the one for numba is not needed.

**Versions.** Action replay of the first 50 demos of the sample:

| Installation | Threading | Coffee | Pouring | Exact |
| --- | --- | --- | --- | --- |
| README, today (robosuite 1.5.2, MuJoCo 3.9.0, Python 3.10), plus `mink==0.0.5` | 35 | 23 | 44 | 0 of 150 |
| this image, without the two CPU settings | 50 | 39 | 50 | 0 of 150 |
| this image | 50 | 50 | 50 | 150 of 150 |

- With the README alone, Threading runs, but Pouring stops: `WHOLE_BODY_MINK_IK controller is specified, but not imported or loaded`. robosuite
  1.5.2 no longer installs `mink`. A later `pip install mink==0.0.5` replaces numpy 1.23.3 with 1.26.4, and then numba 0.56.4 cannot be imported;
  we used `pip install mink==0.0.5 numpy==1.23.3`.
- With robosuite 1.5.1 and the two CPU settings, MuJoCo 3.2.3, 3.2.4, 3.2.5, 3.2.6 and 3.2.7 replay 9 of 9 demos exactly (3 each of Threading,
  Pouring and Box Cleanup). With 3.1.1, 3.3.0, 3.3.1 and 3.9.0 none is exact; 9, 6, 6 and 7 of 9 succeed.
- README with robosuite `v1.5.1`, and `mujoco==3.2.6` and `mink==0.0.5` added to `requirements.txt`: 9 of 9 demos exact (3 each of Threading, Coffee and
  Pouring), with the two CPU settings.
- The authors say in issue #10 that small differences between library versions may be the cause of the low replay success. This agrees with it, but
  we do not know the versions or the CPU of the users in that issue.

**The five state replays without success** are due to what the files store, not to wrong demos. In the four Threading demos (150, 195, 408, 860) the needle
enters the ring only after the last action, and the state after the last action is not stored: the distance to the centre of the ring is 13 to 29 mm
in the last stored state and 4 to 10 mm after the last action (limit 12 mm). In Drawer Cleanup demo 626 the mug touches the bottom of the closed drawer during
one single step (after action 271); this contact is not found again when the state is loaded.

**Can sorting with the authors' `playback_datasets.py --use-actions`**, first 10 demos of the sample: the 5 blue ones succeed and the 5 red ones print "playback did not
success", because the script makes the environment named in the file, `TwoArmCanSortBlue`. The file has no other colour information than the scene. With
`is_red` read from the scene in `_setup_references`, the unchanged script replays all 10 without a warning (with the two CPU settings, so also exactly).

**BlenderObject.** The temporary XML has relative mesh paths, so it must be next to the assets. Without write permission, `TwoArmPouring` and `TwoArmDrawerCleanup`
cannot be created. With absolute paths and the folder of `tempfile.gettempdir()` all nine environments can be created.

**Wheel of robosuite.** The wheels 1.5.1 and 1.5.2 on PyPI contain no `robosuite/examples`. This does not affect the README, which installs from source.

**Default run** (new download, 10 demos for each task): 250 MB read in 18 minutes, replay in 14 minutes. All nine tasks have 10/10 by states and
10/10 by actions, all 90 demos are exact, the mismatch baseline succeeds in 3 of 45 cases (all in Pouring), the four criteria are met, exit code 0.

**Source segments.** `docker/analyse_segments.py` gives the same distances, groups and lengths as in the table above.
