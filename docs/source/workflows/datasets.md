# Quality Assurance

Assemble the dataset, review it, then convert or publish. The steps below run
in that order. Robot-specific checks use RM75B or Franka Panda with local calibration.

## 1. Join Sessions Into One Dataset

A task recorded over several sittings lands as several datasets. Join them
before reviewing, so one review covers the whole set:

```bash
handumi dataset merge \
  outputs/datasets/session-a outputs/datasets/session-b \
  --output outputs/datasets/session-all \
  --task "<one wording for the whole set>"
```

Every episode survives untouched, in the order the sources are given; only the
episode numbering and the task table change. Sources are read, never written,
and `--dry-run` prints which output episode range each session claims.

Pass `--task`. Sessions recorded weeks apart carry different wordings for the
same task, and without it the result holds one task per wording, so a
language-conditioned policy sees several tasks where there is one.

Sources that disagree on fps, robot type, chunk size, or a feature's dtype,
shape or video encoding are refused by name before anything is written.
Metadata they state differently -- a per-session workspace pose, the curation
record a curated source carries -- is dropped rather than attributed to episodes
it never described. The comparison is per entry, so the schema keys every source
shares survive.

`meta/handumi_merge.json` maps every output episode back to its source and
records each source's payload fingerprint and every dropped metadata path.
Quality reports do not carry over, because they index source episode numbers:
review the merged dataset rather than reusing them.

## 2. Replay and Inspect

Every command below takes `DATASET` as either a local dataset root or a Hugging
Face repository id. A repository id is fetched on first use and cached, so
`handumi dataset qa your-name/handumi-demo` works with nothing downloaded by
hand; `--revision` selects a branch, tag or commit.

Preview a table-calibrated recording using the target robot's local deployment.

```bash
JAX_PLATFORMS=cpu handumi replay outputs/umi-demo --robot rm75b --episode 0
```

Check TCP alignment and motion continuity in Viser. Use `--headless` for
automated checks. Replay rejects episodes outside the configured IK limits.
See [Replay a Local Recording in Simulation](replay_in_sim.md).

## Extract the initial joint distribution

After converting a recording to a robot joint dataset, extract one initial
``observation.state`` per episode into an external YAML profile. Every episode
has the same weight regardless of its duration, and the input dataset is never
modified:

```bash
handumi dataset initial-distribution \
  outputs/datasets/handumi-demo-piper-joints
```

By default this writes
``outputs/initial-distributions/handumi-demo-piper-joints-initial-distribution.yaml``.
Pass ``--output`` only when a different location or filename is useful.

The profile stores the mean, population standard deviation, min/max,
percentiles, median, and the recorded initial state nearest to the mean. Values
are always written in HandUMI's physical joint layout (arm radians and gripper
opening meters), including when the input uses an external LeRobot follower
layout. Use ``--dry-run`` to inspect the dataset and recommendation without
writing, and ``--replace`` to explicitly replace an existing profile. For a
Hub dataset the command downloads only ``meta/`` and ``data/`` under
``outputs/datasets``; videos are not needed to calculate joint statistics.

The replay and conversion commands use a fixed local table
calibration. They resolve the source UMI tool from an explicit TCP file,
the recording's snapshot or its configured tool profile.

## 3. Run Automated Validation

```bash
handumi validate \
  outputs/datasets/handumi-demo --strict
```

The report is written to `meta/handumi_quality.json`. Review rejected episodes
for tracking loss, stale sensors, synchronization errors, frozen poses, motion
jumps, or invalid duration. Rejected episodes are removed during curation, not
during conversion: conversion refuses them so its output cannot disagree with
the dataset it was given.

## 4. Check the Demonstration Direction

A session holds more than demonstrations. Putting the object back between takes
is itself a recorded episode whenever the recorder was left running, and it
carries the same task string as the takes around it. Nothing else in the review
sees this: such an episode is a flawless recording -- sensors healthy, tracking
valid, timestamps regular -- that retargets as well as any other. The defect is
in what it teaches, and a policy trained on it learns to undo the task.

```bash
handumi dataset direction outputs/datasets/handumi-demo
```

The check is told nothing about the task. Each episode's scene change is the
difference between how the workspace camera sees the table at its end and at its
start, and it compares that against the dataset's own median change: an episode
running the other way scores negative, and zero is the boundary. The comparison
weights each pixel by how consistently it changes across the dataset, which is
what keeps the operator from deciding the verdict -- their arm is the largest
moving thing in frame and moves differently every take, while the object is
small and changes the same way every time.

The finding is a **warning**, not a rejection. A dataset may hold both
directions deliberately, and the reference is the majority of this dataset, so
only a reviewer knows which case it is. Watch the flagged episodes before
curating.

It needs a workspace camera and at least three episodes, since two cannot
establish a majority. `--skip-direction` leaves it out of `handumi dataset qa`.

## 5. Inspect Captured Signals

Raw datasets preserve the information needed to validate, recalibrate, or
retarget a capture:

```text
observation.images.left_wrist
observation.images.right_wrist
observation.images.workspace
observation.state                  # controller poses + gripper widths
observation.feetech.*              # ticks, width, time, health
observation.tracking.*             # device poses, validity, aligned time
observation.sync.*                 # shared target and record times
observation.camera.<name>.*        # sample time and health
```

`observation.state[14:16]` stores left/right gripper widths in meters. Tool,
controller mount, calibration hashes, source enablement, and coordinate layout
are stored in metadata. Raw controller poses remain unchanged so the same
capture can be checked against another supported robot.

## 6. Quality Assurance

Run recording validation, demonstration-direction checks, and merged analysis
with one command:

```bash
handumi dataset qa outputs/datasets/handumi-demo
```

Analysis reads the recording-quality and demonstration-direction reports.
Use `--quality-report` with `handumi dataset analyze` to select reports
explicitly. Review warnings alongside the episode video before deciding what
to exclude. For a dataset with recorded quality failures, use
`--exclude-rejected` during curation.

## 7. Curate Rejected or Incomplete Data

When a dataset contains rejected or incomplete episodes, create a separate
curated derivative before conversion or publication. Curation copies the
compressed video of the episodes it keeps instead of re-encoding them, which is
both exact and far quicker -- 35 seconds rather than 28 minutes on a
201-episode dataset, with frames identical to the source rather than a
generation older. It falls back to re-encoding when the streams cannot be
copied, which is when an episode does not begin on a keyframe. The analysis and curation
steps are intentionally separate so statistical outliers can be reviewed before
any data is removed. See [Analyze and Curate Datasets](dataset_curation.md).

## 8. Convert and Check Target Motion

### Dataset naming

Names carry what makes a dataset specific, so a directory or Hub listing can be
read without opening anything:

| kind | name | example |
|---|---|---|
| raw capture | `<task>` | `handumi-demo` |
| curated derivative | `<task>-clean` | `handumi-demo-clean` |
| joint angles (canonical) | `<source>-<robot>-joints` | `handumi-demo-clean-piper-joints` |
| LeRobot follower layout | `<source>-<robot_type>` | `handumi-demo-clean-bi_piper_follower` |

Conversion derives the name automatically from the source and the `--robot`
it was given, so the same capture converted for two embodiments produces two
names that cannot be confused with each other or with their source. Use `--output` to choose another destination.


Conversion supports RM75B and Franka Panda. It uses the local table calibration
and the target tool TCP calibration to compute a flange target from each recorded
TCP position and orientation. It solves IK from the first recorded frame and
checks every frame against the TCP error limits. Conversion skips episodes that fail loading, recording-quality checks, or IK.
At completion, the terminal lists failed source episode indices and reasons.
The output directory contains `meta/conversion_report.json`, including success
index mappings and rejection metrics. Partial success exits with code `0`;
when all episodes fail, only the report is written and the exit code is `1`.
`--dry-run` does not write a report. Use `--episodes`
to select source episodes.

Conversion reuses matching complete replay caches. `--jobs` caps concurrent
solves and defaults to eight. Use `--no-solve-cache` to solve without caches.

```bash
JAX_PLATFORMS=cpu handumi convert outputs/umi-demo --robot rm75b --output outputs/umi-joints
```

The output stores seven arm joints in radians and a logical gripper opening in
meters. Each sample pairs `observation.state[t]` with `action[t] = state[t+1]`.
Use `handumi replay-joints` to inspect the converted motion.

### Export an existing LeRobot follower layout

`handumi dataset export` rewrites existing canonical Piper or OpenArm joint
datasets into the corresponding LeRobot follower layouts. Compare the result
against data recorded by the target stack when a reference is available.

```bash
handumi dataset export outputs/datasets/handumi-demo-clean-piper-joints   --strict --compare-with outputs/datasets/bi_piper_pick_and_place_fruits_mantra
```

### Validate on the physical robot

The final check before training runs the converted dataset on the real arms.
`handumi replay-real` streams the stored joints through the robot's hardware
backend (the one `teleop-real` uses) and compares the measured joints with the
command. It reads canonical and LeRobot-layout datasets alike, so the vector a
policy will emit is what gets validated:

```bash
handumi replay-real \
  outputs/datasets/handumi-demo-clean-bi_piper_follower \
  --robot piper --episode 0 1 2 --dry-run   # limits and speed only
handumi replay-real \
  your-name/handumi-demo-clean-bi_piper_follower \
  --robot piper --episode 0 1 2 --speed 0.5
handumi replay-real \
  your-name/handumi-demo-clean-bi_piper_follower \
  --robot piper --episode 0 1 2 --loop      # repeat until Ctrl+C
```

The dry run checks every frame against the URDF limits and the backend's
joint speed limit, and predicts the tracking error the command stream itself
will cause; frames faster than the backend are reported and, past 5 % of an
episode, refused with a suggested `--speed`. The hardware run homes,
ramps into the first frame over `--approach-seconds`, plays the episodes and
returns home. Each episode gets a PASS or FAIL against `--tolerance-deg` and
`--tolerance-mm` (lag-compensated joint and TCP tracking error), and a log
under `outputs/replay_in_real/<dataset>/` with the commanded and measured
joints. See [Physical Robot Teleoperation](../physical_robots/real_teleoperation.md)
for the safety behavior.

## 9. Publish Accepted Data

Upload only after the replay and validation checks pass:

```bash
hf auth login
huggingface-cli upload your-name/handumi-demo \
  outputs/datasets/handumi-demo --repo-type dataset
```
