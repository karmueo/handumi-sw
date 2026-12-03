# Robot/table deployment calibrations

These transforms place the robot-agnostic HandUMI table frame in a target
robot's world. They are target deployment configuration, not part of the raw
recording and not Controller-to-TCP offsets.

```text
table/
├── sim/                 committed canonical simulation layouts
│   └── <robot>.yaml
└── local/               one physical laboratory's private measurements
    ├── example.yaml     committed template
    └── <robot>.yaml     ignored by Git
```

The replay and conversion commands use the lab-local
physical calibration. The independent placement diagnostics and benchmarks
use the simulation layouts.

Set `deployment.lab` in `configs/rig.yaml`. Use `scope: physical` and
the same lab identifier in the measured file. Set `verified: true` after
validating the installation. To register a measured file stored outside the
conventional directory, set `deployment.table_calibrations.<robot>` in the rig.
