# RecoverLab

Local experiments in recovery after irreversible damage. A component is held by
two deformable, tearable solid retainers. The controller must extract it without
exceeding a force budget, while recognizing when earlier experience no longer
matches the remaining attachments.

Research question: does filtering retrieved plans by their required material
connections improve recovery after a tear, at a fixed simulation budget?

This repository starts with an oracle-state simulation benchmark. Material
parameters are synthetic. Physical calibration, partial perception, robot
hardware, and research novelty are not established by this experiment.

Implementation and measured results are recorded here as they are completed.
See [the experiment plan](docs/EXPERIMENT.md) and [the work log](docs/WORK_LOG.md).
