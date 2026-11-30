# Fresh torque-physics validation

Freeze adaptive altitude control, startup gain 4, yaw lead 1.2, existing maneuver
timing and all acceptance limits. Compare original versus corrected reaction
torque on identical fresh inputs: master seed 20261211, 64 indices, three motor
strengths (0.8/1/1.2), exact/moderate/stress RPM, stopped/hover starts, both turn
directions and both mixers. Total 9,216 executions, not independent samples.

No tuning on these evaluation seeds. Keep original physics as the default for
historical experiments. Corrected physics is an explicit runner option and
also corrects the initial hover torque state. Retain all scores and both
lowest-height and highest-height diagnostic cases per cell. This fixes the
previous diagnostic blind spot where only minimum-height traces were saved.

After this evaluation, use separate development seeds for any startup-control
changes and a further unseen set for their evaluation. Neither open upstream PR
is assumed merged. No upstream merge or messaging is part of this campaign.
