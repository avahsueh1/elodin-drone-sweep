# Proposed project: motor-aware drone maneuver planner

Status: direction selected by the user; first yaw milestone implemented and tested
November 29, 2026. See [results and remaining limitations](maneuver-milestone.md).
The outline below is the original project scope, not a claim all milestones are complete.

## A concrete task

Given a desired yaw rotation and a drone model, generate a timed maneuver that
starts and ends at rest, execute it in Elodin, and report whether the simulated
drone reached the requested heading. Example: turn 90 degrees, settle, then return
to the starting heading. Report actual heading, time, peak yaw rate, tracking
error, tilt, and motor limits for weak, nominal, and stronger motors.

The planner must explicitly lengthen an infeasible requested duration and disclose
that change. It must not silently replace a requested maneuver with a smaller one
and then call the easier reference successful.

## What we can reuse

- Actual Elodin SDK execution, six-degree-of-freedom dynamics, motor curve, and
  seeded sensor noise from the existing native experiments.
- Paired seeds, source/input hashes, independent scoring, and saved flight traces.
- Before/after mixer comparisons, treated as explicit variants while the upstream
  fix remains under review.
- The torque-bound calculation as an optimistic screening bound, with a reserve;
  simulation still determines whether the complete maneuver succeeds.

The current harness controls rates and uses fixed throttle. It is not an altitude
or position controller. A successful yaw maneuver alone will not be described as
hovering, navigation, or a complete autonomous drone.

## First implementation milestone

1. Implement a rest-to-rest heading trajectory with smooth rate and acceleration,
   using the requested rotation and model-dependent limits to choose its duration.
   A quintic heading trajectory is a candidate; confirm its extrema analytically
   and independently test the generated reference before running flights.
2. Execute that planned reference through a yaw-heading feedback controller and
   the existing rate loop. Keep planned-reference tracking, final heading error,
   and additional time relative to the user's requested duration separate.
3. Compare this against an abrupt command for the same net rotation, starting
   with nominal motors and deterministic initial conditions. Test both turn signs
   and return-to-start behavior; don't reuse the biased causal slew limiter.
4. Freeze the controller, cases, and success criteria before a fresh-seed study
   across motor strengths. Include a shared-reference comparison to distinguish
   stronger motors from changes in the planner's chosen trajectory.
5. Deliver a reproducible command-line demo and a plot of requested heading,
   planned heading, actual heading, and motor behavior. Publish honest failure
   cases alongside successful maneuvers.

Before the evaluation, specify final-angle tolerance, settling-time measurement,
rate/tilt/ground limits, allowed duration changes, and numerical convergence checks.
Do not choose those thresholds after seeing which flights pass.

## Follow-on scope

Altitude hold and position control are separate subsequent milestones. An
inspection or waypoint task becomes appropriate only after those loops work and
have their own acceptance tests. Hardware validation is outside this first scope.

## Upstream contribution policy for this project

Keep application code, parameter searches, and large experiment outputs in our
repository. Submit small, independently reproduced Elodin defects with focused
regression tests. Do not assume negative experiment results imply an SDK bug.
The current mixer and target-filter PRs are examples of that narrower contribution
boundary. Avoid adding generic CI overhead after the maintainer declined it.
