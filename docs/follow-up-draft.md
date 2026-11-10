# Optional follow-up draft (not sent)

Use after deciding whether to share this fallback milestone, or revise after
native Elodin validation. A private repo must be made accessible before sharing.

Hi Dan,

I put together a first parameter sweep based on the drone example's rate PID,
motor mixer, and measured thrust curve. It runs 5,408 simulated flights over
PID gain and motor-strength multipliers and plots the failure rates.

I hit a Windows SDK installation blocker, so this version is a documented
NumPy fallback, not a native Elodin run. The nominal setting passed 32/32
trials; reducing motor strength to 0.7x caused 25/32 failures under the same
fixed-throttle maneuver. My next step is to compare it against the native
example on a supported platform.

Repo: https://github.com/avahsueh1/elodin-drone-sweep

Best,
Ava
