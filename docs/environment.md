# Original Windows SDK installation attempt

Historical local installation evidence follows. The actual released SDK was
subsequently run successfully on Linux via GitHub Actions; see
[native validation](native-validation.md). The Windows wheel blocker did not
prevent that Linux campaign. A pinned upstream source build remains untested.

The development host is Windows x86-64. A local CPython 3.13.9 environment
was created using uv 0.9.9, then `uv pip install elodin` was attempted.
The resolver rejected installation because no released wheel matched
`win_amd64`. The complete output is in [sdk-install-attempt.txt](sdk-install-attempt.txt).
The reported latest release, 0.21.0, offered Linux x86-64 and macOS ARM64 wheels.

No `elodin` or `nix` command was installed. Docker's Linux engine was unavailable
(`dockerDesktopLinuxEngine`: pipe not found); WSL listed only Docker Desktop.
The default MSYS Python 3.14.5 also had no pip, so it was not used for this project.
No native source build was attempted. This is an installation/platform blocker,
not evidence that the SDK itself is broken.

Upstream source was inspected at commit
`d76a3731086ff5cdf1d5b1aeb518f66177bb63e3`. Its documented development path is
Nix plus `just install py`, and its SDK declares Python >=3.13 and JAX 0.10.0.
The native Monte Carlo example uses `el.monte_carlo.params`, `world.run`, a
`post_step` callback, and `el.monte_carlo.result`; its CLI is
`elodin monte-carlo run`. None of these APIs are emulated here.

Next native milestone: use a supported Linux/macOS host, build the pinned
upstream revision, run the unchanged drone example, then adapt its actual
rate-control system to the same grid/trial plan and compare metrics. The
standalone outputs do not establish SDK parity.
