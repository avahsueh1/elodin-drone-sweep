# RPM-driven rotors in the native Elodin editor

[Discord clip](../results/editor-rotors/drone-rotors-discord.mp4): 24.5 seconds,
1600 x 900, 60 fps, 4.79 MB. The first segment shows the turn and return at
2x replay; the second is a hover inspection at the editor's 0.01x playback
speed (100x slow motion). The opening loading screen and initial 1.5 seconds
of startup are trimmed. No messages were posted automatically.

## What changed

`native/rotor_asset.py` separates four whole propeller components from the
original EDU-450 GLB and adds four rigid skin joints. The frame remains fixed;
the original mesh geometry and materials are retained. Motor 1/2 and 3/4 spin
in opposite directions. Native 0-degree and 90-degree screenshots confirmed
the blades rotate around their hubs without moving the frame.

`native/rotor_phase.py` integrates each recorded motor's RPM into unwrapped
degrees: RPM times 6 gives degrees per second. The editor's
[joint animation](https://docs.elodin.systems/reference/schematic/) uses these
angles. These are simulated motor speeds, not measured hardware speeds.

The visual replay is sampled at 12 kHz using integrated piecewise-linear RPM
and interpolated poses. This is not 12 kHz physics: the original simulation
still runs 900 Hz dynamics and 300 Hz controls. A 300 Hz visual recording
would alias motors rotating around 250 revolutions per second, even when
played slowly. Normal-speed video can still show apparent reverse or irregular
rotation because its camera frame rate is only 60 fps; use the slow segment
to inspect blade motion.

## Verification

- Nominal corrected-mixer turn and return: altitude 9.860994 to 10.032133 m.
- Hover inspection: 15,557.59 to 15,866.77 RPM; maximum phase step 7.93 degrees.
- Full recording maximum RPM: 19,201.33; maximum phase step 9.60 degrees.
- Both successful recordings match all 24 original flight trace columns exactly.
- Four focused tests cover RPM integration, spin signs, pose interpolation,
  rigid skin assignments and bind matrices. The initial workflow also passed
  the complete 56-test native suite.
- [Recording run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46585303879)
  and [independent repeat](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46585712533)
  passed and produced identical physics SHA-256 hashes.
- An initial recording attempt failed the legacy trace comparison. Adding
  diagnostic output did not change physics; two subsequent runs reproduced
  the original exactly. The initial discrepancy's cause remains unestablished.
- The final MP4 was fully decoded without errors and sampled visually.

This is the original quiet, nominal-strength demonstration. It is not evidence
from the delayed-RPM, noisy-feedback or weak-motor campaigns.

## Reproduce

Run the `editor-rotors.yml` workflow and download its `editor-rotors` artifact.
It contains both sparse editor databases, the generated GLB and its Apache-2.0
license, plus the physics and verification files. The upstream model is pinned
to commit `f2c307d02f982cd6cd6ec8b15bca7ff6b6694827`.

On Windows, extract the database archive outside OneDrive using:

```powershell
python native/unpack_editor_db.py results/editor-rotors/editor-db.tar.gz C:/Users/avahs/AppData/Local/ElodinRotorCapture/new-run
python native/capture_editor_rotors.py --db C:/Users/avahs/AppData/Local/ElodinRotorCapture/new-run/db --output .tools/editor-rotors/raw-normal.mp4 --seconds 45
python native/capture_editor_rotors.py --db C:/Users/avahs/AppData/Local/ElodinRotorCapture/new-run/slow-db --schematic native/editor_rotors_slow.kdl --output .tools/editor-rotors/raw-slow.mp4 --seconds 35
```

Requires the native Elodin 0.21.1 editor at `.tools/editor/windows/elodin.exe`
and `imageio-ffmpeg` with a build supporting `gfxcapture`. Capture targets only
the launched editor window; no computer-use tools or mouse/keyboard automation.
The sparse archive expands to about 378 GB logically but only 139 MB of data;
the unpacker preserves sparse extents and refuses overwrites and unsafe paths.

See `results/editor-rotors/verification.json`, `rig.json`, and
`clip-metadata.json` for exact metrics, hashes, trim offsets and playback rates.
