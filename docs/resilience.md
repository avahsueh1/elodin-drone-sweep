# Eight seconds without GPS

[Linux run and downloadable report](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/50367629669) · [Study source](https://github.com/avahsueh1/elodin-drone-sweep/tree/research/drone-resilience)

Extract the zip and open index.html in a modern browser. Keep both MP4s and the data files beside it. Select a row and a trial from 0 to 255. The lower chart always compares the two eight-second cases.

## Results

The same 256 initial states and sensor draws were used in ten scenarios. During the eight-second GPS outage, coasting passed 11/256 and integrating accelerometer readings passed 209/256. Median peak horizontal displacement after 8 s was 11.64 m and 2.15 m respectively. The 4 s pair passed 252 and 256. In wind with no outage, a rotor retaining 80% effectiveness passed 255 times, half strength passed zero times and full loss stopped all 256 flights. Doubling wind also produced zero passes.

The 24 s test requires altitude within 0.5 m throughout and horizontal radius within 0.75 m throughout the last 5 s. Tilt exceeding 75 degrees or ground contact stops the trial. Verdicts cover the entire flight. This simulation assumes ideal altitude and vertical velocity, near-known initial attitude, fixed wind profiles, no terrain or obstacles and no fault-specific control allocation. It cannot establish hardware performance.

## Reproduce

Use Python 3.13.9 on Linux. The workflow pins the SDK, CPU backend, precision and upstream EDU-450 asset. From the repository root with the asset folder in ELODIN_ASSETS, run in a clean environment.

```sh
python -m pip install -r native/requirements-lock.txt
python -m pip install elodin==0.21.1
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu
python -m pytest -q test_resilience.py
python resilience.py --elodin
python editor_resilience.py
python report_resilience.py
```

Use `python resilience.py --out results/numpy-check` for the NumPy reference. The implementations share the controller and sensor model. For seed 181226 the maximum absolute difference across recorded values was below 5e-13 and every verdict agreed.

The track array is ordered by time (0.1 to 24 s), combined case and trial index, and channel (x, y, z, qw, qx, qy, qz, estimated x, estimated y). Metadata lists wind multiplier, outage duration, inertial bridging and rotor effectiveness. After a stop, discard subsequent samples. Trial metrics use 100 Hz data and the dashboard uses 10 Hz positions rounded to centimeters.

## Native replay

The database contains 240 measured poses for bridge8 trial 138, selected by median-ranked sampled excursion. Each pose component matched the original at every frame in the SDK history. The videos illustrate earlier nominal experiments.

Use the Elodin editor with the [EDU-450 model](https://media.githubusercontent.com/media/elodin-sys/elodin/f2c307d02f982cd6cd6ec8b15bca7ff6b6694827/assets/edu-450-v2-drone.glb) in ELODIN_ASSETS. From the extracted artifact, use GNU tar on a local sparse-capable filesystem outside cloud sync. The database reserves large sparse files, so avoid tools that expand the empty regions.

```sh
tar --sparse -xzf editor-db.tar.gz
elodin editor db --schematic recovery.kdl --replay --offline
```
