# Physics-Based Simulation Lab

Physics-based simulation demos for Computer Animation (Fall 2026).

| Project | Contents |
|---|---|
| [`PhysSim/`](PhysSim) | Mass-spring particle systems (spring, 2D / 3D beams): Explicit Euler, RK4, PBD, XPBD |
| [`SoftBodySim/`](SoftBodySim) | XPBD soft bodies (textured tet cages) with edge / volume constraints, floor and walls |

## Installation

1. Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html) (or Anaconda).
2. From this folder, create and activate the environment (once):
   ```bash
   conda env create -f environment.yml
   conda activate physsimlab
   ```
   Python is pinned to 3.11 because `imgui` 2.0.0 ships prebuilt wheels only up to 3.11
   (Windows, Linux, Intel macOS). On Apple Silicon macOS it is built from source,
   so install the compiler tools first: `xcode-select --install`.

   [mamba / micromamba](https://mamba.readthedocs.io/) work the same way
   (`micromamba create -f environment.yml`, `micromamba activate physsimlab`).

## Run

```bash
cd PhysSim && python main.py          # --res n: beam resolution (default 5)
cd SoftBodySim && python main.py
```

Controls are listed at the top of each `main.py`.
