# DRL MPC Path Following

A comparison of four path-following controllers for a small fixed-wing aircraft (the Ttwistor SUAS). Each one flies
waypoint paths inside a corridor, and is rewarded for speed along the path:

| method | what flies the aircraft |
|---|---|
| **MPC** | a path-following MPC (acados, 15 s horizon) solved at 2 Hz, its first command held between solves |
| **MPC + SAC** | the same MPC, plus a bounded residual correction from a SAC policy at 10 Hz |
| **SAC + MPC** | a SAC policy at 10 Hz that sets turn rate, climb rate and airspeed for an inner-loop MPC |
| **SAC** | a SAC policy at 10 Hz that commands the control surfaces and throttle directly |

Everything is in [`MPC_SAC_comparison.ipynb`](MPC_SAC_comparison.ipynb): the problem and its math, how the three learned
methods are trained, and the evaluation on 9 test paths. The notebook is committed with its outputs, so it can be read
without running it. Its figures are also in [`figures/MPC_SAC_comparison/`](figures/MPC_SAC_comparison/), as PNG and PDF.

## Results (9 test paths)

| method | crashed or lost | reward per step | speed along the path (m/s) | CPU ms per s of flight |
|---|---|---|---|---|
| MPC | 0/9 | 1.418 | 28.37 | 12.0 |
| MPC + SAC | 0/9 | 1.503 | 30.06 | 12.9 |
| SAC + MPC | 0/9 | 1.506 | 30.13 | 6.9 |
| SAC | 1/9 | 1.331 | 30.06 | 0.7 |

## Files

| file | contents |
|---|---|
| `MPC_SAC_comparison.ipynb` | the comparison |
| `mpc_sac.py` | the four control loops, demonstrations, pretraining, online training and evaluation |
| `MPC.py` | the path-following MPC (acados) |
| `inner_mpc.py` | the inner-loop MPC of SAC + MPC |
| `SAC.py` | soft actor-critic, with behaviour cloning and critic pretraining |
| `env.py`, `vec_env.py` | the path-following task, single and vectorised |
| `SUAS/` | the aircraft model: 6-DOF dynamics, aerodynamics and trim |
| `run.py`, `config.yaml` | the aircraft and trim condition |
| `disturbances.py`, `path_utils.py` | plant scenarios and path geometry |
| `checkpoints/mpc_sac/` | the trained and pretrained agents the notebook's results come from |

## Running the notebook

Tested with Python 3.12 on Linux, acados v0.6.0 and an NVIDIA GPU.

1. Build [acados](https://docs.acados.org/installation/) v0.6.0 in `~/acados`. If you build it somewhere else, set
   `ACADOS_SOURCE_DIR` to that folder.
   ```bash
   git clone https://github.com/acados/acados.git ~/acados
   cd ~/acados && git checkout v0.6.0 && git submodule update --recursive --init
   mkdir -p build && cd build
   cmake -DACADOS_WITH_QPOASES=ON -DCMAKE_INSTALL_RPATH=$HOME/acados/lib ..
   make install -j4
   ```
   acados also needs its `t_renderer` binary in `~/acados/bin`. Download it for your platform from the
   [tera_renderer releases](https://github.com/acados/tera_renderer/releases) and make it executable.
2. Create an environment and install the Python packages, including acados' Python interface:
   ```bash
   python3.12 -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   pip install -e ~/acados/interfaces/acados_template
   ```
3. Run the notebook from this folder, in Jupyter or headless:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 MPC_SAC_comparison.ipynb
   ```

What a run computes:
- The **demonstrations** (about 370 MB) are too large for this repository, so the first run generates them into
  `data/`.
- The **agents** are cached in `checkpoints/mpc_sac/` under a hash of everything they depend on. If the hash matches,
  the notebook loads the agent instead of training it. The hash includes PyTorch's device, so the committed agents
  are used only when PyTorch finds a CUDA GPU. Without one, the notebook trains every agent again. Online training
  took about 3 hours on an RTX 3090.
- Setting `RETRAIN = True` in the setup cell ignores the caches and recomputes everything.
- The acados solvers are generated and compiled into `acados_build/` on the first run.
- The figures are written to `figures/MPC_SAC_comparison/`.

The computation figures are wall-clock times of the MPC solves and the network inference, measured during the run.
They depend on the machine and how busy it is.
