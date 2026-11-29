# Neural Racing

Neural Racing is a local 2D racing game where a population of small autonomous cars learns to follow a road. Each car reads seven virtual distance sensors. A PyTorch neural network turns those readings into steering and throttle, and a genetic algorithm improves the network weights after every generation.

The screen shows the road, start and finish markers, sensor rays, cars, current generation statistics, and a live best-versus-average fitness chart. Cars are independent training agents, so they can occupy the same space; each one is evaluated against the track boundaries. The initial field is staggered behind the start line, and fitness counts progress from each car's grid position.

## Run it

Install Python 3.11 or 3.12. From the project directory, run:

```bash
python run.py
```

The launcher creates `.venv` automatically, installs the pinned dependency lock from `requirements.lock` on the first launch, then starts the game. Later launches reuse that environment. On Windows, this command works from PowerShell or Command Prompt. The project is also compatible with Linux and macOS.

If you already use [uv](https://docs.astral.sh/uv/), the standard project workflow is:

```bash
uv run python run.py
```

`pyproject.toml` declares the supported Python range and pins the direct dependencies. `uv.lock` records the full cross-platform dependency graph for uv. `requirements.lock` pins the resolved direct and transitive set for the no-uv bootstrap. The launcher works without uv, so a separate uv installation is optional.

Run the headless test suite with one command:

```bash
python run.py --help
```

The single-command test workflow is `uv run pytest`. If you prefer the Python bootstrap, first launch once with `python run.py`; then use `.venv\Scripts\python -m pytest` on Windows or `.venv/bin/python -m pytest` on Linux and macOS.

## What you see

- A dark asphalt road with bright boundary lines on a green field.
- Three hand-designed layouts: **Beginner Circuit**, **Intermediate S**, and **Advanced Hairpins**.
- A generated serpentine layout you can try with **New random track**.
- Cyan and blue cars, a highlighted green leader, red crashed cars, and yellow sensor rays.
- A right-side control panel with live population counts, generation number, distance, fitness, and a best/average chart.

![Neural Racing paused on the Intermediate S with 100 cars on the starting grid](assets/neural-racing-preview.png)

The Advanced Hairpins layout uses the same sensors and controller on a narrower, more demanding route:

![Advanced Hairpins track preview](assets/advanced-check.png)

The first generations usually make little progress. Start with the Intermediate S track, let a few generations run, then try a saved best on another layout. Training outcomes vary with the seed and track; no hand-coded route is given to the controller.

## Controls

| Input | Action |
| --- | --- |
| Space | Start or pause |
| R | Reset to a new population |
| N | End the current generation and evolve immediately |
| + / - | Increase or reduce simulation speed |
| 1 / 2 / 3 | Select a predefined track |
| S | Toggle sensor rays |
| B | Toggle best-car-only view |
| C | Save the current best model |
| L | Load the saved model and replay it |
| G | Generate another random track |
| [ or ] | Cycle the population through 50, 100, 150, and 200 cars |
| Esc | Close the game |

The matching controls are available as buttons in the right panel. Simulation speed cycles through 1×, 5×, 10×, and 20×. Physics uses a fixed 1/60-second step at every speed. Changing the population size resets the current generation.

## How the AI works

### Observations and network

Each car has seven rays aimed across the front: -90°, -60°, -35°, 0°, 35°, 60°, and 90° relative to its heading. A ray returns the distance to the nearest road edge, scaled to 0–1 using a configurable 190-pixel sensing range. The network receives only these distances.

The PyTorch policy is `7 → 32 → 32 → 16 → 2`, with ReLU hidden layers. The steering output uses `tanh` and ranges from -1 (left) to +1 (right); throttle uses sigmoid and ranges from 0 to 1. All live cars are evaluated together as a batch.

### Genetic algorithm

The initial population contains 100 independently initialized networks. At the end of a generation, the trainer ranks the networks by fitness, copies the five strongest unchanged (elitism), selects parents with small tournaments, combines parent parameters with uniform crossover, and adds Gaussian mutations. Selection pressure keeps useful behavior while mutation explores alternatives. The seed and the population, mutation rate, and mutation strength live in `src/neural_racing/config.py`.

### Fitness and progress

Track progress is measured by projecting a car onto the nearest segment of the smoothed centerline. The car keeps its furthest progress and earns checkpoint rewards at regular intervals. Going backward, excessive steering, and crashing reduce fitness; completing the route adds a large bonus. This makes forward progress and finishing more valuable than staying alive in one place.

## Tracks and geometry

Tracks are smooth centerlines with configurable widths. Offset road boundaries are used for drawing and sensor ray casting. Collision checks test each car corner against the nearby centerline corridor, which keeps hairpin progress local and avoids jumps between close track sections. Progress projection, collision checks, and sensors live outside the Pygame drawing layer, so the environment can be driven headlessly or connected to a different controller later.

The random-track button creates a seeded, monotonic serpentine layout with a valid start, finish, and road width. It is intended as an extra generalization challenge; the predefined circuits are the reliable starting point.

## Saving and replaying

The **Save best** button and C shortcut write a versioned PyTorch checkpoint to `checkpoints/best.pt`. A new record is also saved automatically after a generation completes. **Load / replay** or L loads that genome and puts matching copies into the next displayed run. The file stores the genome, format version, generation, score, track name, and seed.

After five generations, the application writes a Matplotlib chart to `checkpoints/fitness-history.png`. The compact live chart is drawn directly in Pygame each frame.

## Project layout

```text
src/neural_racing/
  ai/              PyTorch policy and genetic evolution
  training/        Generation runner, fitness, checkpoints, chart export
  visualization/   Pygame rendering and controls
  environment.py   Headless reset/observe/step adapter for other controllers
  car.py           Car movement model
  collision.py     Road-boundary collision checks
  config.py        Simulation and evolution settings
  geometry.py      Smoothing and geometric helpers
  sensors.py       Ray sensor observations
  tracks.py        Track model, three circuits, random layout
tests/             Headless pytest coverage
run.py             Environment bootstrap and application launcher
```

## Test

With uv:

```bash
uv run pytest
```

Or use the auto-created environment:

```bash
.venv\Scripts\python -m pytest
```

The tests cover car movement, track progress, sensors, collision detection, network shape and batched inference, evolution and elitism, fitness, random tracks, and checkpoint round trips. They do not open a Pygame window.

## Troubleshooting

- **First startup takes a while:** PyTorch is a large package. The launcher installs all pinned dependencies once and reuses `.venv` afterwards.
- **Python version error:** Use Python 3.11 or 3.12. The project deliberately limits its supported interpreter range to versions with compatible pinned PyTorch wheels.
- **No window in a remote/headless session:** The visual application needs a desktop display. Geometry, policy, trainer, and test modules themselves do not require opening a window.
- **Missing dependencies after changing the project:** Remove `.venv` and run `python run.py` again to rebuild the environment from the lock.
- **Model file missing:** Run a generation or click **Save best** first. An attempted load reports the missing file in the terminal log.
