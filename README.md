# Servees: One Beirut Shift, Four Drivers

ESIB-USJ Artificial Intelligence group project, 2026–2027.

A servees (shared taxi) driver works one rush-hour shift in Beirut. We model the
same world through four lenses: search, adversarial games, MDP, and reinforcement learning.

Allowed libraries: numpy, pandas, matplotlib, pytest. Every course algorithm is written by us.

## Setup

Python 3.13.

Windows (PowerShell):

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

Linux / macOS:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## Commands

| What | Command |
|---|---|
| Run all tests | `python -m pytest` |
| Draw the map | `python demo.py --config config/morning.json` |
| Shortest route | `python demo.py --config config/evening.json --from hamra --to dora` |
| Open the UI | `python ui.py` or `python demo.py --ui` |
| Short RL demo | `python demo.py --rl --no-show` |
| Four drivers, one scene | `python demo.py --compare-lenses --no-show` |
| Regenerate every result | `python experiments.py --all` |
| All demo flags | `python demo.py --help` |

## Project structure

    config/        world files: morning.json, evening.json, SOURCES.md
    world/         config.py (load + validate), city.py (map, Floyd-Warshall)
    search/        Phase 1: search lens
    game/          Phase 2: adversarial lens
    mdp/           Phase 3: MDP lens
    rl/            Phase 4: env.py, qlearning.py, model_based.py
    services.py    the only entry point used by demo.py, ui.py and experiments.py
    viz.py         all matplotlib figures
    ui.py          the window: map, four drivers, comparison scene
    demo.py        live demo, every parameter is a flag or in a config
    tests/         pytest tests
    results/       experiment results (CSV)
    figures/       generated figures
    AI_USAGE.md    Declaration of AI Usage log

## Status

- [x] Phase 0: foundations (config, validation, map, shortest distances, demo)
- [x] Phase 1: search
- [x] Phase 2: adversarial
- [x] Phase 3: MDP
- [x] Phase 4: ML and RL (Q-learning, model-based learning, learning curve)
- [x] Phase 5: comparison scene and experiments.py --all
- [ ] Phase 6: report, slides, demo
- UI: `python ui.py` (matplotlib; the brief does not allow a web framework)
