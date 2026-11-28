\# Servees: One Beirut Shift, Four Drivers



ESIB-USJ Artificial Intelligence group project, 2026–2027.



A servees (shared taxi) driver works one rush-hour shift in Beirut. We model the

same world through four lenses: search, adversarial games, MDP, and reinforcement learning.



Allowed libraries: numpy, pandas, matplotlib, pytest. Every course algorithm is written by us.



\## Setup



Python 3.13.



Windows (PowerShell):



&#x20;   python -m venv .venv

&#x20;   .venv\\Scripts\\Activate.ps1

&#x20;   python -m pip install -r requirements.txt



Linux / macOS:



&#x20;   python3 -m venv .venv

&#x20;   source .venv/bin/activate

&#x20;   python -m pip install -r requirements.txt



\## Commands



| What | Command |

|---|---|

| Run all tests | `python -m pytest` |

| Draw the map | `python demo.py --config config/morning.json` |

| Shortest route | `python demo.py --config config/evening.json --from hamra --to dora` |

| All demo flags | `python demo.py --help` |



\## Project structure



&#x20;   config/        world files: morning.json, evening.json, SOURCES.md

&#x20;   world/         config.py (load + validate), city.py (map, Floyd-Warshall)

&#x20;   search/        Phase 1: search lens

&#x20;   game/          Phase 2: adversarial lens

&#x20;   mdp/           Phase 3: MDP lens

&#x20;   rl/            Phase 4: reinforcement learning

&#x20;   services.py    the only entry point used by demo.py and experiments.py

&#x20;   viz.py         all matplotlib figures

&#x20;   demo.py        live demo, every parameter is a flag or in a config

&#x20;   tests/         pytest tests

&#x20;   results/       experiment results (CSV)

&#x20;   figures/       generated figures

&#x20;   AI\_USAGE.md    Declaration of AI Usage log



\## Status



\- \[x] Phase 0: foundations (config, validation, map, shortest distances, demo)

\- \[ ] Phase 1: search

\- \[ ] Phase 2: adversarial

\- \[ ] Phase 3: MDP

\- \[ ] Phase 4: ML and RL

\- \[ ] Phase 5: comparison and experiments

\- \[ ] Phase 6: report, slides, demo

