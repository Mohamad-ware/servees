# Declaration of AI Usage

Every AI-assisted piece of work is logged here: tool, purpose, what we kept, how we checked it.
This log becomes the signed Declaration of AI Usage appendix of the report.

| Date | Tool | What it was used for | What we kept | How we checked it | Member |
|---|---|---|---|---|---|
| 2026-11-26 | Gemini | Proposed world data: stops, roads, travel times, jam probabilities, fare, fuel price, demand, with sources | All values, with changes: demand x 0.1, morning jams -0.15 outside hubs | Script check (connected map, probabilities sum to 1, realistic speeds and road/straight-line ratios); fare and fuel price verified in published articles (config/SOURCES.md); one Gemini source (An-Nahar title) could not be found and was not used | Mohamed |
| 2026-11-26 | Claude (Claude Code) | Reviewed the Gemini data, proposed the modelling changes, generated morning.json and evening.json | Both config files | Loaded by world/config.py validation; tests in tests/test_config.py | Mohamed |
| 2026-11-27 | Claude (Claude Code) | Wrote world/config.py (loader + validation) and world/city.py (Floyd-Warshall) | Code as written | 47 pytest tests; Hamra-Dora distance checked by hand (7+3+3+5 = 18 min); broke p_jam and the loop order on purpose to see tests fail | Mohamed |
| 2026-11-27 | Claude (Claude Code) | Wrote tests/test_config.py and tests/test_city.py | Tests as written | Ran them; confirmed the wrong loop order in Floyd-Warshall makes 6 tests fail | Mohamed |
| 2026-11-28 | Claude (Claude Code) | Wrote services.py, viz.py, demo.py, README.md, config/SOURCES.md, this file's first entries, CI workflow | Code as written | Ran the demo on both configs; predicted then checked the Ras Beirut-Badaro evening route | Mohamed |
| 2026-11-28 | Claude (Claude Code) | Phase 1 design: search model, instance sizes (prototyped first), problem.py, exhaustive solver, generic search, heuristics, checks, services/demo flags, experiments script | Code as written, typed by us step by step | 120 pytest tests; exhaustive solver, forward UCS and backward h* agree on every optimum; break-it exercises (seat limit, goal test on generation, old h_mst) each made tests fail as predicted | Mohamed |
| 2026-11-28 | Claude (Claude Code) | Pushed the Step 2 commit (search/problem.py, its tests, MODELLING.md) directly to the branch when our own push failed | That commit | Pulled it, ran the tests (64 passed), did the Step 2 exercise | Mohamed |
| 2026-11-28 | Claude (Claude Code) | The consistency check found our first h_mst was not consistent; Claude proposed the fixed version | Fixed h_mst | Consistency and admissibility checks on every state of tiny and demo; A* still optimal with fewer expansions | Mohamed |