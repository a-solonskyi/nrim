# neon-rim - project rules

Offline reference image mapper for Pupil Labs Neon recordings (`src/neon_rim`, CLI `neon-rim`,
Neon Player plugin in `neon_player_plugin/`).

## Standing rules

* **Never invent mapped coordinates when localization fails.** A frame or gaze sample that could
  not be localized/mapped stays unmapped (NaN + status/reason), never guessed or filled.
* **Never modify recording folders.** Recordings are read-only inputs; outputs go elsewhere.
* **Tests for every change**, and run the full test suite (`pytest`) before finishing.
* **Document every new output column** in `docs/output_format.md`.
* The development plan is in `docs/development_plan.md`; work on one item per session and follow
  its acceptance criteria. Record verification results in `docs/testing.md`.
* After finishing a plan item, remind the user to commit (git).
