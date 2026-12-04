# NRIM 2D - project rules

NRIM 2D (NRIM is Not a Reference Image Mapper): offline gaze mapping onto a reference image for Pupil Labs Neon recordings (`src/nrim`, CLI `nrim`,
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
* Whenever the user must do something (manual test, commit, ...), give numbered step-by-step
  instructions under an eye-catching ASCII banner, with exact paths/buttons and the expected result.
* Real test recording on the user's Mac: `../reference studies/cat_study` with reference image
  `../reference studies/cat.jpg` (in view at ~2:15 - 2:40); see `docs/testing.md` 1d.
