# Repository guidelines

Core Python code lives in `src/legged_lab`. Put AMP configurations in `tasks/amp`, runtime
motion consumers in `managers`, and offline processing and data readers in `motion_lib`.
Use the repository and dataset anchors from `legged_lab.paths`. Use `scripts/motion_lib`
for preprocessing entry points and `tests` for unit and kitless tests.

Use Python 3.12 in the project-local uv environment. From the repository root, fetch assets
with `git lfs pull` and install dependencies with `uv sync --extra motion-data --extra video --extra viser`.
Run Python, Isaac Lab, and development tools through `uv run`, selecting the extras the command uses.

Use four-space indentation, snake_case for functions and modules, PascalCase for classes,
and Ruff with a 120-character line limit. Write code in English and reply in the user's language.

Run `uv run python -m ruff check src scripts tests`, `uv run python -m ruff format --check src scripts tests`,
and `uv run --extra motion-data --extra viser --extra video python -m pytest -q tests`.
Keep generated logs, outputs, videos and scratch files out of commits.

Before committing, propose an atomic scope and an English commit message and wait for user
confirmation. Run pre-commit before each commit.
