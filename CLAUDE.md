# rembg

Rembg removes the background of images with ONNX models. It is used as a Python
library, a CLI, an HTTP server and a Docker image.

This file is the architecture guide of the project. It describes boundaries and
conventions, not details: for lists of models, options, versions or defaults,
read the code, `pyproject.toml` or `README.md`.

## Architecture

```
CLI commands ─┐
HTTP server ──┼─> remove() ──> session.predict() ──> masks ──> cutout ──> output
Python code ──┘                      │
                                     └─ local ONNX model or cloud API
```

- **Core** (`rembg/bg.py`): `remove()` is the single pipeline that every interface
  uses. It decodes the input, asks a session for masks, builds the cutout and
  returns the same type it was given. Image behavior belongs here, not in a command.
- **Sessions** (`rembg/sessions/`): one class per model, all derived from
  `BaseSession`. A session finds or downloads its model and turns an image into
  masks. It knows nothing about cutouts, files or interfaces.
- **Session factory** (`rembg/session_factory.py`): `new_session()` creates a
  session from a model name.
- **Edge refinement** (`rembg/matting.py`): optional step between mask and cutout.
- **Downloads** (`rembg/download.py`): the only place that fetches model files, with
  checksum verification.
- **Interfaces** (`rembg/commands/`): one module per CLI command, including the
  server. They parse input, call the core and report errors, and nothing more.

Dependencies point inward: commands use the core, the core uses sessions, and
sessions use neither.

`remove` and `new_session` are the public API. Keep their signatures and the CLI
options backward compatible.

### Principles

- **Add a model by adding a session.** Create the class, register it in
  `rembg/sessions/__init__.py`, and let the interfaces pick it up from there. Do not
  add checks for model names elsewhere: describe differences through the capability
  methods of `BaseSession`, such as whether it is local or bills per image.
- **Reuse sessions.** Loading a model is slow, so batch and server code creates a
  session once.
- **Keep imports light.** Import slow dependencies where they are used. Optional
  dependencies stay optional, with a clear message when they are missing.
- **Never surprise the user.** Do not lose or overwrite their files, send images to a
  remote service, or spend their money without an explicit choice.
- **Treat server input as hostile.** Limit sizes, and never let a request choose
  arbitrary paths or use the credentials of the server by default.
- **Stay portable.** Linux, macOS and Windows are supported, on CPU and GPU.

## Repository layout

| Path | Contents |
| --- | --- |
| `rembg/` | The Python package |
| `tests/` | `unit/` mirrors the package; `integration/` runs real models |
| `docs/` | Usage guide, notebook and images |
| `man/` | Manual page of the CLI, installed with the package |
| `docker/` | Dockerfiles and Compose file |
| `packaging/` | Installers |
| `examples/` | Sample images |

Keep the root for files that tools expect to find there.

## Code style

- ruff formats and lints, and mypy runs in strict mode. Their settings are in
  `pyproject.toml`. Fix the code instead of silencing a rule; a `noqa` needs a reason.
- Annotate every function in the package.
- Prefer small functions and the simplest code that works. Do not add abstractions
  or dependencies for a single use.
- Comments explain why, not what: a constraint, a workaround, a surprising choice.
- Write code, comments, docs and error messages in plain English. An error message
  says what is wrong and how to fix it.

## Tests

- Every fix or feature comes with a unit test that fails without it.
- Unit tests download nothing and use the stand-in sessions of `tests/helpers.py`.
- Integration tests download several GB and need a lot of memory. Leave them to CI
  unless asked to run them.

## Commands

The project uses uv. See "Development" in `README.md` for the setup.

```bash
uv run --no-sync ruff check --fix
uv run --no-sync ruff format
uv run --no-sync mypy
uv run --no-sync pytest tests/unit
```

## Workflow

- Update `main` first, then branch from it. Never commit to `main` directly.
- One subject per pull request. Move or rename files separately from changes in
  behavior.
- Commit subjects are short and imperative, and say what changes for the user. The
  body explains why.
- Versions come from git tags, and pushing a tag publishes a release. Do not write
  version numbers in files, and do not create tags unless asked.

## Keep in sync

Update these in the same pull request as the code:

| Change | Update |
| --- | --- |
| CLI command, option or default | `man/rembg.1`, `README.md` |
| Model added or removed | `man/rembg.1`, `README.md`, integration tests |
| Environment variable | `man/rembg.1`, `README.md` |
| Python API | `README.md`, `docs/USAGE.md` |
| Dependency | `pyproject.toml`, `uv.lock` |
| File moved | Workflows, `docker/`, `packaging/` and links in the docs |
| Architecture or convention | This file |
