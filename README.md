# medmcp-nnunet

Scaffolding template for packages in the [medmcp](https://github.com/medmcp) ecosystem — foundations (e.g. `medmcp-dicom`), stacks (e.g. `medmcp-neuro`), and supporting tools.

Each package built from this template is a **distributable Python package** that exposes an **MCP (Model Context Protocol) server** over stdio.
An LLM (e.g. a local Gemma4 instance) invokes the registered tools by name to perform medical image processing tasks.

Click **Use this template** on GitHub to scaffold a new package.

> [!WARNING]
> MedMCP and its ecosystem are research software under active development and are **not licensed for clinical use**.

---

## Tool inventory

<!-- Replace this table after scaffolding. One row per registered MCP tool. -->

| Tool name | Description | Inputs | Outputs |
|---|---|---|---|
| `add_numbers` | Placeholder — adds two floats | `a: float`, `b: float` | `{"result": float}` |

### Bundled tools

<!-- REPLACE THIS SECTION, and keep it in step with NOTICE.

A stack that wraps third-party software, or bakes pretrained weights into its
published image, redistributes them: each stays under its own license and most
carry citation requirements. List what you bundle, what uses it, where it comes
from, and under what licence — one row each — then mirror it in NOTICE.

| Tool / weights | Used by | Source | License |
|---|---|---|---|
| example-tool | `your_tool` | [upstream](https://example.org) package dependency (baked into the image) | [Apache 2.0](https://example.org/LICENSE) |
-->

N/A — placeholder package. It bundles no third-party tools and no pretrained
weights, so there is nothing to attribute yet.

### Citation

<!-- REPLACE THIS SECTION if your stack wraps published scientific methods.
Results produced with them should cite the underlying work, not this package:

- **Tool name** — Author A, et al. Title. *Journal* (Year). [doi:...](https://doi.org/...)
-->

N/A — placeholder package, no third-party methods to cite.

Full third-party attribution belongs in [`NOTICE`](NOTICE).

### Hardware requirements

<!-- Document GPU/CPU/RAM requirements per tool, e.g.:
- `brain_extract`: CUDA GPU recommended (≥8 GB VRAM), CPU fallback available (~3× slower)
- `register`: CPU-only, ≥16 GB RAM for typical T1w volumes
-->

N/A — placeholder package.

---

## Skill inventory

| Skill | What it is for |
|---|---|
| `<task-name>` | REPLACE ME — one line on the task this skill guides the agent through. |

Skills live in `src/<package>/skills/<task-name>/SKILL.md`: the workflow steps and
the gotchas for a task, not a description of the tools. The `name:` field must
match the directory name.

---

## Development

### Develop in the dev container (recommended)

This repo ships a dev container (`.devcontainer/`) with the full toolchain
(Python 3.12 + uv, `just`, git, Docker CLI). It derives from the shared
`medmcp-base` image, so build that once from the core repo first (`just docker-base`
in a `medmcp` checkout). Then open the repo with the **Dev Container** action in
PyCharm (2024.2+) or **Reopen in Container** in VS Code — `uv sync` runs on first
start. See the core repo's [CONTRIBUTING](https://github.com/medmcp/medmcp/blob/main/CONTRIBUTING.md)
for IDE specifics.

### Local install (alternative)

```bash
just setup     # install uv, sync dev environment, register pre-commit hooks
just check     # lint + format-check + typecheck + tests
just fix       # auto-fix lint and format
```

For local agent use, install the stack into its own uv tool environment:

```bash
uv tool install --editable .
```

The package registers itself via the `[medmcp.stacks]` entry point. The local
agent autodiscovers it on the next session — no manual config needed.

### Container image (deployment)

```bash
just docker-build           # build the stack image (FROM medmcp-base)
```

It is a stdio MCP server. The medmcp **core** launches it on demand via a
`stacks.d/<your-package>.toml` manifest (`docker run -i …`; GPU stacks add
`--device nvidia.com/gpu=all`, CDI), so deployment nodes need no host Python
install. Build both architectures — the core refuses to install a foreign-arch
image rather than failing later with "exec format error". Pin any GPU/CUDA build
in `pyproject.toml` against the fleet driver floor (CUDA 12.8 / driver R570).

### Staying in sync with the template

Files shared with [medmcp-nnunet](https://github.com/medmcp/medmcp-nnunet) are
listed in `scripts/shared-files.txt`. The **Template drift** workflow reports when
one of them diverges; `./scripts/sync-from-template.sh` pulls them back. A change
that belongs in every stack goes in the template, not here.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: fork, `just setup`, `just check`, open a PR against `main`.

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://allcontributors.org) specification — contributions of any kind are welcome!

## License

[Apache 2.0](LICENSE). Third-party tools, model weights, and templates bundled by
this stack retain their own licenses and are attributed in [`NOTICE`](NOTICE).
