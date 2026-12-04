<p>
  <img src="https://docs.nerf.studio/_images/logo.png" alt="Nerfstudio" width="360" />
</p>

# nerfstudio-nano

[![nanolized by nanolize](https://img.shields.io/badge/nanolized_by-nanolize-76B900?style=flat&labelColor=050607)](https://nanolize.github.io/nanolize-project-page/)
[![Upstream](https://img.shields.io/badge/upstream-nerfstudio--project%2Fnerfstudio%4050e0e3c7-050607?style=flat&labelColor=16181B)](https://github.com/nerfstudio-project/nerfstudio/tree/50e0e3c70c775e89333256213363badbf074f29d)
[![Rewritten Tokens](https://img.shields.io/badge/rewritten_tokens-%E2%88%9248.5%25-76B900?style=flat&labelColor=050607)](#2-size--scope-breakdown)
[![Behavior Checks](https://img.shields.io/badge/behavior_checks-28%2F28_pass-76B900?style=flat&labelColor=050607)](#3-verification--benchmarks)
[![License](https://img.shields.io/badge/license-Apache--2.0-4C7614?style=flat&labelColor=050607)](LICENSE)
[![Verification Demo](https://img.shields.io/badge/demo-verification_report-76B900?style=flat&labelColor=050607)](https://nanolize.github.io/nanolize-project-page/results/nerfstudio/)

A [*nanolize*](https://nanolize.github.io/nanolize-project-page/) rewrite of [`nerfstudio-project/nerfstudio`](https://github.com/nerfstudio-project/nerfstudio/tree/50e0e3c70c775e89333256213363badbf074f29d) at commit `50e0e3c7` — **48.5% fewer rewritten source tokens** (`398,769 → 205,384`; **−63.6%** including configuration `567,135 → 206,370`; non-test Python lines cut **−54.6%** from `47,871 → 21,754`), keeping all **14 / 14 capabilities** (`12` rewritten, `2` kept verbatim), passing all **28 / 28 frozen behavior check groups** and **2 / 2 installation checks**.

> The original upstream README is preserved in [`README.md`](README.md). To inspect the exact rewrite diff against the upstream snapshot, run `git diff 872eeb7a 35741500` (the upstream snapshot and the rewrite, the first two commits of this repository).

---

## 1. Nanolization Summary

| Field | Value |
|---|---|
| **Upstream Repository** | [`nerfstudio-project/nerfstudio`](https://github.com/nerfstudio-project/nerfstudio) |
| **Base Commit** | [`50e0e3c70c775e89333256213363badbf074f29d`](https://github.com/nerfstudio-project/nerfstudio/tree/50e0e3c70c775e89333256213363badbf074f29d) (`50e0e3c7`) |
| **License** | Apache License 2.0 ([`LICENSE`](LICENSE)) |
| **Domain / Language** | Modular 3D reconstruction (NeRF & 3D Gaussian Splatting / Splatfacto) · Python (PyTorch) |
| **Scope** | `all` — **14 / 14** capabilities retained (`12` rewritten & verified, `2` kept verbatim: `legacy_viewer`, `tools`; `0` dropped) |
| **Rewritten Source Size** | `398,769 → 205,384` source tokens (**−48.5%**, 51.50% retained) · mapped source `53,984 → 27,867` lines (**−48.4%**) · non-test Python `47,871 → 21,754` lines (**−54.6%**, `205 → 189` files) |
| **Rewritten Source & Config Size** | `567,135 → 206,370` tokens (**−63.6%**, 36.39% retained; configuration `168,366 → 986`, incl. omitted `pixi.lock`) |
| **Kept Verbatim (carried)** | `95` files (byte-identical to upstream: `legacy_viewer`, `tools`, docs/resources, and configs) |
| **Behavior Checks** | **28 / 28 passed** (`14` original + `14` contract/scenario checks; `13` designed test & scenario files included under `tests/nanolize_contracts/`) |
| **Installation Checks** | **2 / 2 passed** (build, install, import) |
| **Performance Criteria** | Not measured during run (`performance=off`) |
| **Run Status** | `succeeded` (`candidate 13`, delivery `a43ad7bc`, `budget_status: met`; see [Section 4](#4-verification-scope--known-gaps)) |
| **Harness & Agent** | *nanolize* (`c305e2e2`, `job f0a90729`) · GPT-6 Astra (`effort=high`, `scope=all`, `parallel=on`, `pair=off`, `performance=off`) · `$68.69` · `3h 20min` · `2026-12-02` |
| **Interactive Demo** | [nanolize.github.io/nanolize-project-page/results/nerfstudio/](https://nanolize.github.io/nanolize-project-page/results/nerfstudio/) |

---

## 2. Size & Scope Breakdown

Measured across source and configuration files (excluding tests; tiktoken `cl100k_base`):

| Category | Files (Orig → Nano) | Lines (Orig → Nano) | Tokens (Orig → Nano) | Token Change |
|---|---:|---:|---:|---:|
| **Rewritten source code** (`12` capabilities) | 205 → 189 (non-test `.py`) | 53,984 → 27,867 *(mapped)* | 398,769 → 205,384 | **−48.5%** |
| **Configuration** (incl. omitted `pixi.lock`) | — | — | 168,366 → 986 | −99.4% |
| **Total counted (source & config, excl. carried)** | — | — | 567,135 → 206,370 | **−63.6%** |
| **Kept verbatim (carried)** (`legacy_viewer`, `tools`, docs/resources) | 95 → 95 | — | — | 0.0% |

### Per-Capability Breakdown (Rewritten Capabilities)

| Capability | Lines (Orig → Nano) | Tokens (Orig → Nano) | Token Change |
|---|---:|---:|---:|
| `foundation` (tensor, geometry & utils) | 3,504 → 1,304 | 30,093 → 13,939 | **−53.7%** |
| `cameras` (camera models & ray generation) | 2,762 → 844 | 31,350 → 11,958 | **−61.9%** |
| `data` (datasets, datamanagers, dataparsers) | 8,542 → 3,323 | 82,693 → 41,910 | **−49.3%** |
| `fields` (neural fields & encodings) | 3,388 → 1,284 | 30,300 → 16,748 | **−44.7%** |
| `rendering` (samplers, renderers & losses) | 2,706 → 877 | 24,965 → 11,770 | **−52.9%** |
| `models` (NeRF, surface & Splatfacto models) | 4,331 → 1,661 | 39,947 → 22,354 | **−44.0%** |
| `training` (configs, pipelines, trainer & eval) | 3,623 → 1,461 | 32,651 → 19,077 | **−41.6%** |
| `plugins` (method & dataparser discovery) | 223 → 72 | 1,793 → 624 | **−65.2%** |
| `processing` (capture-to-dataset processing) | 5,542 → 2,126 | 54,364 → 26,990 | **−50.4%** |
| `export` (mesh, pointcloud & video export) | 3,193 → 1,285 | 31,228 → 17,015 | **−45.5%** |
| `viewer` (interactive scene viewer) | 3,884 → 1,902 | 33,288 → 20,743 | **−37.7%** |
| `generative` (text-guided scene generation) | 712 → 279 | 6,097 → 3,594 | **−41.1%** |
| `legacy_viewer` & `tools` | Carried verbatim (`9,370` + `2,204` lines) | Kept unchanged | 0.0% |

**What was kept verbatim (`95` carried files):**
- **`tools`** (Blender add-on / integration files, because Blender `bpy` was unavailable in the test environment).
- **`legacy_viewer`** (`nerfstudio/viewer_legacy/`, retained unchanged because no knockout-effective test was available).
- Documentation assets, notebooks, and repository support files carried untouched.

---

## 3. Verification & Benchmarks

### 3.1 Run Verification Summary (`2026-12-02`, Candidate 13)

| Verification Track | Result | Notes |
|---|---|---|
| **Frozen behavior checks** | **28 / 28 pass** | `14` original check groups + `14` added contract/scenario checks (`13` files under `tests/nanolize_contracts/` for `generative`, `models`, `training`, `viewer`) |
| **Installation checks** | **2 / 2 pass** | Package builds, installs, and imports cleanly |
| **Performance criteria** | Not measured | Run executed with `performance=off` |

### 3.2 Project-Page Demo Reference (Training Quality on NeRF Synthetic Lego)

The interactive project-page demo at [nanolize.github.io/nanolize-project-page/results/nerfstudio/](https://nanolize.github.io/nanolize-project-page/results/nerfstudio/) evaluates end-to-end training of the code of this repository against the original at base commit `50e0e3c7` on the NeRF Synthetic Lego scene (`200×200`, 100 training views, 8 held-out views, single NVIDIA H100, `seed=42`), after delivery:
- **Splatfacto (1,000 steps)**: `26.92 dB → 26.97 dB` held-out PSNR (`SSIM 0.9201 → 0.9212`, `38.3 s → 36.3 s`).
- **Vanilla NeRF (1,000 / 10,000 steps)**: `19.24 → 19.21 dB` at 1k steps; `26.62 → 26.86 dB` at 10k steps (`SSIM 0.9160 → 0.9162`, `+252.9 s → +252.0 s`).
- This repository specifically archives the `2026-12-02` run (`candidate 13`, `−48.5%` source tokens, `28 / 28` checks, `$68.69`, `3h 20min`).

---

## 4. Verification Scope & Known Gaps

*nanolize* reports verification outcomes and boundaries explicitly rather than claiming complete equivalence:

- **Run status**: `succeeded` (`28 / 28` behavior checks, `2 / 2` installation checks, `budget_status: met`).
- **Capabilities carried unchanged (`2 / 14`)**: `tools` (Blender `bpy` unavailable) and `legacy_viewer` (`knockout_not_run`, no valid knockout-effective test) were preserved byte-for-byte from upstream rather than rewritten.
- **Docstring coverage**: Non-runtime docstrings were omitted in rewritten modules (`83.3% → 0.0%` documented ratio).
- **No performance checks**: Run executed with `performance=off`.
- **Verification boundaries**: Passing frozen checks verifies checked behaviors and does not establish full semantic equivalence across untested configurations or third-party extensions.

---

## 5. Quick Start

### Installation

Requires Python 3.8+ and PyTorch (with CUDA for GPU training and `gsplat` for Splatfacto).

```bash
git clone https://github.com/nanolize/nerfstudio-nano.git
cd nerfstudio-nano

python -m pip install -e .
```

### Basic Usage

```bash
# Train Splatfacto or Nerfacto on a dataset
ns-train splatfacto --data /path/to/dataset
ns-train nerfacto --data /path/to/dataset

# Evaluate or render from a trained config
ns-eval --load-config outputs/.../config.yml
ns-render camera-path --load-config outputs/.../config.yml
```

### Running Tests

```bash
# Run frozen nanolize contract tests
python -m pytest tests/nanolize_contracts

# Run full unit test suite
python -m pytest tests
```

---

## 6. Repository Layout & Differences from Upstream

### Layout

- `nerfstudio/` — Core library (`cameras/`, `configs/`, `data/`, `engine/`, `exporter/`, `field_components/`, `fields/`, `generative/`, `model_components/`, `models/`, `pipelines/`, `plugins/`, `process_data/`, `scripts/`, `utils/`, `viewer/`, and verbatim `viewer_legacy/`)
- `docs/` & `colab/` — Preserved documentation assets and Colab notebook
- `tests/` — Upstream unit tests plus `13` frozen contract & scenario test files under `tests/nanolize_contracts/`
- `pyproject.toml` — Packaging configuration and `ns-*` CLI entrypoints

### Key Differences from Upstream (`50e0e3c7`)

- **Consolidated & factored modules**: `205 → 189` non-test Python files (`47,871 → 21,754` lines, `−54.6%`), introducing shared internal helpers (`nerfstudio/models/_common.py`, `nerfstudio/plugins/_discovery.py`, `nerfstudio/process_data/capture_io.py`) to eliminate duplication across models, plugin discovery, and data capture I/O.
- **Non-functional repo files trimmed**: `.devcontainer/`, `.dockerignore`, `.gitattributes`, `.pre-commit-config.yaml`, `.vscode/`, `Dockerfile`, `pixi.lock`, and `pixi.toml` were removed during nanolization.
- **Preserved documentation**: Upstream [`README.md`](README.md) is kept at the repository root with a top notice linking here (with sponsor logo paths pointed at commit `50e0e3c7`), and [`LICENSE`](LICENSE) is preserved verbatim.
- **Inspecting exact changes**: Commit 1 (`872eeb7a`) is the unmodified upstream snapshot at `50e0e3c7`; Commit 2 (`35741500`) applies the nanolized rewrite (`a43ad7bc`) and documentation. Later commits change this document only.

---

## 7. About *nanolize*, License & Citation

[*nanolize*](https://nanolize.github.io/nanolize-project-page/) rewrites a repository from scratch into a nano one — cutting code tokens while preserving selected behaviors under frozen verification.

- **Project Page**: [nanolize.github.io/nanolize-project-page/](https://nanolize.github.io/nanolize-project-page/)
- **Documentation**: [ggeeyyi.github.io/nanolize-docs/](https://ggeeyyi.github.io/nanolize-docs/)
- **Organization**: [github.com/nanolize](https://github.com/nanolize)

### License & Attribution

This repository is a derivative work of [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) and remains licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). All original copyrights belong to the Nerfstudio Team / Regents of the University of California.

### Citation

If you use this codebase, please cite the original **Nerfstudio** paper (and optionally ***nanolize***):

```bibtex
@inproceedings{nerfstudio,
  title     = {Nerfstudio: A Modular Framework for Neural Radiance Field Development},
  author    = {Tancik, Matthew and Weber, Ethan and Ng, Evonne and Li, Ruilong and Yi, Brent and Kerr, Justin and Wang, Terrance and Kristoffersen, Alexander and Austin, Jake and Salahi, Kamyar and Ahuja, Abhik and McAllister, David and Kanazawa, Angjoo},
  year      = {2023},
  booktitle = {ACM SIGGRAPH 2023 Conference Proceedings},
  series    = {SIGGRAPH '23}
}

@techreport{nanolize2026,
  title  = {nanolize Code with Agents},
  author = {{nanolize Contributors}},
  year   = {2026}
}
```
