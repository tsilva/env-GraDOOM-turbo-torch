<p align="center">
  <img src="https://raw.githubusercontent.com/tsilva/env-GraDOOM-turbo-torch/main/logo.png" alt="env-GraDOOM-turbo-torch" width="560" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🔥 Train Stronger Doom Policies, Faster 🔥</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/env-GraDOOM-turbo-torch/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/env-GraDOOM-turbo-torch/ci.yml?branch=main&amp;label=CI" alt="CI workflow status on main" /></a>
  <a href="https://pypi.org/project/env-gradoom-turbo-torch/"><img src="https://img.shields.io/pypi/v/env-gradoom-turbo-torch?label=PyPI" alt="Latest env-gradoom-turbo-torch version on PyPI" /></a>
  <a href="https://github.com/tsilva/env-GraDOOM-turbo-torch/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/Python-%E2%89%A53.11-blue" alt="Python 3.11 or newer" /></a>
  <a href="https://github.com/tsilva/env-GraDOOM-turbo-torch/blob/main/LICENSE"><img src="https://img.shields.io/badge/Code-MIT-blue" alt="Original code under MIT" /></a>
  <a href="https://github.com/tsilva/env-GraDOOM-turbo-torch/blob/main/LICENSES/GPL-3.0-only.txt"><img src="https://img.shields.io/badge/BulletChip-GPL--3.0--only-blue" alt="Bundled ZDoom BulletChip resources under GPL-3.0-only" /></a>
</p>

GraDOOM is a Torch-native Doom environment and policy training system for
reinforcement-learning researchers. Its batched simulation, observations,
rewards, and learning stay on the GPU during steady-state training.

## Get started

Use Python 3.11 or later, uv, and an NVIDIA GPU for training. Supply a
compatible Doom II or Freedoom Phase 2 IWAD.

```bash
uv add env-gradoom-turbo-torch
```

Follow the [quickstart](https://github.com/tsilva/env-GraDOOM-turbo-torch/blob/main/docs/quickstart.md)
to create vector lanes, step the environment, or train and evaluate a policy.

- [Architecture](https://github.com/tsilva/env-GraDOOM-turbo-torch/blob/main/docs/architecture.md)
- [Deathmatch parity](https://github.com/tsilva/env-GraDOOM-turbo-torch/blob/main/docs/deathmatch-parity.md)
- [Training optimization](https://github.com/tsilva/env-GraDOOM-turbo-torch/blob/main/docs/training-optimization.md)

## License

[MIT License](https://github.com/tsilva/env-GraDOOM-turbo-torch/blob/main/LICENSE).
