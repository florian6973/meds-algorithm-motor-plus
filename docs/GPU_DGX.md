# GPU environment on a DGX with an NVIDIA GB10 (aarch64, sm_121)

A host-local install path. `uv.lock` and CI are unchanged (they resolve PyPI's CPU/x86_64 wheels); on
the DGX a separate virtualenv, `.venv-gpu`, holds the same femr_runner version set with CUDA builds.

## Versions

| Package | Version | Source |
|---|---|---|
| torch | `2.10.0+cu130` | https://download.pytorch.org/whl/cu130 (aarch64 manylinux_2_28 wheel). cu130 matches the host toolkit (CUDA 13.0) and ships `sm_120` cubins, which run on the GB10 (`sm_121`: same major, newer minor). torch warns that 12.1 is above its tested maximum (12.0); a GPU matmul runs correctly. |
| xformers | `0.0.35+sm121` | built from the PyPI sdist with `docs/patches/xformers-0.0.35-sm121.patch` (see below). Satisfies `xformers==0.0.35`. |
| torch_hawk | `0.0.8` | the aarch64 wheel already built for the CPU environment (Bazel, CUDA 13, `compute_80` PTX). It links `libcudart.so.13`, not libtorch, so it is reused unchanged. |
| meds_reader | `0.1.16` | the aarch64 wheel already built for the CPU environment (no CUDA code). |
| everything else | femr_runner's `uv.lock` pins | PyPI, via `pip install -e ".[test]"` |

## Why xformers needs a patch

femr_runner trains in fp32. femr's attention calls `xformers.ops.memory_efficient_attention` with a
local `BlockDiagonalMask`, and for fp32 the only xformers operators are its CUTLASS ones. xformers
0.0.35 declares `CUDA_MAXIMUM_COMPUTE_CAPABILITY = (9, 0)` on them and refuses the GB10:
`NotImplementedError: No operator found for memory_efficient_attention_forward ... cutlassF-pt requires
device with capability <= (9, 0) but your GPU has capability (12, 1)` [measured]. (`fa2F` handles only
fp16/bf16.) By default xformers 0.0.35 delegates `cutlassF-pt` to PyTorch's own memory-efficient
attention, which torch cu130 builds for sm_120. With the cap raised to (12, 1), femr's fp32 local
attention matches a dense masked reference to 9.5e-7, with finite gradients [measured]. The patch
changes that one constant (the backward op inherits it). Running bf16 instead would avoid the patch,
but would change femr_runner's fp32 training.

## Recipe

```bash
cd meds-algorithm-motor-plus
WH=/path/to/gpu_wheelhouse            # host-local; holds the three wheels below
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python "torch==2.10.0" --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv-gpu/bin/python "numpy==1.26.4" ninja setuptools wheel pip

# xformers 0.0.35 from the PyPI sdist, patched; arch restricted to the GB10, MAX_JOBS leaves the host usable
curl -sL -o xformers-0.0.35.tar.gz "$(curl -s https://pypi.org/pypi/xformers/0.0.35/json \
  | python3 -c 'import json,sys;print([u["url"] for u in json.load(sys.stdin)["urls"] if u["packagetype"]=="sdist"][0])')"
tar xzf xformers-0.0.35.tar.gz && patch -d xformers-0.0.35 -p1 < docs/patches/xformers-0.0.35-sm121.patch
PATH=/usr/local/cuda-13.0/bin:$PWD/.venv-gpu/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0 \
  TORCH_CUDA_ARCH_LIST="12.1" FORCE_CUDA=1 MAX_JOBS=6 XFORMERS_BUILD_TYPE=Release BUILD_VERSION=0.0.35+sm121 \
  nice -n 10 .venv-gpu/bin/python -m pip wheel --no-build-isolation --no-deps -w "$WH" ./xformers-0.0.35

# meds_reader and torch_hawk: the aarch64 wheels built for the CPU environment (see README), copied into $WH
UV_FIND_LINKS="$WH" uv pip install --python .venv-gpu/bin/python -e ".[test]"
```

The xformers build takes about a minute: with PyTorch's CUTLASS attention available, xformers compiles
only its small auxiliary kernels. Wheel SHA-256 on this host:
`xformers-0.0.35+sm121`: `eda54e7a8ef8f98ce8f21abd0210f48c8d413f14ccee342e7a1fd7542e4b0b0f`; the reused `torch_hawk` and `meds_reader` wheels: `d4ac6ba0f6b5afea17dcecea85fa425fecd156bc4d8a9ca83f3c18fc3d43615f` and `d8c55c8ddcea16241eaa1dfd6a34a65ea70a4c1cf19b81ee05fc62b37ae51108`.

## Verification (measured on the DGX, 2026-10-20)

| Check | Result |
|---|---|
| `torch.cuda.is_available()`, capability | `True`, `(12, 1)`; GPU matmul runs |
| torch_hawk `RecurrentBlock` (CUDA kernels), forward on GPU vs CPU, backward | max abs diff 8.9e-8; gradients finite |
| xformers `memory_efficient_attention`, bf16 (`fa2F@2.5.7-pt`) | matches SDPA exactly |
| xformers fp32 local attention (`cutlassF-pt`, patched) | matches dense reference to 9.5e-7; gradients finite |
| tiny MOTOR+ chain on GPU (pretrain device `auto`, predict device `cuda`, test fixture; measured before the meds-algorithm port) | 115 pretrain steps on CUDA; `predict` scored 24/24 keys on CUDA; peak GPU memory 21.5 MiB; 68 s |

Use the GPU environment by running the same commands with `.venv-gpu/bin/motor-plus` (renamed from
`meds-model` in the meds-algorithm port; or
`.venv-gpu/bin/python -m pytest ...`). `pretrain.device` defaults to `auto` (the Trainer picks CUDA)
and `predict.device` to `cuda`, as in femr_runner.
