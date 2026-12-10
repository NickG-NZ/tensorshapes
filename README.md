# tensorshapes

![version 0.1.0](https://img.shields.io/badge/version-0.1.0-blue)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch 2.6+](https://img.shields.io/badge/pytorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)
![VS Code 1.85+](https://img.shields.io/badge/VS%20Code-1.85%2B-007ACC)
![jaxtyping optional](https://img.shields.io/badge/jaxtyping-optional-8A2BE2)
![uv](https://img.shields.io/badge/uv-managed-DE5FE9)
![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64)

Shows PyTorch tensor shapes in VS Code: `torch.Tensor(B, n_heads, T, D//n_heads)` instead of `torch.Tensor`.

![Inlay hints showing tensor shapes in an attention block](docs/vscode.png)

Each function in the file runs once on fake tensors whose sizes are symbols. The shapes that come out keep the
names of the variables they came from.

```python
def forward(self, x: Float[Tensor, "B T D"]):
    qkv = self.qkv(x)                       # (B, T, 3*D)
    q = q.view(B, T, self.n_heads, D // self.n_heads).transpose(1, 2)
                                            # (B, n_heads, T, D//n_heads)
def conv_stem(images: Float[Tensor, "N 3 H W"]):
    features = conv(images)                 # (N, 32, (H - 1)//2 + 1, (W - 1)//2 + 1)
def fuse(image: Float[Tensor, "B C H W"], history: Float[Tensor, "B T J"]):
    features = torch.cat([image.mean((-2, -1)), history.flatten(1)], -1)
                                            # (B, C + J*T)
def make_grid():
    grid = torch.zeros(3, 172, 8)           # (3, 172, 8)
```

## Install in VS Code

Build the extension (needs Node), then install it with Extensions → … → Install from VSIX:

```bash
sh vscode/scripts/package.sh
```

This produces `vscode/tensor-shapes-0.1.0.vsix`. The analyzer is bundled with the extension. It runs on the
interpreter selected in the Python extension, or on `tensorShapes.pythonPath`, which needs `torch` installed.
Shapes appear as hovers and inlay hints, and shape errors appear as diagnostics.

## How it works

- **Fake execution.** Functions run under PyTorch's `FakeTensorMode` with a symbolic `ShapeEnv`. Nothing is
  allocated and no compute happens. Weight initialisation is disabled while analysing.
- **Inputs.**
  - jaxtyping or `Annotated[Tensor, "B T D"]` dims become named symbols.
  - `int` parameters, dataclass config fields (`cfg.d_model`) and constructor arguments become symbols named
    after themselves.
  - Plain `Tensor` or unannotated parameters get a rank guessed from how they are used (`x.shape`
    unpacking, `ndim` checks, `permute`, indexing) and dims named `x0, x1, …`. The result is reported as
    "guessed" so you know to annotate.
- **Constraints.** When code needs two sizes to agree (`Linear(128)` applied to `x`), the analyzer solves for
  the hint, re-runs, and unifies the names: `x: (B, 128)`.
- **Data-dependent branches** (`if mask.any():`) are assumed taken, and flipped if that path raises.
- **Errors** become diagnostics at the failing line, e.g. `[B, 128] X [256, 10]`.

Entry points are top-level functions and methods (`forward`, etc.). Code under
`if __name__ == "__main__"`, `main`, and test files and functions is not run.

## Safety

Analysis imports the file and calls its functions, like a test runner does. It patches out obvious work
(weight init, random generators), but a function that writes files or talks to the network will still do so.
The VS Code extension does not run in untrusted workspaces.

## Command line

```bash
uv sync
```

```bash
uv run tensorshapes examples/transformer.py
```

`--json` prints machine-readable results, and `--server` speaks the JSON-lines protocol the extension uses.

Tested with torch 2.6, 2.9 and current. Typical files take 1–3 s; each function has a 5 s budget.

## Development

```bash
uv run pytest
```

```bash
uv run ruff check . && uv run ruff format --check .
```

```bash
cd vscode && npm test
```
