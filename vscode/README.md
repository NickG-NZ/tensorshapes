# Tensor Shapes

Hover any tensor in PyTorch code to see its symbolic shape, e.g. `torch.Tensor(B, n_heads, T, D//n_heads) float32`,
with inlay hints after assignments and warnings for shape errors.

Shapes are inferred by running each function in the file on fake tensors (no memory, no GPU) whose sizes are
named symbols taken from your annotations (`Float[Tensor, "B T D"]` or `Annotated[Tensor, "B T D"]`), int
parameters and config dataclasses.

Requires an interpreter with `torch` installed: the Python extension's selected interpreter is used unless
`tensorShapes.pythonPath` is set. Because it executes the analyzed module, it only runs in trusted workspaces.
