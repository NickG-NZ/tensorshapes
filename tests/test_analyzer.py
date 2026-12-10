import sys
import textwrap
from pathlib import Path

import pytest

from tensorshapes.analyzer import analyze_file
from tensorshapes.report import AnalysisResult


def analyze(tmp_path: Path, source: str, name: str = "subject.py") -> tuple[AnalysisResult, list[str]]:
    source = textwrap.dedent(source).lstrip()
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return analyze_file(str(path)), source.splitlines()


def label(result: AnalysisResult, lines: list[str], line_contains: str, text: str, kind: str | None = None) -> str:
    """The label of the hint whose range covers exactly `text` on the line containing `line_contains`."""
    line = next(i for i, content in enumerate(lines) if line_contains in content)
    for hint in result.hints:
        start_line, start, end_line, end = hint.range
        if start_line == line == end_line and lines[line][start:end] == text and (kind is None or hint.kind == kind):
            return hint.label
    raise AssertionError(f"no hint for {text!r} on line {line + 1}: {[h for h in result.hints if h.range[0] == line]}")


def test_literal_sizes(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch

        def make():
            grid = torch.zeros(3, 172, 8)
            return grid.sum(dim=1)
        """,
    )
    assert label(result, lines, "grid =", "grid") == "(3, 172, 8)"
    assert label(result, lines, "return", "grid.sum(dim=1)") == "(3, 8)"


def test_int_parameters_become_named_dims(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch

        def make(batch: int, steps: int, features=64):
            x = torch.randn(batch, steps, features)
            both = torch.cat([x, x], dim=1)
            n = x.shape[1] * 2
            return both
        """,
    )
    assert label(result, lines, "x = torch", "x") == "(batch, steps, features)"
    assert label(result, lines, "both =", "both") == "(batch, 2*steps, features)"
    assert label(result, lines, "n =", "n") == "= 2*steps"


def test_jaxtyping_and_annotated_inputs(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        from typing import Annotated
        import torch
        from jaxtyping import Float
        from torch import Tensor

        def attend(q: Float[Tensor, "B H T C"], k: Annotated[Tensor, "B H S C"]):
            scores = q @ k.transpose(-2, -1)
            return scores
        """,
    )
    assert label(result, lines, "def attend", "q", kind="parameter") == "(B, H, T, C)"
    assert label(result, lines, "def attend", "k", kind="parameter") == "(B, H, S, C)"
    assert label(result, lines, "scores =", "scores") == "(B, H, T, S)"


def test_dims_unify_with_concrete_module_sizes(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch.nn as nn
        from jaxtyping import Float
        from torch import Tensor

        def project(x: Float[Tensor, "B D"]):
            layer = nn.Linear(128, 4)
            y = layer(x)
            return y
        """,
    )
    assert result.functions[0].status == "ok"
    assert label(result, lines, "y = layer", "y") == "(B, 4)"
    assert label(result, lines, "def project", "x", kind="parameter") == "(B, 128)"


def test_module_constructor_and_config_sizes_stay_symbolic(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        from dataclasses import dataclass
        import torch.nn as nn
        from jaxtyping import Float
        from torch import Tensor

        @dataclass
        class Config:
            width: int = 256
            heads: int = 4

        class Mixer(nn.Module):
            def __init__(self, cfg: Config):
                super().__init__()
                self.norm = nn.LayerNorm(cfg.width)
                self.up = nn.Linear(cfg.width, 4 * cfg.width)

            def forward(self, x: Float[Tensor, "B T D"]):
                h = self.up(self.norm(x))
                return h.view(*h.shape[:-1], 4, -1)
        """,
    )
    assert result.functions[0].status == "ok", result.functions
    assert label(result, lines, "h = self", "h") == "(B, T, 4*D)"
    assert label(result, lines, "return h.view", "h.view(*h.shape[:-1], 4, -1)") == "(B, T, 4, D)"


def test_config_field_names_are_shown(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        from dataclasses import dataclass
        import torch

        @dataclass
        class Config:
            vocab: int = 1000
            width: int = 64

        def table(cfg: Config):
            weights = torch.empty(cfg.vocab, cfg.width)
            return weights
        """,
    )
    assert label(result, lines, "weights =", "weights") == "(cfg.vocab, cfg.width)"


def test_shape_errors_become_diagnostics_with_named_dims(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch.nn as nn
        from jaxtyping import Float
        from torch import Tensor

        def broken(x: Float[Tensor, "B 128"]):
            return nn.Linear(256, 10)(x)
        """,
    )
    assert result.functions[0].status == "error"
    (diagnostic,) = [d for d in result.diagnostics if d.severity == "warning"]
    assert diagnostic.range[0] == 5
    assert "[B, 128] X [256, 10]" in diagnostic.message


def test_return_annotation_mismatch(tmp_path):
    result, _ = analyze(
        tmp_path,
        """
        import torch
        from jaxtyping import Float
        from torch import Tensor

        def double(x: Float[Tensor, "B T"]) -> Float[Tensor, "B T"]:
            return torch.cat([x, x], dim=1)

        def fine(x: Float[Tensor, "B T"]) -> Float[Tensor, "B T"]:
            return x * 2
        """,
    )
    warnings = [d for d in result.diagnostics if d.severity == "warning"]
    assert len(warnings) == 1
    assert "returns (B, 2*T) but is annotated (B, T)" in warnings[0].message
    assert warnings[0].range[0] == 4


def test_shapes_that_change_in_a_loop_show_every_variant(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch

        def grow(n: int):
            x = torch.ones(n)
            for _ in range(2):
                x = torch.cat([x, x])
            return x
        """,
    )
    assert label(result, lines, "x = torch.cat", "x") == "(2*n) | (4*n)"


def test_data_dependent_sizes_are_unknown(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        from jaxtyping import Float
        from torch import Tensor

        def positive(x: Float[Tensor, "N D"]):
            kept = x[x[:, 0] > 0]
            return kept
        """,
    )
    assert label(result, lines, "kept =", "kept") == "(?, D)"


def test_unsupported_inputs_are_skipped_with_a_reason(tmp_path):
    result, _ = analyze(
        tmp_path,
        """
        import torch

        def load(path: str):
            return torch.load(path)
        """,
    )
    (function,) = result.functions
    assert function.status == "skipped"
    assert "'path'" in function.message


def test_unannotated_tensors_get_a_guessed_rank_from_usage(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch

        def split_heads(x, heads: int):
            batch, steps, width = x.shape
            return x.view(batch, steps, heads, -1)

        def last(x: torch.Tensor):
            return x[:, :, -1]
        """,
    )
    assert [f.status for f in result.functions] == ["ok", "ok"]
    assert "x: rank 3" in result.functions[0].message
    assert label(result, lines, "def split_heads", "x", kind="parameter") == "(x0, x1, x2)"
    assert label(result, lines, "return x.view", "x.view(batch, steps, heads, -1)") == "(x0, x1, heads, x2//heads)"
    assert label(result, lines, "return x[:, :, -1]", "x[:, :, -1]") == "(x0, x1)"


def test_guessed_dims_take_the_names_of_sizes_they_meet(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch
        from torch import nn

        class Policy(nn.Module):
            def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (64, 64)):
                super().__init__()
                layers, width = [], obs_dim
                for size in hidden:
                    layers += [nn.Linear(width, size), nn.ReLU()]
                    width = size
                self.body = nn.Sequential(*layers, nn.Linear(width, act_dim))

            def forward(self, obs):
                actions = self.body(obs)
                return actions.reshape(len(obs), -1)

        class Agent:
            def __init__(self, policy: Policy):
                self.policy = policy

            def act(self, obs: torch.Tensor):
                return self.policy(obs).tanh()
        """,
    )
    assert [f.status for f in result.functions] == ["ok", "ok"], result.functions
    assert label(result, lines, "def forward", "obs", kind="parameter") == "(obs0, obs_dim)"
    assert label(result, lines, "actions = self.body", "actions") == "(obs0, act_dim)"
    assert label(result, lines, "return actions.reshape", "actions.reshape(len(obs), -1)") == "(obs0, act_dim)"
    tanh = label(result, lines, "return self.policy(obs).tanh()", "self.policy(obs).tanh()")
    assert tanh == "(obs0, act_dim)"


def test_rank_checks_and_shape_comparisons_pin_guessed_ranks(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch
        from torch import nn

        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(96, 16, 1)

            def forward(self, maps, robot):
                if maps.ndim != 5 or robot.shape != (len(maps), 24):
                    raise ValueError("bad inputs")
                features = self.conv(maps.flatten(0, 1))
                return features.mean((-2, -1)).reshape(len(maps), -1)
        """,
    )
    assert result.functions[0].status == "ok", result.functions
    assert label(result, lines, "def forward", "maps", kind="parameter") == "(maps0, maps1, 96, maps3, maps4)"
    assert label(result, lines, "def forward", "robot", kind="parameter") == "(maps0, 24)"
    pooled = label(result, lines, "return features", "features.mean((-2, -1)).reshape(len(maps), -1)")
    assert pooled == "(maps0, 16*maps1)"


def test_runaway_functions_hit_the_time_budget(tmp_path):
    source = """
        import torch

        def spin(n: int):
            x = torch.zeros(n)
            while True:
                x = x + 1
        """
    path = tmp_path / "spin.py"
    path.write_text(textwrap.dedent(source).lstrip())
    result = analyze_file(str(path), time_budget_per_function=0.5)
    (function,) = result.functions
    assert function.status == "error"
    assert "time budget" in function.message


def test_module_level_tensors_and_future_annotations(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        from __future__ import annotations
        import torch
        from jaxtyping import Float
        from torch import Tensor

        TABLE = torch.zeros(10, 3)

        def lookup(index: Float[Tensor, "N"]) -> Float[Tensor, "N 3"]:
            rows = TABLE[index.long()]
            return rows
        """,
    )
    assert label(result, lines, "TABLE =", "TABLE") == "(10, 3)"
    assert label(result, lines, "rows =", "rows") == "(N, 3)"
    assert not [d for d in result.diagnostics if d.severity == "warning"]


def test_package_relative_imports(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "sizes.py").write_text("WIDTH = 12\n")
    result, lines = analyze(
        tmp_path,
        """
        import torch
        from .sizes import WIDTH

        def make(n: int):
            out = torch.zeros(n, WIDTH)
            return out
        """,
        name="pkg/model.py",
    )
    assert label(result, lines, "out =", "out") == "(n, 12)"


def test_columns_are_utf16(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch

        def make():
            é = "🙂"; x = torch.zeros(2)
            return x
        """,
    )
    line = lines.index('    é = "🙂"; x = torch.zeros(2)')
    (hint,) = [h for h in result.hints if h.range[0] == line and h.kind == "assign"]
    assert hint.range[1] == lines[line].encode("utf-16-le").decode("utf-16-le").index("x =") + 1


@pytest.mark.parametrize("statement", ["if __name__ == '__main__':\n    raise SystemExit(1)", "main()"])
def test_scripts_entry_code_is_not_run(tmp_path, statement):
    result, _ = analyze(tmp_path, "import torch\n\ndef main():\n    raise SystemExit(1)\n\n" + statement + "\n")
    assert all(d.severity != "warning" for d in result.diagnostics)


def test_value_checks_take_the_branch_that_does_not_raise(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch

        class Mapping:
            def __init__(self, lower: torch.Tensor, upper: torch.Tensor, zero: torch.Tensor):
                if not torch.all(torch.isfinite(lower) & (lower < upper)):
                    raise ValueError("ranges must be increasing")
                if torch.any(zero & (lower > 0)):
                    raise ValueError("zero origin needs a range around 0")
                self.offset = torch.where(zero, 0.0, (upper + lower) / 2)

            def target(self, action: torch.Tensor) -> torch.Tensor:
                return self.offset + action
        """,
    )
    assert result.functions[0].status == "ok", result.functions
    assert label(result, lines, "def target", "action", kind="parameter") == "(lower0, lower1)"


def test_optional_tensors_are_tried_when_the_function_needs_them(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        from torch import Tensor
        from jaxtyping import Float

        def fuse(x: Float[Tensor, "B D"], video: Float[Tensor, "B T D"] | None = None, joints: Tensor | None = None):
            if video is None and joints is None:
                raise ValueError("a video or joint reference is required")
            context = video.mean(1) if video is not None else joints
            return x + context
        """,
    )
    (function,) = result.functions
    assert function.status == "ok", function
    assert "given video, joints" in function.message
    assert label(result, lines, "context =", "context") == "(B, D)"


def test_parent_package_importing_the_module_is_not_circular(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("from .sizes import WIDTH\nfrom .model import make\n")
    (tmp_path / "pkg" / "sizes.py").write_text("WIDTH = 7\n")
    result, lines = analyze(
        tmp_path,
        """
        import torch
        from pkg import WIDTH

        def make(n: int):
            out = torch.zeros(n, WIDTH)
            return out
        """,
        name="pkg/model.py",
    )
    assert not [d for d in result.diagnostics if "module-level" in d.message], result.diagnostics
    assert label(result, lines, "out =", "out") == "(n, 7)"


def test_base_exceptions_from_module_code_are_contained(tmp_path):
    result, _ = analyze(
        tmp_path,
        """
        import torch

        class Skipped(BaseException):
            pass

        raise Skipped("like pytest.skip at import time")
        """,
    )
    assert [d.severity for d in result.diagnostics] == ["info"]


def test_test_functions_are_not_run(tmp_path):
    result, _ = analyze(
        tmp_path,
        """
        import torch

        def test_writes_files(tmp_path):
            open("side-effect.txt", "w").write("ran")

        def helper(n: int):
            return torch.zeros(n)
        """,
    )
    assert [f.name for f in result.functions] == ["helper"]
    assert not (tmp_path / "side-effect.txt").exists()


def test_concat_sums_sizes_and_guessed_ranks_are_searched_per_parameter(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch
        from jaxtyping import Float
        from torch import Tensor

        def fuse(image: Float[Tensor, "B C H W"], history: Float[Tensor, "B T J"]):
            features = torch.cat([image.mean((-2, -1)), history.flatten(1)], dim=-1)
            padded = torch.cat([history, history[:, -1:]], dim=1)
            return features, padded

        def fuse_plain(image, joints):
            pooled = image.mean((-2, -1))
            features = torch.cat([pooled, joints], dim=-1)
            return features
        """,
    )
    assert [f.status for f in result.functions] == ["ok", "ok"], result.functions
    assert label(result, lines, "features = torch.cat([image", "features") == "(B, C + J*T)"
    assert label(result, lines, "padded =", "padded") == "(B, T + 1, J)"
    assert label(result, lines, "def fuse_plain", "image", kind="parameter") == "(image0, image1, image2, image3)"
    assert label(result, lines, "features = torch.cat([pooled", "features") == "(image0, image1 + joints1)"


def test_validation_checks_steer_guessed_shapes_and_optional_branches_run(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch
        from torch import Tensor, nn

        class Head(nn.Module):
            def __init__(self, mean: Tensor, scale: Tensor):
                super().__init__()
                mean, scale = mean.flatten(), scale.flatten()
                if mean.shape not in ((24,), (96,)) or scale.shape != mean.shape:
                    raise ValueError("bad statistics")
                self.register_buffer("mean", mean)
                self.register_buffer("scale", scale)

            def forward(self, maps: Tensor, robot: Tensor, future: Tensor | None = None) -> Tensor:
                if maps.ndim != 5 or robot.shape != (len(maps), self.mean.numel()):
                    raise ValueError("bad inputs")
                if future is None:
                    plan = maps.new_zeros(len(maps), 3)
                else:
                    if future.shape != (len(maps), 3, *maps.shape[2:]):
                        raise ValueError("bad future")
                    plan = future.mean((2, 3, 4))
                return torch.cat([plan, (robot - self.mean) / self.scale], dim=1)
        """,
    )
    assert result.functions[0].status == "ok", result.functions
    assert label(result, lines, "def __init__", "mean", kind="parameter") in ("(24)", "(96)")
    assert label(result, lines, "def __init__", "scale", kind="parameter") in ("(24)", "(96)")
    future = label(result, lines, "def forward", "future", kind="parameter")
    assert future == "(maps0, 3, maps2, maps3, maps4)"
    assert label(result, lines, "plan = future", "plan") == "(maps0, 3)"
    assert not [d for d in result.diagnostics if d.severity in ("warning", "error")], result.diagnostics


def test_checks_that_reject_guessed_inputs_are_not_reported_as_shape_errors(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch

        def project(points):
            if points.dtype != torch.float64:
                raise TypeError("points must be float64")
            return points @ points.T
        """,
    )
    assert result.functions[0].status == "unresolved", result.functions
    assert "annotate points" in result.functions[0].message
    assert [d.severity for d in result.diagnostics] == ["hint"]
    definition = next(i for i, line in enumerate(lines) if line.startswith("def project"))
    assert result.diagnostics[0].range[0] == definition  # on the function name, not the raise


def test_results_inside_library_modules_are_not_shown_at_the_call(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import torch
        from jaxtyping import Float
        from torch import Tensor, nn

        def pool(maps: Float[Tensor, "B 96 H W"], stats: Float[Tensor, "*ticks F"]):
            spatial = nn.Sequential(nn.Conv2d(96, 16, 1), nn.GELU(), nn.AdaptiveAvgPool2d((3, 3)))
            pooled = spatial(maps)
            flat = stats.flatten()
            return pooled, flat
        """,
    )
    assert result.functions[0].status == "ok", result.functions
    assert label(result, lines, "pooled = spatial", "spatial(maps)", kind="expression") == "(B, 16, 3, 3)"
    assert label(result, lines, "def pool", "stats", kind="parameter") == "(ticks, F)"
    assert label(result, lines, "flat = stats", "flat") == "(F*ticks)"


def test_missing_packages_get_one_hint_and_do_not_block_other_functions(tmp_path):
    (tmp_path / "helpers.py").write_text("import not_installed_dep\n\nSCALE = 3\n")
    result, lines = analyze(
        tmp_path,
        """
        import torch
        from not_installed_pkg.policies import Policy
        from helpers import SCALE

        def run(policy: Policy, obs):
            return policy.act(obs)

        def grow(x: torch.Tensor, n: int):
            out = x.new_zeros(n, SCALE)
            return out
        """,
    )
    hints = [d for d in result.diagnostics if "is not installed in" in d.message]
    assert sorted(d.message.split()[1] for d in hints) == ["not_installed_dep", "not_installed_pkg"], hints
    assert all(d.severity == "hint" for d in hints)
    assert not [d for d in result.diagnostics if d.severity in ("info", "warning", "error")], result.diagnostics
    statuses = {f.name: (f.status, f.message) for f in result.functions}
    assert statuses["run"] == (
        "skipped",
        "'policy' is a not_installed_pkg.policies.Policy, and not_installed_pkg is not installed",
    )
    assert statuses["grow"][0] == "ok"
    assert label(result, lines, "out =", "out") == "(n, 3)"
    assert not [name for name in sys.modules if name.startswith("not_installed")]  # stand-ins are removed afterwards


def test_non_shape_failures_are_skipped_with_a_reason(tmp_path):
    result, lines = analyze(
        tmp_path,
        """
        import abc
        import argparse
        import torch

        class Task(abc.ABC):
            @abc.abstractmethod
            def reward(self, x: torch.Tensor) -> torch.Tensor: ...

            def scaled(self, x: torch.Tensor):
                return self.reward(x) * 2

        def cmd_train(args: argparse.Namespace):
            return args.steps

        def load(n: int):
            return torch.load(f"/nonexistent/{n}.pt")

        def allocate(n: int, device: torch.device | str):
            buffer = torch.zeros(n, 3, device=device)
            return buffer
        """,
    )
    statuses = {f.name: (f.status, f.message) for f in result.functions}
    assert statuses["Task.scaled"][0] == "skipped" and "abstract" in statuses["Task.scaled"][1]
    assert statuses["cmd_train"] == ("skipped", "'args' is parsed command-line arguments")
    assert statuses["load"][0] == "skipped" and statuses["load"][1].startswith("reads or writes files")
    assert statuses["allocate"][0] == "ok", statuses["allocate"]
    assert label(result, lines, "buffer =", "buffer") == "(n, 3)"
    assert not [d for d in result.diagnostics if d.severity in ("info", "warning", "error")], result.diagnostics
