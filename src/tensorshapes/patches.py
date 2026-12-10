"""Temporary patches that keep symbolic sizes symbolic while modules are built on fake tensors.

Weight initialization does arithmetic like ``math.sqrt(fan_in)``, which would force a symbolic size into a
concrete number (a "specialization"). Initialization doesn't affect shapes, so it is switched off.
"""

from __future__ import annotations

import logging
import math
import numbers
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch
import torch.nn.init

# Library code checks ``isinstance(size, numbers.Integral)`` (e.g. nn.LayerNorm) before iterating a size.
numbers.Integral.register(torch.SymInt)

# FakeTensor logs every failed meta kernel with a full traceback; failures are reported as diagnostics.
logging.getLogger("torch._subclasses.fake_tensor").setLevel(logging.CRITICAL)


@contextmanager
def symbolic_friendly_torch() -> Iterator[None]:
    with ExitStack() as stack:
        for name in dir(torch.nn.init):
            function = getattr(torch.nn.init, name)
            if name.endswith("_") and not name.startswith("_") and callable(function):
                stack.enter_context(_patched(torch.nn.init, name, _return_first_argument))
        for cls in _torch_module_classes():
            for method in ("reset_parameters", "_reset_parameters"):
                if method in cls.__dict__:
                    stack.enter_context(_patched(cls, method, _do_nothing))
        stack.enter_context(_patched(math, "sqrt", _symbolic_sqrt(math.sqrt)))
        # Argument validation checks values (data-dependent), which is meaningless and slow on fake tensors.
        stack.enter_context(_distribution_validation(False))
        # Random factories reject symbolic sizes when given a generator; which generator is used can't change shapes.
        for name in _RANDOM_FUNCTIONS:
            if hasattr(torch, name):
                stack.enter_context(_patched(torch, name, _without_generator(getattr(torch, name))))
        for name in _RANDOM_METHODS:
            stack.enter_context(_patched_method(torch.Tensor, name))
        yield


@contextmanager
def _patched(owner: Any, name: str, replacement: Any) -> Iterator[None]:
    original = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        setattr(owner, name, original)


_RANDOM_FUNCTIONS = ("rand", "randn", "randint", "randperm", "normal", "bernoulli", "multinomial", "poisson")
_RANDOM_METHODS = ("uniform_", "normal_", "bernoulli_", "random_", "exponential_", "cauchy_", "geometric_")


def _without_generator(function):
    def call(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("generator", None)
        return function(*args, **kwargs)

    return call


@contextmanager
def _patched_method(cls: type, name: str) -> Iterator[None]:
    had_own = name in cls.__dict__
    original = getattr(cls, name)
    setattr(cls, name, _without_generator(original))
    try:
        yield
    finally:
        if had_own:
            setattr(cls, name, original)
        else:
            delattr(cls, name)


@contextmanager
def _distribution_validation(enabled: bool) -> Iterator[None]:
    distribution = torch.distributions.Distribution
    previous = distribution._validate_args
    distribution.set_default_validate_args(enabled)
    try:
        yield
    finally:
        distribution.set_default_validate_args(previous)


def _torch_module_classes() -> list[type]:
    found, pending = [], [torch.nn.Module]
    while pending:
        cls = pending.pop()
        found.append(cls)
        pending.extend(cls.__subclasses__())
    return [cls for cls in found if cls.__module__.startswith("torch.")]


def symbolic_len(value: Any) -> Any:
    """``len`` that keeps a tensor's symbolic first dim symbolic (the builtin must return a plain int)."""
    if isinstance(value, torch.Tensor) and value.dim() > 0 and isinstance(value.shape[0], torch.SymInt):
        return value.shape[0]
    return len(value)


def _return_first_argument(tensor: Any, *args: Any, **kwargs: Any) -> Any:
    return tensor


def _do_nothing(*args: Any, **kwargs: Any) -> None:
    return None


def _symbolic_sqrt(original):
    def sqrt(value):
        if isinstance(value, (torch.SymInt, torch.SymFloat)):
            return torch._sym_sqrt(value)
        return original(value)

    return sqrt
