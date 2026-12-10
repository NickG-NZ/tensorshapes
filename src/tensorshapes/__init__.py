"""Infer symbolic PyTorch tensor shapes by running code on fake tensors with named symbolic sizes.

Entry point: ``tensorshapes.analyzer.analyze_file`` (kept out of this module so importing the package
does not import torch).
"""

from tensorshapes.report import AnalysisResult, Diagnostic, FunctionReport, ShapeHint

__all__ = ["AnalysisResult", "Diagnostic", "FunctionReport", "ShapeHint"]
