"""MUJICA (arXiv 2605.13058) for DHAV-Hy: GRU state estimator + SwAV, P3O
constrained PPO with reward and constraint critics, skill indicator/selector."""

from .algorithm import MujicaP3O  # noqa: F401
from .networks import MujicaActor, MujicaPolicyExport, SkillSelectorNet  # noqa: F401
