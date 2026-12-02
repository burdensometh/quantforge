"""Symmetric int8 quantization and executable graph models."""
from .compiler import Compilation, compile_model
from .model import AddChannelScales, DenseParameters, IntModel, IntNode
from .plan import ExecutionPlan, prepare

# Descriptive aliases for the per-channel Add scale block.
AddScales = AddChannelScales
ChannelAddScales = AddChannelScales

__all__ = ["AddChannelScales", "AddScales", "ChannelAddScales", "Compilation",
           "DenseParameters", "ExecutionPlan", "IntModel", "IntNode",
           "compile_model", "prepare"]
