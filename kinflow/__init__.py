"""KinFlow inference package."""

from .model import KinshipFlowNet as KinshipFlowNet

__all__ = ['KinshipFlowNet', 'KinFlowPipeline']


def __getattr__(name):
    if name == 'KinFlowPipeline':
        from .pipeline import KinFlowPipeline
        return KinFlowPipeline
    raise AttributeError(name)
