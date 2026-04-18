from oscrc.models.image_resnet import CifarResNet18
from oscrc.models.tabular_mlp import TabularMLP, TrainResult
from oscrc.models.wrappers import PredictorWrapper, PredictionOutput

__all__ = ["TabularMLP", "TrainResult", "PredictorWrapper", "PredictionOutput", "CifarResNet18"]
