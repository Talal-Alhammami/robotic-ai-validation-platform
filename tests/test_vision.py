import numpy as np
import pytest
import torch

from robotic_ai.models import RobotActionCNN
from robotic_ai.simulation.robot import RobotState
from robotic_ai.vision.renderer import render_observation


def test_renderer_returns_rgb_image():
    image = render_observation(RobotState(50, 50, 0), (450, 450), [])
    assert image.size == (224, 224)
    assert image.mode == "RGB"


def test_renderer_rejects_small_image():
    with pytest.raises(ValueError):
        render_observation(RobotState(50, 50, 0), (450, 450), [], image_size=16)


def test_cnn_output_shape():
    model = RobotActionCNN()
    output = model(torch.zeros(2, 3, 224, 224))
    assert output.shape == (2, 3)


def test_cnn_rejects_wrong_input_shape():
    model = RobotActionCNN()
    with pytest.raises(ValueError):
        model(torch.zeros(1, 3, 128, 128))
