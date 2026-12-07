
import torch.nn as nn

from model_baseline.strain_cnn_v1 import StrainCNN


class StrainCNNModelC(StrainCNN):
    """
    Model C: Paired Ideal + Perturbed XRD CNN.

    Input:  (B, 2, 3500)
    Output: (B, 1) predicted scaled strain RMS

    Model A architecture is retained except for
    the first Conv1d input channels: 1 -> 2.
    """

    def __init__(self):
        # Construct a fresh Model A architecture.
        super().__init__()

        # Find the first Conv1d layer.
        first_name = None
        first_conv = None

        for name, module in self.named_modules():
            if isinstance(module, nn.Conv1d):
                first_name = name
                first_conv = module
                break

        if first_conv is None:
            raise RuntimeError("No Conv1d layer found")

        if first_conv.in_channels != 1:
            raise RuntimeError(
                "Expected Model A first Conv1d "
                "to have 1 input channel"
            )

        # Create the same convolution layer
        # with two input channels instead of one.
        new_conv = nn.Conv1d(
            in_channels=2,
            out_channels=first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            dilation=first_conv.dilation,
            groups=first_conv.groups,
            bias=first_conv.bias is not None,
            padding_mode=first_conv.padding_mode,
        )

        # Replace the original first Conv1d.
        parts = first_name.split(".")
        parent = self

        for part in parts[:-1]:
            parent = getattr(parent, part)

        setattr(parent, parts[-1], new_conv)

        self.first_conv_name = first_name

