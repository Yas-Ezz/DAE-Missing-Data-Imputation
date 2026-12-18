"""Small feed-forward DAEs for the controlled 2 × 2 comparison."""
from torch import nn

ARCHITECTURES = {
    "DAE-01": (23, 12, 6, 12, 23),
    "DAE-02": (23, 30, 37, 44, 37, 30, 23),
    "DAE-03": (46, 12, 6, 12, 23),
    "DAE-04": (46, 30, 37, 44, 37, 30, 23),
}


class DenoisingAutoencoder(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.widths = ARCHITECTURES[architecture]
        self.mask_aware = self.widths[0] == 2 * self.widths[-1]
        layers = []
        for index, (inputs, outputs) in enumerate(zip(self.widths, self.widths[1:])):
            layers.append(nn.Linear(inputs, outputs))
            if index < len(self.widths) - 2:
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

