import torch.nn as nn


class Inverted(nn.Module):
    def __init__(self, in_size, out_size=1, activation=None, dropout=None):
        super(Inverted, self).__init__()
        self.in_size = in_size
        activation_dictionary = {
            'relu': nn.ReLU(),
            'gelu': nn.GELU(),
            'leakyrelu': nn.LeakyReLU(),
            'selu': nn.SELU()
        }
        self.activation = activation_dictionary[activation]

        self.sublayer = nn.Sequential(
            nn.Linear(in_size, int(0.5 * in_size)),
            self.activation,
        )
        in_size = int(0.5 * in_size)

        self.fc = nn.Sequential(nn.Linear(in_size, out_size))

    def forward(self, feats):
        x = self.sublayer(feats)
        x = self.fc(x)

        return feats, x