import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class MLP(nn.Module):
    def __init__(self, input_size, output_size, hiddens=None, activation=F.leaky_relu):
        super(MLP, self).__init__()

        if hiddens is None:
            hiddens = [64, 64]
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation

        self.layers = [self.input_size]
        self.layers.extend(hiddens)
        self.layers.append(self.output_size)

        self.num_layers = len(self.layers) - 1

        self.net_layers = nn.ModuleList()
        for i in np.arange(self.num_layers):
            layer_in = self.layers[i]
            layer_out = self.layers[i+1]
            fc = nn.Linear(layer_in,layer_out)
            self.net_layers.append(fc)

    def forward(self,x):
        for _, net_layer in enumerate(self.net_layers):
            x = net_layer(x)
            x = self.activation(x)
        return x
