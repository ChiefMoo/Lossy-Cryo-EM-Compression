import numpy as np
import torch.nn as nn

from embed import HashEmbedding
from embed import HashEmbeddingTCNN
from mlp import MLP


class NeuralRepresentationNet(nn.Module):
    def __init__(self, net_params):
        super(NeuralRepresentationNet, self).__init__()
        self.d_in = net_params.d_in
        self.d_out = net_params.d_out
        # self.embed = HashEmbedding(net_params, net_params.n_levels, net_params.n_features_per_level,
        #                            net_params.log2_hashmap_size, net_params.base_resolution, net_params.finest_resolution)
        self.embed = HashEmbeddingTCNN(net_params, net_params.n_levels, net_params.n_features_per_level,
                                   net_params.log2_hashmap_size, net_params.base_resolution, net_params.finest_resolution)

        self.mlp = MLP(net_params.n_levels * net_params.n_features_per_level, self.d_out, [net_params.mlp_width, net_params.mlp_width])

# 50 169.47 1.94

# 36.8691284445871
# 0.9528382766765079

# 36.82357694747997
# 0.9536202616305773

# 1.9825

# 52.51322065458203
# 0.9974438827124603

    def forward(self, inputs):
        out = inputs
        out = self.embed(out)
        out = self.mlp(out)
        return out

    def compress(self):
        strings, max_embed, min_embed = self.embed.compress()
        strings = np.array(strings, dtype=np.int8)
        mlp_model = self.mlp.state_dict()
        return {"strings": strings, "max_embed": max_embed, "min_embed": min_embed, "mlp": mlp_model}

    def decompress(self, inputs: dict):
        self.embed.decompress(inputs["strings"].tolist(), inputs["max_embed"], inputs["min_embed"])
        self.mlp.load_state_dict(inputs["mlp"])

