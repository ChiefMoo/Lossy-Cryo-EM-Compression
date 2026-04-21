import torch
import torch.nn as nn
import numpy as np

from quantizer import Quantizer


class HashEmbedding(nn.Module):
    def __init__(self, opt, n_levels=16, n_features_per_level=2,
                log2_hashmap_size=24, base_resolution=16, finest_resolution=256):
        super(HashEmbedding, self).__init__()

        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.log2_hashmap_size = log2_hashmap_size
        self.base_resolution = base_resolution
        self.finest_resolution = finest_resolution

        self.device = opt.device
        self.bounds = torch.tensor(opt.bounds, dtype=torch.float).to(self.device)

        self.b = np.exp((np.log(self.finest_resolution) - np.log(self.base_resolution)) / (n_levels - 1))
        self.resolutions = torch.tensor([np.floor(self.base_resolution * self.b ** i) for i in range(n_levels)])
        self.resolutions = self.resolutions.float().to(self.device)

        self.embed_types = torch.tensor([int(self.resolutions[i].item() + 1) ** 3 < 2 ** self.log2_hashmap_size for i in
                            range(n_levels)]).to(self.device)
        for i in range(self.embed_types.shape[0]):
            if not self.embed_types[i]:
                self.embed_type_separator = i
                break

        embed_size_list = [min(int(self.resolutions[i].item() + 1) ** 3, 2 ** self.log2_hashmap_size) for i in
                            range(n_levels)]
        self.embed_sizes = torch.tensor(embed_size_list).to(self.device)
        self.embed_offset = torch.tensor([0] + embed_size_list[:-1]).to(self.device)
        for i in range(1, self.embed_types.shape[0]):
            self.embed_offset[i] = self.embed_offset[i - 1] + self.embed_offset[i]
        self.embed_offset.unsqueeze(0)

        self.embedding = nn.Embedding(torch.sum(self.embed_sizes).item(), self.n_features_per_level)
        nn.init.uniform_(self.embedding.weight, a=-0.0001, b=0.0001)
        self.quantizer = Quantizer()
        self.box_offsets = torch.tensor([[[i, j, k] for i in [0, 1] for j in [0, 1] for k in [0, 1]]],
                                        device=self.device).unsqueeze(0)

    # x: (batch_size, 3)
    def forward(self, x):
        # features: (batch_size * 8 * n_levels, n_features_per_level)
        # min_voxel_vertex/voxel_max_vertex: (batch_size, n_levels, 3)
        features, min_voxel_vertex, max_voxel_vertex = self.get_vertices(x)
        features = self.quantizer(features)

        # (batch_size, 8, n_levels, n_features_per_level)
        features = features.reshape(-1, 8, self.n_levels, self.n_features_per_level)
        # (batch_size, 8, n_levels, n_features_per_level) -> (batch_size, n_levels, 8, n_features_per_level)
        features = features.permute(0, 2, 1, 3)

        # y: (batch_size, n_levels, n_features_per_level)
        y = self.trilinear_interp(x, min_voxel_vertex, max_voxel_vertex, features)
        # (batch_size, n_levels, n_features_per_level) -> (batch_size, n_levels * n_features_per_level)
        y = y.reshape(-1, self.n_levels * self.n_features_per_level)
        return y


    # x: (batch_size, 3)
    def get_vertices(self, x):
        # grid_size: (n_levels, 3)
        grid_size = (self.bounds + 1).unsqueeze(0) / self.resolutions.unsqueeze(1)

        # min_grid_vertex: (batch_size, n_levels, 3)
        min_grid_vertex = torch.floor(x.unsqueeze(1) / grid_size.unsqueeze(0)).int()

        # grid_vertexes: (batch_size, n_levels, 8, 3)
        grid_vertexes = min_grid_vertex.unsqueeze(2) + self.box_offsets

        # (batch_size, n_levels, 8, 3) -> (batch_size, 8, n_levels, 3)
        grid_vertexes = grid_vertexes.permute(0, 2, 1, 3)
        gv_shape = grid_vertexes.shape

        # (batch_size * 8, n_levels, 3)
        grid_vertexes = grid_vertexes.reshape(-1, gv_shape[2], gv_shape[3])

        # hash_indices: (batch_size * 8, n_levels)
        hash_indices = self.batch_hash(grid_vertexes)

        # embedding_indices: (batch_size * 8, n_levels)
        embedding_indices = (hash_indices + self.embed_offset)

        # features: (batch_size * 8 * n_levels, n_features_per_level)
        features = self.embedding(embedding_indices).reshape(-1, self.n_features_per_level)

        # min_voxel_vertex/voxel_max_vertex: (batch_size, n_levels, 3)
        min_voxel_vertex = min_grid_vertex * grid_size
        max_voxel_vertex = min_voxel_vertex + grid_size

        return features, min_voxel_vertex, max_voxel_vertex


    # coords: (batch_size * 8, n_levels, 3)
    def batch_hash(self, coords):
        primes = [2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]
        coords_left, coords_right = coords[:, :self.embed_type_separator, :], coords[:, self.embed_type_separator:, :]

        out_left = coords_left[..., 0] * self.resolutions[:self.embed_type_separator]**2 + \
            coords_left[..., 1] * self.resolutions[:self.embed_type_separator] + coords_left[..., 2]

        xor_result = torch.zeros_like(coords_right[..., 0])
        for i in range(coords.shape[-1]):
            xor_result ^= coords_right[..., i] * primes[i]
        out_right = xor_result & (self.embed_sizes[self.embed_type_separator:] - 1)

        return torch.cat([out_left, out_right], dim=-1).long()


    def trilinear_interp(self, x, voxel_min_vertex, voxel_max_vertex, voxel_embeds):
        '''
        x: B x 3
        voxel_min_vertex: B x N x 3
        voxel_max_vertex: B x N x 3
        voxel_embedds: B x N x 8 x 2
        '''
        weights = (x.unsqueeze(1) - voxel_min_vertex)/(voxel_max_vertex-voxel_min_vertex) # B x N x 3

        # step 1
        # 0->000, 1->001, 2->010, 3->011, 4->100, 5->101, 6->110, 7->111
        c00 = voxel_embeds[:, :, 0] * (1 - weights[:, :, 0][:, :, None]) + voxel_embeds[:, :, 4] * weights[:, :, 0][:, :, None]
        c01 = voxel_embeds[:, :, 1] * (1 - weights[:, :, 0][:, :, None]) + voxel_embeds[:, :, 5] * weights[:, :, 0][:, :, None]
        c10 = voxel_embeds[:, :, 2] * (1 - weights[:, :, 0][:, :, None]) + voxel_embeds[:, :, 6] * weights[:, :, 0][:, :, None]
        c11 = voxel_embeds[:, :, 3] * (1 - weights[:, :, 0][:, :, None]) + voxel_embeds[:, :, 7] * weights[:, :, 0][:, :, None]

        # step 2
        c0 = c00*(1-weights[:,:,1][:,:,None]) + c10*weights[:,:,1][:,:,None]
        c1 = c01*(1-weights[:,:,1][:,:,None]) + c11*weights[:,:,1][:,:,None]

        # step 3
        c = c0*(1-weights[:,:,2][:,:,None]) + c1*weights[:,:,2][:,:,None]

        return c


    def compress(self):
        embed_in = self.embedding.weight
        max_embeds = torch.max(embed_in, dim=0).values
        min_embeds = torch.min(embed_in, dim=0).values
        embed_in = (embed_in - min_embeds) / (max_embeds - min_embeds) * 2 - 1
        strings = self.quantizer.compress(embed_in)
        return strings, max_embeds, min_embeds


    def decompress(self, strings, max_embeds, min_embeds):
        embed_out = self.quantizer.decompress(strings)
        embed_out = embed_out.to(max_embeds.device)
        embed_out = 0.5 * (embed_out + 1) * (max_embeds - min_embeds) + min_embeds
        self.embedding.weight = nn.Parameter(embed_out)




import tinycudann as tcnn


class HashEmbeddingTCNN(nn.Module):
    def __init__(self, opt, n_levels=16, n_features_per_level=2,
                log2_hashmap_size=24, base_resolution=16, finest_resolution=256):
        super(HashEmbeddingTCNN, self).__init__()

        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.device = opt.device
        self.bounds = torch.tensor(opt.bounds, dtype=torch.float).to(self.device)
        
        # tcnn configuration
        config = {
            "encoding": {
                "otype": "HashGrid",
                "n_levels": n_levels,
                "n_features_per_level": n_features_per_level,
                "log2_hashmap_size": log2_hashmap_size,
                "base_resolution": base_resolution,
                "per_level_scale": np.exp((np.log(finest_resolution) - np.log(base_resolution)) / (n_levels - 1)),
            }
        }
        
        # hash grid encoding
        self.encoder = tcnn.Encoding(3, config["encoding"], dtype = torch.float)
        # quantizer
        self.quantizer = Quantizer()

    def forward(self, x):
        
        # input of tinycudann be in [0,1]
        x = x / self.bounds
  
        y = self.encoder(x)

        y = self.quantizer(y)
            
        
        return y

    def compress(self):
        # 获取哈希表的参数
        params = self.encoder.params
        
        # 量化参数
        max_embeds = torch.max(params, dim=0).values
        min_embeds = torch.min(params, dim=0).values
        normalized_params = (params - min_embeds) / (max_embeds - min_embeds) * 2 - 1
        
        # 使用量化器压缩
        strings = self.quantizer.compress(normalized_params)
        return strings, max_embeds, min_embeds

    def decompress(self, strings, max_embeds, min_embeds):
        # 解压缩参数
        decompressed_params = self.quantizer.decompress(strings)
        decompressed_params = decompressed_params.to(max_embeds.device)
        
        # 反归一化
        params = 0.5 * (decompressed_params + 1) * (max_embeds - min_embeds) + min_embeds
        
        # 更新哈希表参数
        self.encoder.params.data.copy_(params)
