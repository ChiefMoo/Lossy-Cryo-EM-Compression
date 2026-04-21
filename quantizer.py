import torch
import numpy as np


class Quantizer(torch.nn.Module):
    def __init__(self):
        super(Quantizer, self).__init__()

    def forward(self, x):
        perm = np.arange(len(x.shape))
        perm[0], perm[1] = perm[1], perm[0]
        # Compute inverse permutation
        inv_perm = np.arange(len(x.shape))[np.argsort(perm)]

        x = x.permute(*perm).contiguous()
        shape = x.size()
        values = x.reshape(x.size(0), 1, -1)

        # Add noise or quantize
        outputs = self.quantize(values, "noise" if self.training else "inference")

        # Convert back to input tensor shape
        outputs = outputs.reshape(shape)
        outputs = outputs.permute(*inv_perm).contiguous()
        return outputs

    def quantize(self, inputs, mode, precision=8):
        if mode == "noise":
            half = float(0.5) / (1 << precision)
            noise = torch.empty_like(inputs).uniform_(-half, half)
            inputs = inputs + noise
            return inputs
        elif mode == "inference":
            return inputs.clone()
        elif mode == "symbols":
            return torch.round(inputs.clone() * (1 << (precision - 1))).int()
        else:
            raise ValueError(f'Invalid quantization mode: "{mode}"')

    def dequantize(self, inputs, precision=8, dtype=torch.float):
        outputs = inputs / (1<<(precision-1))
        return outputs.type(dtype)

    def compress(self, x):
        symbols = self.quantize(x, "symbols").clone()
        lists = torch.tensor(symbols, dtype=torch.int8).tolist()
        return lists

    def decompress(self, strings):
        outputs = torch.tensor(strings)
        return self.dequantize(outputs)



