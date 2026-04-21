import numpy as np
import torch
import argparse
import os
import shutil
import json
import joblib
import py7zr
import types
from utils import Timer


from network import NeuralRepresentationNet


def get_decompress_parameters():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', '-f', required=True, help='path to compressed data')
    parser.add_argument('--config', '-c', required=True, help='path to compressed data config')
    parser.add_argument('--out', '-o', default='./block.npy', help='dir to output result')
    parser.add_argument("--cuda", action="store_true", help="Use cuda")
    parser.add_argument('--sample_size', type=int, default=32768, help='batch size')
    parser.add_argument('--bounds', '-b', type=int,  nargs='+',
                        help='reconstruct block bounds, default is to reconstruct full volume')
    parser.add_argument("--evaluate", "-e", action="store_true",
                        help="write out ground-truth, and predicted, volume at end of training")
    return parser.parse_args()


def decompress_7z(package_path):
    buffer_dir = os.path.dirname(f'{package_path}') + '/buffer'
    os.mkdir(buffer_dir)

    with py7zr.SevenZipFile(package_path, 'r') as archive:
        archive.extractall(path=buffer_dir)

    for root, dirs, files in os.walk(buffer_dir):
        if not dirs and files:
            params = joblib.load(f'{root}/{files[0]}')
            shutil.rmtree(buffer_dir)
            return params


def block_reconstruction(net, bounds, sample_size=32768):
    device = next(net.parameters()).device
    net.eval()
    with torch.no_grad():
        dims = [bounds[3] - bounds[0], bounds[4] - bounds[1], bounds[5] - bounds[2]]
        vol_res = torch.zeros(dims).to(device)

        l = 0
        for r in range(sample_size, dims[0] * dims[1] * dims[2] + sample_size, sample_size):
            r = min(r, dims[0] * dims[1] * dims[2])
            indexes = torch.arange(l, r)
            block_coords = torch.zeros(r-l, 3, dtype=torch.int)
            block_coords[:, 2] = indexes % dims[2]
            block_coords[:, 1] = (indexes // dims[2]) % dims[1]
            block_coords[:, 0] = indexes // (dims[2] * dims[1])
            coords = block_coords.clone()
            coords[:, 0] = block_coords[:, 0] + bounds[0]
            coords[:, 1] = block_coords[:, 1] + bounds[1]
            coords[:, 2] = block_coords[:, 2] + bounds[2]
            vol_res[block_coords[:, 0], block_coords[:, 1], block_coords[:, 2]] = net(coords.float().to(device)).squeeze()
            l = r

        return vol_res


# example
# python decompresser.py -f D:/compress/ondemand/compressed.7z -c D:/compress/ondemand/config.json -b 0 10 20 100 120 130

# python decompresser.py -f C:\Users\Administrator\Desktop\CVMJ\benchmark exploration tool\cryo-visualization\compressed\EMD-2721\50\compressed.7z -c C:\Users\Administrator\Desktop\CVMJ\benchmark exploration tool\cryo-visualization\compressed\EMD-2721\50\config.json 35 35 35 175 315 315
if __name__ == '__main__':
    # args = get_decompress_parameters()

    # print('loading config...')
    # with open(args.config, 'r') as f:
    #     net_params = json.load(f)
    # net_params = types.SimpleNamespace(**net_params)
    # net = NeuralRepresentationNet(net_params).cuda()
    # print('done')

    # print('decompressing net...')
    # params = decompress_7z(args.file)
    # net.decompress(params)
    # print('done')

    # print('reconstructing...')
    # bounds = args.bounds if args.bounds is not None else [0, 0, 0] + net_params.bounds
    # reconstruction_vol = block_reconstruction(net, bounds, args.sample_size)
    # print('done')

    # print('saving reconstructed block...')
    # np.save(args.out, reconstruction_vol.cpu().numpy())
    # print('done')



    args = get_decompress_parameters()

    print('loading config...')
    with open(args.config, 'r') as f:
        net_params = json.load(f)
    net_params = types.SimpleNamespace(**net_params)
    net = NeuralRepresentationNet(net_params).cuda()
    print('done')

    timer = Timer()
    print('decompressing net...')
    params = decompress_7z(args.file)
    
    
    net.decompress(params)
    

    print('reconstructing...')
    bounds = args.bounds if args.bounds is not None else [0, 0, 0] + net_params.bounds
    reconstruction_vol = block_reconstruction(net, bounds, args.sample_size)
    print('done')

    print(f'{timer.count_from_start():.4f}')

    # print('saving reconstructed block...')
    np.save(args.out, reconstruction_vol.cpu().numpy())

    # print('done')
