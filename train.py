import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

import argparse
import numpy as np
import logging
import json
import joblib
import py7zr
import time


from network import NeuralRepresentationNet
from data import VolumeDataset
from utils import Timer, TrainingStopper, configure_global_logger


def get_train_parameters():
    parser = argparse.ArgumentParser()

    parser.add_argument('--volume', '-v', required=True, help='path to volumetric dataset')
    parser.add_argument('--out', '-o', default='.', help='dir to output result')
    parser.add_argument('--compression_ratio', '-r', type=float, default=50, help='compression ratio')

    parser.add_argument("--cuda", action="store_true", help="Use cuda")

    parser.add_argument('--sample_size', type=int, default=512, help='batch size')
    parser.add_argument('--patch_size', type=int, default=64, help='sample size')
    parser.add_argument('--num_workers', type=int, default=8)

    parser.add_argument('--n_levels', type=int, default=16, help='number of embed levels')
    parser.add_argument('--n_features_per_level', type=int, default=2, help='number of features per level')
    parser.add_argument('--base_resolution', type=int, default=16, help='coarsest gird resolution')
    parser.add_argument('--finest_resolution', type=int,
                        help='finest grid resolution, default is the max dim length of input volume')

    parser.add_argument('--n_layers', type=int, default=2, help='number of mlp layers')
    parser.add_argument('--mlp_width', type=int, default=128, help='width of mlp layers')

    parser.add_argument('--d_in', type=int, default=3, help='spatial dimension')
    parser.add_argument('--d_out', type=int, default=1, help='scalar field')

    parser.add_argument('--lr', type=float, default=5e-5, help='learning rate, default=5e-5')
    parser.add_argument('--n_passes', type=float, default=75,
                        help='number of passes to make over the volume, default=50')
    parser.add_argument('--n_iters', type=float, default=500000,
                        help='number of iterations to make over the volume, default=500000')
    parser.add_argument('--pass_decay', type=float, default=15,
                        help='frequency at which to decay learning rate, default=15')
    parser.add_argument('--lr_decay', type=float, default=.2, help='learning rate decay, default=.2')

    return parser.parse_args()



def estimate_num_embed_params(log2_hashmap_size, n_levels, n_features_per_level, base_resolution, finest_resolution):
    b = np.exp((np.log(finest_resolution) - np.log(base_resolution)) / (n_levels - 1))
    resolutions = [np.floor(base_resolution * b ** i) for i in range(n_levels)]
    num_embed_params = [min(int(resolutions[i].item() + 1) ** 3, 2 ** log2_hashmap_size) for i in range(n_levels)]
    return sum(num_embed_params) * n_features_per_level


# Auto parameters adjustment
def parameters_adjustment(data_num_values, compress_ratio, num_mlp_params, finest_resolution=600, base_resolution=16):
    n_levels = 16
    n_features_per_level = 2
    log2_hashmap_size = 1
    expected_num_embed_params = (data_num_values / compress_ratio - num_mlp_params) * 6
    while expected_num_embed_params > estimate_num_embed_params(log2_hashmap_size, n_levels, n_features_per_level, base_resolution, finest_resolution):
        log2_hashmap_size += 1
    est1 = estimate_num_embed_params(log2_hashmap_size - 1, n_levels, n_features_per_level, base_resolution, finest_resolution)
    est2 = estimate_num_embed_params(log2_hashmap_size, n_levels, n_features_per_level, base_resolution, finest_resolution)
    if abs(expected_num_embed_params - est1) < abs(expected_num_embed_params - est2):
        return log2_hashmap_size - 1, n_levels, n_features_per_level, est1
    else:
        return log2_hashmap_size, n_levels, n_features_per_level, est2


def training(np_volume, opt):
    if training_params.finest_resolution is None:
        training_params.finest_resolution = max(np_volume.shape)
    configure_global_logger(f'{opt.out}/log.txt')

    stopper = TrainingStopper()
    device = "cuda" if opt.cuda and torch.cuda.is_available() else "cpu"
    opt.device = device

    volume_min, volume_max = np.min(np_volume), np.max(np_volume)
    normal_volume = (np_volume - volume_min) / (volume_max - volume_min)
    logging.info(f'origin data range: ({volume_min}, {volume_max})')

    volume = torch.from_numpy(normal_volume)

    data_num_values = normal_volume.shape[0] * normal_volume.shape[1] * normal_volume.shape[2]
    num_mlp_params = opt.n_levels * opt.n_features_per_level * opt.mlp_width + opt.mlp_width ** 2 + 3 * opt.mlp_width + 1
    opt.log2_hashmap_size, opt.n_levels, opt.n_features_per_level, num_embed_parameters = parameters_adjustment(data_num_values, opt.compression_ratio, num_mlp_params, opt.finest_resolution)
    logging.info(f'log2 hashmap size: {opt.log2_hashmap_size}, n_levels: {opt.n_levels}, n_features_per_level: {opt.n_features_per_level}')

    dataset = VolumeDataset(volume, opt.patch_size)
    data_loader = DataLoader(dataset, batch_size=opt.sample_size, num_workers=int(opt.num_workers))

    opt.bounds = [dataset.shape[0], dataset.shape[1], dataset.shape[2]]

    # network
    net = NeuralRepresentationNet(opt).to(device)
    net.train()

    # optimization
    optimizer = optim.Adam(net.parameters(), lr=opt.lr, betas=(0.9, 0.999))
    scheduler = StepLR(optimizer, step_size=opt.pass_decay, gamma=opt.lr_decay)

    criterion = nn.MSELoss().to(device)

    compression_ratio = data_num_values / ((num_embed_parameters / 6) + num_mlp_params)
    logging.info(f'number of network parameters:{num_embed_parameters}, volume resolution:{volume.shape}')
    logging.info(f'estimated compression ratio: {compression_ratio}')

    vol_res = torch.prod(torch.tensor([val for val in volume.shape])).item()

    n_seen, n_iter = 0, 0
    continue_training = True
    num_turn = 1
    timer = Timer()
    while continue_training:
        for points, values in data_loader:
            n_iter+=1
            net.zero_grad()
            points = points.reshape(-1, points.shape[-1]).to(device)
            values = values.reshape(-1).to(device)

            values_hat = net(points)
            values_hat = values_hat.squeeze(-1)
            vol_loss = criterion(values_hat, values)
            vol_loss.backward()
            optimizer.step()

            n_seen += values.shape[0]
            volume_passes = int(n_seen/vol_res)

            if n_iter%100==0:
                # early stop
                if stopper.judge(vol_loss.item()):
                    continue_training = False
                    break
                logging.debug(f'({(n_seen/vol_res):.4f}:{n_iter}):\tloss:{vol_loss.item():.4e},'
                             f'\ttime:{timer.count():.4f},\ttotal_time:{timer.count_from_start():.4f}')

            # debug
            # if n_iter%2500==0:
            #     continue_training = False
            #     break

            if volume_passes > num_turn:
                num_turn += 1
                scheduler.step()
                logging.info(f'turn number: {num_turn}, lr: {scheduler.get_last_lr()}')

            if (volume_passes + 1)==opt.n_passes or n_iter > opt.n_iters:
                continue_training = False
                break


    # export compressed pkl file
    compressed_net = net.compress()
    joblib.dump(compressed_net, f'{opt.out}/compressed.pkl')
    logging.info(f'output pkl: {opt.out}/compressed.pkl')

    # For lossless coding, we use LZMA2.
    with py7zr.SevenZipFile(f'{opt.out}/compressed.7z', 'w') as archive:
        archive.write(f'{opt.out}/compressed.pkl')
    logging.info(f'output zipped net: {opt.out}/compressed.7z')

    # export compression parameters
    with open(f'{opt.out}/config.json', 'w') as f:
        json.dump(vars(opt), f)
    logging.info(f'output config: {opt.out}/config.json')


# example
# python train.py -v D:/compress/ondemand/EMD-0029.npy -o D:/compress/test -r 1500 --cuda
if __name__=='__main__':
    training_params = get_train_parameters()
    np_volume = np.load(training_params.volume)
    training(np_volume, training_params)
