import numpy as np
from scipy.ndimage import zoom
from scipy.fft import fftn, fftshift, rfftn
import matplotlib.pyplot as plt

def resizeVolume(volume, target_shape, order = 1):
    if volume.shape != target_shape:
        factors = [t/s for t, s in zip(target_shape, volume.shape)]
        return zoom(volume, factors, order=order)
    else:
        return volume

def calculateFSC(volume1, volume2, voxel_size=1.0, n_shells=None):

    assert volume1.shape == volume2.shape
    
    # fft
    fft1 = fftshift(fftn(volume1))
    fft2 = fftshift(fftn(volume2))
    
    nx, ny, nz = volume1.shape
    x = np.linspace(-nx//2, nx//2-1, nx)
    y = np.linspace(-ny//2, ny//2-1, ny)
    z = np.linspace(-nz//2, nz//2-1, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    r = np.sqrt(X**2 + Y**2 + Z**2)
    
    # shell count
    max_r = np.min([nx, ny, nz]) // 2
    
    if n_shells is None:
        n_shells = int(max_r)
    shell_edges = np.linspace(0, max_r, n_shells + 1)
    
    # fsc for each shell
    fsc = np.zeros(n_shells)
    res = np.zeros(n_shells)
    
    for i in range(n_shells):
        r_min, r_max = shell_edges[i], shell_edges[i+1]
        mask = (r >= r_min) & (r < r_max)
        
        numerator = np.sum(np.real(fft1[mask] * np.conj(fft2[mask])))
        denom1 = np.sqrt(np.sum(np.abs(fft1[mask])**2))
        denom2 = np.sqrt(np.sum(np.abs(fft2[mask])**2))
        fsc[i] = numerator / (denom1 * denom2 + 1e-10)
        
        r_avg = (r_min + r_max) / 2
        res[i] = voxel_size * nx / r_avg if r_avg > 0 else np.inf
    
    return fsc, res

def calculateFSCFast(volume1, volume2, voxel_size = 1.0, downsample_factor = 2):

    assert volume1.shape == volume2.shape
    
    if downsample_factor > 1:
        vol1 = zoom(volume1, 1/downsample_factor, order=1)
        vol2 = zoom(volume2, 1/downsample_factor, order=1)
    else:
        vol1, vol2 = volume1, volume2
    
    fft1 = fftshift(rfftn(vol1))
    fft2 = fftshift(rfftn(vol2))
    
    nx, ny, nz = vol1.shape
    x = np.linspace(-nx//2, nx//2-1, nx)
    y = np.linspace(-ny//2, ny//2-1, ny)
    z = np.linspace(0, nz//2, nz//2 + 1)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    r = np.sqrt(X**2 + Y**2 + Z**2)

    n_shells = int(np.min(vol1.shape) // (2 * downsample_factor))
    shell_edges = np.linspace(0, np.min(vol1.shape)//2, n_shells + 1)
    
    fsc = np.zeros(n_shells)
    res = np.zeros(n_shells)
    for i in range(n_shells):
        r_min, r_max = shell_edges[i], shell_edges[i+1]
        mask = (r >= r_min) & (r < r_max)
        numerator = np.sum(np.real(fft1[mask] * np.conj(fft2[mask])))
        denom = np.sqrt(np.sum(np.abs(fft1[mask])**2) * np.sum(np.abs(fft2[mask])**2))
        fsc[i] = numerator / (denom + 1e-10)
        res[i] = voxel_size * nx / ((r_min + r_max)/2)
    
    return fsc, res

def plot_fsc_curve(fsc, resolution, threshold=0.143, title="FSC Curve"):
    plt.figure(figsize=(8, 5))
    plt.plot(1/resolution, fsc, 'b-', linewidth=2, label='FSC')
    plt.axhline(threshold, color='r', linestyle='--', label=f'FSC={threshold}')
    
    idx = np.argwhere(fsc < threshold).flatten()
    if len(idx) > 0:
        res_cutoff = resolution[idx[0]]
        plt.axvline(1/res_cutoff, color='g', linestyle=':', 
                    label=f'Resolution={res_cutoff:.2f} Å')
    
    plt.xlabel('Resolution (1/Å)', fontsize=12)
    plt.ylabel('Fourier Shell Correlation', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    dir = r'D:\BaiduNetdiskDownload\cryo-visualization\cryo-visualization\data\3543\BinaryCIF\2\3543.npy'
    rdir = r'D:\BaiduNetdiskDownload\cryo-visualization\cryo-visualization\data\3543\gt\3543.npy'

    datac = np.load(dir)
    datar = np.load(rdir)

    datac_resized = resizeVolume(datac, datar.shape, order = 1)

    fsc, resolution = calculateFSCFast(datac_resized, datar, voxel_size = 1.0)

    plot_fsc_curve(fsc, resolution, threshold=0.143, title="FSC Curve Example")

