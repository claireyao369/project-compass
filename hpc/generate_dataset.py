import os
import torch
import numpy as np
import pysm3
import pysm3.units as u
import healpy as hp

def generate_phase2_dataset(num_samples=1000, nside=128, patch_size=256):
    os.makedirs("dataset", exist_ok=True)
    save_path = "dataset/pysm3_training_set_phase2.pt"

    frequencies = [30, 44, 70, 100, 143, 217]
    n_freqs = len(frequencies)

    print(f"Initializing PySM3 Sky Models (d1, s1, f1, a1, c1)...")
    fg_sky = pysm3.Sky(nside=nside, preset_strings=["d1", "s1", "f1", "a1"])
    cmb_sky = pysm3.Sky(nside=nside, preset_strings=["c1"])

    print(f"Pre-generating 6 frequency full-sky maps...")
    fg_maps_list = []
    for nu in frequencies:
        fg_map = fg_sky.get_emission(nu * u.GHz)[0].to(u.uK_CMB, equivalencies=u.cmb_equivalencies(nu * u.GHz)).value
        cmb_map = cmb_sky.get_emission(nu * u.GHz)[0].to(u.uK_CMB, equivalencies=u.cmb_equivalencies(nu * u.GHz)).value
        fg_maps_list.append(fg_map + cmb_map)
        if nu == 100:
            target_cmb_map = cmb_map

    fg_maps = np.stack(fg_maps_list, axis=0)

    print(f"Extracting {num_samples} patches...")
    X_patches = np.zeros((num_samples, n_freqs, patch_size, patch_size), dtype=np.float32)
    Y_patches = np.zeros((num_samples, 1, patch_size, patch_size), dtype=np.float32)

    np.random.seed(42)
    lons = np.random.uniform(0, 360, num_samples)
    lats = np.random.uniform(-60, 60, num_samples)

    for i in range(num_samples):
        lon, lat = lons[i], lats[i]

        y_patch = hp.gnomview(target_cmb_map, rot=[lon, lat], xsize=patch_size,
                              reso=1.5, return_projected_map=True, no_plot=True)
        Y_patches[i, 0] = y_patch

        for ch in range(n_freqs):
            patch = hp.gnomview(fg_maps[ch], rot=[lon, lat], xsize=patch_size,
                                reso=1.5, return_projected_map=True, no_plot=True)
            X_patches[i, ch] = patch

    X_tensor = torch.from_numpy(X_patches)
    Y_tensor = torch.from_numpy(Y_patches)

    # Standardize X channels
    for ch in range(n_freqs):
        mean = X_tensor[:, ch].mean()
        std = X_tensor[:, ch].std()
        X_tensor[:, ch] = (X_tensor[:, ch] - mean) / (std + 1e-8)

    # Standardize Y targets to ~1.0 scale
    y_mean = Y_tensor.mean()
    y_std = Y_tensor.std()
    Y_tensor = (Y_tensor - y_mean) / (y_std + 1e-8)

    torch.save({'X': X_tensor, 'Y': Y_tensor, 'y_mean': y_mean, 'y_std': y_std}, save_path)
    print(f"\nPhase 2 dataset saved with standardized targets!")

if __name__ == '__main__':
    generate_phase2_dataset(num_samples=1000, nside=128, patch_size=256)
