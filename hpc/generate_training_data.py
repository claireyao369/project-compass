import os
# Force Astropy to use the pre-downloaded offline cache on SCRATCH
os.environ["ASTROPY_CACHE_DIR"] = os.path.expandvars("$SCRATCH/.astropy/cache")
os.environ["MPLCONFIGDIR"] = os.path.expandvars("$SCRATCH/.matplotlib")

import numpy as np
import healpy as hp
import torch
import pysm3
import pysm3.units as u

print("Starting Supercomputer Sky Simulation Pipeline...")

# Configuration for High-Resolution Training Patches
NSIDE = 1024       # HEALPix resolution (~3.4 arcmin per pixel)
NUM_SAMPLES = 500  # Number of random, high-latitude sky patches
PATCH_SIZE = 256   # 256x256 pixel cutouts

output_dir = os.path.expandvars("$SCRATCH/project_compass/dataset")
os.makedirs(output_dir, exist_ok=True)

# Initialize PySM3 Sky
# 'c1' = Standard Lensed CMB model | 'd1' = Planck Commander Dust model
sky_dirty = pysm3.Sky(nside=NSIDE, preset_strings=["c1", "d1"], output_unit=u.uK_CMB)
sky_clean = pysm3.Sky(nside=NSIDE, preset_strings=["c1"], output_unit=u.uK_CMB)

print("Computing 353 GHz Polarization Emission Maps...")
dirty_map_IQU = sky_dirty.get_emission(353 * u.GHz)
clean_map_IQU = sky_clean.get_emission(353 * u.GHz)

# Extract Stokes Q-polarization channel (Field 1)
dirty_Q = dirty_map_IQU[1].value
clean_Q = clean_map_IQU[1].value

inputs_list = []
targets_list = []

print(f"✂️licing {NUM_SAMPLES} high-latitude 256x256 coordinate patches...")

np.random.seed(42)
count = 0
while count < NUM_SAMPLES:
    l = np.random.uniform(0, 360)
    b = np.random.choice([np.random.uniform(30, 70), np.random.uniform(-70, -30)])

    patch_dirty = hp.gnomview(dirty_Q, rot=[l, b], reso=1.5, xsize=PATCH_SIZE, return_projected_map=True, no_plot=True)
    patch_clean = hp.gnomview(clean_Q, rot=[l, b], reso=1.5, xsize=PATCH_SIZE, return_projected_map=True, no_plot=True)

    patch_dirty = np.nan_to_num(np.asarray(patch_dirty))
    patch_clean = np.nan_to_num(np.asarray(patch_clean))

    if np.std(patch_dirty) == 0 or np.std(patch_clean) == 0:
        continue

    # Standardize input distributions
    patch_dirty = (patch_dirty - np.mean(patch_dirty)) / (np.std(patch_dirty) + 1e-6)
    patch_clean = (patch_clean - np.mean(patch_clean)) / (np.std(patch_clean) + 1e-6)

    inputs_list.append(patch_dirty)
    targets_list.append(patch_clean)
    count += 1
    if count % 100 == 0:
        print(f"   Processed {count}/{NUM_SAMPLES} training pairs...")

X_train = torch.tensor(np.array(inputs_list), dtype=torch.float32).unsqueeze(1)
Y_train = torch.tensor(np.array(targets_list), dtype=torch.float32).unsqueeze(1)

# Save to NVMe Scratch Storage
torch.save({"X": X_train, "Y": Y_train}, os.path.join(output_dir, "pysm3_training_set.pt"))
print(f"SUCCESS: Saved to {output_dir}/pysm3_training_set.pt")
print(f"   Inputs Shape: {X_train.shape} | Targets Shape: {Y_train.shape}")
