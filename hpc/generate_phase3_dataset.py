import os
import torch
import numpy as np
import camb
import healpy as hp
import pysm3
import pysm3.units as u
from tqdm import tqdm as tqdm

def generate_cmb_map(nside, params):
	pars = camb.CMBparams()
	pars.set_cosmology(
		H0=params['H0'],
		ombh2=params['ombh2'],
		omch2=params['omch2'],
		tau=params['tau']
	)
	pars.InitPower.set_params(ns=params['ns'], As=2e-9)
	pars.set_for_lmax(2500, lens_potential_accuracy=0)

	results = camb.get_results(pars)
	powers = results.get_cmb_power_spectra( Cl_coords='l', lmax=2500, raw_cl=True)
	tot_cl = powers['total']

	# Generate map from Cl (IT power spectrum column 0)
	cl_tt = tot_cl[:, 0]
	cmb_map = hp.synfast(cl_tt, nside=nside, verbose=False)
	return cmb_map

def main():
	n_samples = 500
	nside = 128

	output_dir = "dataset"
	os.makedirs(output_dir, exist_ok=True)

	X_data = []
	Y_data = []
	cosmo_params_list = []

	print(f"Generating {n_samples} Phase 3 cosmological samples...")

	for i in tqdm(range(n_samples)):
		params = {
			'H0': float(np.random.uniform(60.0, 75.0)),
			'ombh2': float(np.random.uniform(0.020, 0.025)),
			'omch2': float(np.random.uniform(0.10, 0.14)),
			'ns': float(np.random.uniform(0.92, 1.00)),
			'tau': float(np.random.uniform(0.04, 0.08))
		}

		cmb_sky = generate_cmb_map(nside=nside, params=params)
		sky = pysm3.Sky(nside=nside, preset_strings=["d1", "s1", "a1"])

		freqs = [30, 44, 70, 100, 143, 217]
		channels = []

		for f in freqs:
			fg_map = sky.get_emission(f * u.GHz)[0].to(u.uK_RJ).value
			tot_map = fg_map + cmb_sky
			channels.append(tot_map)
		X_data.append(np.array(channels))
		Y_data.append(cmb_sky)
		cosmo_params_list.append(params)

	dataset = {
		'X': torch.tensor(np.array(X_data), dtype=torch.float32),
		'Y': torch.tensor(np.array(Y_data), dtype=torch.float32).unsqueeze(1),
		'cosmo_params': cosmo_params_list
	}

	save_path = os.path.join(output_dir, "pysm3_phase3_variational_set.pt")
	torch.save(dataset, save_path)
	print(f"Successfully saved Phase 3 dataset to {save_path}!")

if __name__ == "__main__":
	main()
