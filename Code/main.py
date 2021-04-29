import sys
import pickle

import preprocessing
import decomposition
import peak_picking
import config


def process(mzml_file):
    spectra = preprocessing.mzml_data_processing(mzml_file)
    preprocessing.zero_intensity_removal(spectra)
    preprocessing.noise_filtering_simple(spectra, noise_model=config.noise_model, q=config.noise_q)

    tree = decomposition.create_Tree(spectra, res_mz=config.res_mz, res_rt=config.res_rt, min_gap=config.min_gap)
    peaks = peak_picking.peak_picker(tree, config.res_mz, config.res_rt, config.lv)

    with open(config.tree_name, 'wb') as f:
        pickle.dump(tree, f)

    peaks.to_csv(config.peaks_name)


if __name__ == '__main__':
    file = sys.argv[1]
    process(file)

