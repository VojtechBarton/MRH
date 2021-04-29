import pandas as pd
import config

#
# MZML_DATA_PROCESSING
#
def mzml_data_processing(mzml_file):
    """

    """
    import pymzml

    run = pymzml.run.Reader(mzml_file)
    spectra = pd.DataFrame(
        columns=["index", "ms_level", "rt", "mz", "intensity"])
    spectrum = pd.DataFrame(
        columns=["index", "ms_level", "rt", "mz", "intensity"])
    for _ in range(0, run.get_spectrum_count()):
        spc = run.next()
        print(spc.index)
        spectrum["intensity"] = spc.i
        spectrum["mz"] = spc.mz
        spectrum["rt"] = spc.scan_time_in_minutes() / 60
        spectrum["ms_level"] = spc.ms_level
        spectrum["index"] = spc.index

        spectra = spectra.append(spectrum)
        spectrum = spectrum.drop(spectrum.index)

    return spectra


#
# ZERO_INTENSITY_REMOVAL
#
def zero_intensity_removal(spectra: pd.DataFrame,
                           in_situ=True) -> pd.DataFrame:
    """Removing zero intensity points from spectras to process.

    Params:
        spectra: a Pandas data frame with columns 'rt', 'mz' and 'intensity'
        in_situ (boolean): should all filtering happen in provided data frame,
            or a new data frame should be created?

    Returns:
        a Pandas data frame with zero intensity points removed
    """
    if in_situ:
        X = spectra[spectra.intensity != 0]
    else:
        X = spectra[spectra.intensity != 0].copy()

    return X


#
# NOISE_FILTERING_SIMPLE
#
def noise_filtering_simple(spectra: pd.DataFrame,
                           noise_model='constant_quantile',
                           in_situ=True,
                           **kwargs) -> pd.DataFrame:
    """Implements various simple strategies for noise filtering.

    Params:
        spectra: a Pandas data frame with columns 'rt', 'mz' and 'intensity'
        noise_model:
            'constant_quantile': the noise level is taken as the value of the
                'q' quantile of the intensity values
            'constant': the noise level is fixed to 'threshold'
        in_situ (boolean): should all filtering happen in provided data frame,
            or a new data frame should be created?
        Variable arguments:
            q: float (0,1) for quantile estimation of the noise
            threshold: float, fixed noise level (all values above are considered
                true signal)

    Returns:
        a Pandas data frame with noise removed

    Example:
        noise_filtering_simple(S, noise_model='constant', threshold=1.0)
    """
    noise_model = noise_model.lower()
    noise_model_list = ['constant', 'constant_quantile']
    if noise_model not in noise_model_list:
        raise RuntimeError('Unknown noise model: ' + noise_model)

    if in_situ:
        X = spectra
    else:
        X = spectra.copy()

    if noise_model == 'constant':
        threshold = kwargs['threshold']
        idx = X['intensity'] > threshold
        X = X[idx]

        return X

    if noise_model == 'constant_quantile':
        threshold = X['intensity'].quantile(q=kwargs['q'])
        idx = X['intensity'] > threshold
        X = X[idx]

        return X