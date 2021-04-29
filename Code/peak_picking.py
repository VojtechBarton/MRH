import scipy.interpolate as sinterp
import scipy.ndimage as ndi

import config
from decomposition import *


#
# PEAK PICKING PART
#
def interpolate_grid(Z, method='linear') -> np.ndarray:
    """Return interpolated image for watershed segmentation.

    Params:
        Z: Array from summary function of Gridder class

    Returns:
        grid: np.ndarray (image) of interpolated data
    """
    indices = np.where(Z > 0)
    val = Z[indices]

    grid = sinterp.griddata(indices,
                            val,
                            np.indices(Z.shape).T,
                            method=method,
                            fill_value=0)

    return grid.T


def watershed_v1(Z):
    """

    Params:
        Z: image to be processed

    Returns:

    """
    mask = (Z > 0).astype(np.uint8)
    distance = Z
    local_maxi = morph.h_maxima(distance, 5000000)
    markers = ndi.label(local_maxi)[0]
    labels = morph.watershed(-distance, markers, mask=mask)

    peaks = []
    lab_ind = []

    for i in np.unique(labels):
        if i != 0:
            mask0 = labels == i
            peaks_ind = np.unravel_index(np.argmax(Z * mask0, axis=None),
                                         Z.shape)
            peaks.append((peaks_ind[0], peaks_ind[1]))
            lab_ind.append(i)

    return labels, peaks, lab_ind


def score(x0, roi, d=config.d):
    N0 = roi.loc[roi['intensity'] > (x0['intensity'] * 0.9)]
    N1 = N0.loc[(N0['mz'] > (x0['mz']) - d[0]) & (N0['mz'] < (x0['mz']) + d[0])]
    N1 = N1.loc[(N0['rt'] > (x0['rt']) - d[1]) & (N0['rt'] < (x0['rt']) + d[1])]

    Q = len(N1) / len(N0)
    # Q = N1['intensity'].sum() / N0['intensity'].sum()

    return Q


def watershed_v2(X, mz_lv, rt_lv):
    """

    """
    peaks = []
    peaksQ = []
    X0 = X.copy()
    grid = Gridder(mz_lv, rt_lv, X['mz'].min(), X['rt'].min(), X['mz'].max(),
                   X['rt'].max())
    img = grid.summary(X, aggregator='max')
    csv = pd.DataFrame(columns=['mz', 'rt', 'intensity'])
    csv_raw = pd.DataFrame(columns=['mz', 'rt', 'intensity'])
    # img2 = ndi.filters.median_filter(img, size=2, mode='constant')
    img2 = img

    if np.count_nonzero(img2) > 50:
        img3 = interpolate_grid(img2, 'linear')
        img4 = cv2.blur(img3, (5, 5), borderType=0)
        # img4[img3 == 0] = 0

        labels, peaks, lab_ind = watershed_v1(img4)

        for p, i in zip(peaks, lab_ind):
            a = p[0]
            b = p[1]
            row = pd.DataFrame([[grid.mz_grid[a] * (10**(-mz_lv)),
                                 grid.rt_grid[b] * (10**-rt_lv), img3[a, b] ]],
                               columns=['mz', 'rt', 'intensity'])

            csv = csv.append(row)

        if csv.empty:
            ind = X['intensity'].idxmax()
            csv = pd.DataFrame(
                [[X['mz'][ind], X['rt'][ind], X['intensity'][ind]]],
                columns=['mz', 'rt', 'intensity'])

        for _, row in csv.iterrows():
            d = np.sqrt(((X0['rt'] - row['rt'] )**2) +
                        ((X0['mz'] - row['mz'] )**2))
            csv_raw = csv_raw.append(X0[X0.index == d.idxmin()])
            peaksQ.append(score(csv_raw, X0))

    return csv, csv_raw, peaks, peaksQ


def peak_picker_worker(Tree, mz, rt, lv, k=0, csv=pd.DataFrame(columns=['mz', 'rt', 'intensity']),
                       csv_raw=pd.DataFrame(columns=['mz', 'rt', 'intensity']), peaks=[], peaksq=[]):

    for n in Tree.childs:
        if lv == k:
            X = Tree.get_data(aggregate=True, residual=True)
            csv0, csv_raw0, peaks0, peaksq0 = watershed_v2(X, mz[lv], rt[lv])

            csv = csv.append(csv0)
            csv_raw = csv_raw.append(csv_raw0)
            peaks = peaks.append(peaks0)
            peaksq = peaksq.append(peaksq0)

        else:
            csv0, csv_raw0, peaks0, peaksq0 = peak_picker_worker(n, mz, rt, lv, k+1, csv, csv_raw, peaks, peaksq)

            csv = csv.append(csv0)
            csv_raw = csv_raw.append(csv_raw0)
            peaks = peaks.append(peaks0)
            peaksq = peaksq.append(peaksq0)

    return csv, csv_raw, peaks, peaksq


def peak_picker(Tree, mz, rt, lv):

    csv, csv_raw, peaks, peaksq = peak_picker_worker(Tree, mz, rt, lv)

    csv_raw['score'] = peaksq

    return csv_raw
