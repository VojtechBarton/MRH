import json
import os
import logging

import pandas as pd
import numpy as np
import scipy.stats as sps
import scipy.interpolate as sinterp
import skimage.measure as mesr
import skimage.morphology as morph
import skimage.segmentation as segm
import matplotlib.pyplot as plt
import multiprocessing
import cv2

from joblib import Parallel, delayed


#
# _RESOL10 - change resolution in powers of 10 increments
#
def _resol10(x: np.array, res_pow10: int):
    """Simple change in resolution using a power of 10 scale.
    Each value is rescaled by 10**res_pow10 and rounded to the nearest integer.

    Params:
        x (numpy.array)
        res_pow10 (int)

    Returns
        numpy.array
    """

    z = np.round(x.astype(np.float64) * 10 ** res_pow10).astype(np.int64)

    return z


#
# INTERPOLATE_GRID - for visualization
#
def interpolate_grid(Z, method='linear') -> np.ndarray:
    """Return interpolated image for watershed segmentation.

    Params:
        Z: Array from summary function of Gridder class
        method: Interpolation method ('linear', 'nearest', 'cubic')

    Returns:
        grid: np.ndarray (image) of interpolated data
    """
    indices = np.where(Z > 0)
    if len(indices[0]) == 0:
        return Z
        
    val = Z[indices]

    try:
        grid = sinterp.griddata(indices,
                                val,
                                np.indices(Z.shape).T,
                                method=method,
                                fill_value=0)
        return grid.T
    except Exception:
        # Fallback to original data if interpolation fails
        return Z


#
# GRIDDING
#
class Gridder(object):
    """A simple class to capture the data gridding properties."""

    def __init__(self,
                 rp10_mz: int,
                 rp10_rt: int,
                 mz_min: int,
                 rt_min: int,
                 mz_max: int,
                 rt_max: int,
                 binning_step: int = 1):

        # resolution
        self._res_pow10_mz = rp10_mz
        self._res_pow10_rt = rp10_rt

        # get the bounding box in desired resolution coords
        mz_min, mz_max = _resol10(np.array([mz_min, mz_max]),
                                  self._res_pow10_mz)
        rt_min, rt_max = _resol10(np.array([rt_min, rt_max]),
                                  self._res_pow10_rt)

        # define a unique grid for all gridding calls
        self._binning_step = binning_step
        self._rt_bins = np.arange(rt_min - 0.5, rt_max + 1, self._binning_step)
        self._mz_bins = np.arange(mz_min - 0.5, mz_max + 1, self._binning_step)

        # if self._rt_bins.shape[0] == 0 or self._mz_bins.shape[0] == 0:
        # raise RuntimeError('Not enough bins, modify min/max for rt/mz')

        return

    @property
    def res_pow10_mz(self):
        return self._res_pow10_mz

    @property
    def res_pow10_rt(self):
        return self._res_pow10_rt

    @property
    def rt_min(self):
        return self._rt_bins.min()

    @property
    def rt_max(self):
        return self._rt_bins.max()

    @property
    def mz_min(self):
        return self._mz_bins.min()

    @property
    def mz_max(self):
        return self._mz_bins.max()

    @property
    def mz_grid(self):
        return self._mz_bins

    @property
    def rt_grid(self):
        return self._rt_bins

    @property
    def binning_step(self):
        return self._binning_step

    def reset(self, rp10_mz: int, rp10_rt: int, mz_grid: np.array,
              rt_grid: np.array, binning_step: int):
        self._res_pow10_mz = rp10_mz
        self._res_pow10_rt = rp10_rt
        self._binning_step = binning_step
        self._rt_bins = rt_grid
        self._mz_bins = mz_grid
        return

    def summary(self,
                spectra: pd.DataFrame,
                aggregator='max',
                cell_zeroing=0.0) -> np.ndarray:
        """Projects a set of spectra onto a regular grid of (mz, rt) measurements and
        computes a summary for the data. For this, it multiplies the 'mz' and 'rt'
        with 10**res_pow10, rounds the resulting values to the nearest integer and
        summarizes the intensities falling to the same (mz, rt) coordinates using the
        specified aggregator function.

        Params:
            spectra: a Pandas data frame with columns 'rt', 'mz' and 'intensity'
            aggregator: 'hist', 'count', 'mean', 'median', 'sum', 'max', 'min'.
                Indicates the method for aggregating the intensities falling onto the
                same (mz, rt) coordinates. See scipy.stats.binned_statistic_2d(). Note:
                'hist' and 'count' are identical.
            cell_zeroing: (float) all cells (after gridding) with values below this parameter
                will be set to 0

        Returns:
            numpy.ndarray an array with the summarized signal
        """
        aggregator = aggregator.lower()
        agg_list = [
            'hist', 'median', 'min', 'max', 'count', 'mean', 'sum', 'std'
        ]
        if aggregator not in agg_list:
            raise RuntimeError('Unknown aggregator {}'.format(aggregator))

        rt = _resol10(spectra['rt'].values, self._res_pow10_rt)
        mz = _resol10(spectra['mz'].values, self._res_pow10_mz)

        if aggregator == 'hist':
            aggregator = 'count'

        try:
            res = sps.binned_statistic_2d(mz,
                                          rt,
                                          spectra['intensity'],
                                          statistic=aggregator,
                                          bins=[self._mz_bins, self._rt_bins])
        except MemoryError:
            raise RuntimeError('Out of memory - reduce grid size')

        res.statistic[np.isnan(res.statistic)] = 0.0
        if cell_zeroing > 0:
            res.statistic[res.statistic <= cell_zeroing] = 0.0

        return res.statistic

    def map(self, data) -> tuple:
        """Maps a set of measurements onto the grid and returns the (i,j)
        coordinates for each point (row) in data. The data is provided in the
        original space and the resolution is changed according to the params
        used for building the grid.

        Params:
            data: -if numpy.array, it is considered to have n rows and at least
                two columns (the first two are used). First column would correspond
                to "mz" values and the second one to "rt" values.
                  -if pandas.DataFrame, then the columns of interest should be
                named "mz" and "rt"

        Returns:
            a tuple (i, j) with row and column coordinates in the grid. The grid
            is (0,0)-based indexed.
            For the values that are outside the grid, the corresponding i and j
            values are set to -1 (since they are indexes, negative values will
            indicate an exceptional case).
        """

        if isinstance(data, np.ndarray):
            i = np.digitize(_resol10(data[0], self._res_pow10_mz),
                            self._mz_bins,
                            right=False)
            j = np.digitize(_resol10(data[1], self._res_pow10_rt),
                            self._rt_bins,
                            right=False)
        elif isinstance(data, pd.DataFrame):
            i = np.digitize(_resol10(data['mz'].values, self._res_pow10_mz),
                            self._mz_bins,
                            right=False)
            j = np.digitize(_resol10(data['rt'].values, self._res_pow10_rt),
                            self._rt_bins,
                            right=False)
        else:
            raise RuntimeError("data of unknown type")

        # set values outside the grid to 0, initially - since we will subtract 1
        # everything outside becomes -1...
        # i[i == 0] = -1 # not needed
        # j[j == 0] = -1 # not needed
        i[i == self._mz_bins.size] = 0
        j[j == self._rt_bins.size] = 0

        # get the indexes to be 0-based (and those outside become -1)
        i -= 1
        j -= 1

        return i, j


#
# EXTRACT_ROIS
#
def _extract_roi_worker(spectra: pd.DataFrame, grid: Gridder, pr,
                        roi_root_path, keep_data) -> dict:
    roi = {
        'roi_path':
            (roi_root_path + '/' + str(pr.label)),  # use the region label as index
        'grid': {
            'res_pow10_mz': grid.res_pow10_mz,
            'res_pow10_rt': grid.res_pow10_rt,
            'mz_bins': grid.mz_grid,
            'rt_bins': grid.rt_grid,
            'binning_step': grid.binning_step
        },
        'bbox': pr.bbox,  # this is in "grid" coords, i.e. 0,1,...
        'mask': pr.image,  # mask over grid
        'area': pr.area,  # total count of grid cells with data
        'data': None,
        'features': {
            'eccentricity': pr.eccentricity,
            'max_intensity': pr.max_intensity,
            'solidity': pr.solidity,
            'weighted_local_centroid': pr.weighted_local_centroid,
            'convex_area': pr.convex_area
        }
    }
    if keep_data:
        # select measurements within the bounding box
        k_mz, k_rt = grid.map(
            spectra)  # returns (k_mz, k_rt) coords in the grid

        i_mz, = np.where((k_mz >= pr.bbox[0]) & (k_mz < pr.bbox[2]))
        i_rt, = np.where((k_rt >= pr.bbox[1]) & (k_rt < pr.bbox[3]))

        i = np.intersect1d(i_mz, i_rt, assume_unique=True)

        # keep only those measurements that are within
        # the mask for the region: need to convert to bounding box coords:
        k, = np.where(pr.image[k_mz[i] - pr.bbox[0], k_rt[i] - pr.bbox[1]])

        # get the data frame
        roi['data'] = spectra.iloc[i[k]]
        # roi['data'] = i[k]

    return roi


def extract_ROIs(spectra: pd.DataFrame,
                 res_pow10_mz: float,
                 res_pow10_rt: float,
                 bounding_box: tuple = None,
                 min_gap=1,
                 roi_root_path='',
                 keep_data=True):
    """Extract regions of interest (ROIs) from 2D (M/Z, Rt) data array.
    A ROI is defined as a set of neighboring points where the intensity of the
    signal is non-zero.

    Params:
        spectra: a Pandas data frame with columns 'rt', 'mz' and 'intensity'
        res_pow10_{mz,rt}: (float) the data is multiplied by 10^res_pow10 before
            gridding. It means that for res_pow10 > 0 the effect is of 'zooming in',
            while for res_pow10 < 0 the effect is 'zooming out'. Must be exactly
            the same as those used for producing X (by gridding()).
        bounding_box: ([mz_min, rt_min,] mz_max, rt_max) specifies the domain of
            mz/rt space to operate on. All values are given in original coordinates
            (as "spectra" values). If the tuple has only two values, they are
            considered to specify the maximum mz and rt, respectively, with minimum
            defaulting to 0.
        min_gap (int): minimum distance between regions to be considered separate (in
            integer units)
        roi_root_path (string): path to the current root in the multiresolution tree
        keep_data (bool): whether to save data for each ROI in the returned list

    Return:
        a list of ROIs, i.e. dictionaries with the following fields:
            'roi_path': each ROI has a unique path
            'res_pow10_mz': res_factor_mz
            'res_pow10_rt': res_factor_rt
            'bbox': bounding box
            'mask': pr.image,
            'area': pr.area,
            'data': None
    """
    if bounding_box is None:
        mz_min = spectra['mz'].min()
        rt_min = spectra['rt'].min()
        mz_max = spectra['mz'].max()
        rt_max = spectra['rt'].max()
    else:
        if len(bounding_box) == 2:
            mz_min, rt_min = 0, 0
            mz_max, rt_max = bounding_box
        else:
            mz_min, rt_min, mz_max, rt_max = bounding_box

    # build the grid
    grid = Gridder(res_pow10_mz,
                   res_pow10_rt,
                   mz_min,
                   rt_min,
                   mz_max,
                   rt_max,
                   binning_step=1)
    X = grid.summary(spectra, aggregator='count')

    M = (X > 0).astype(np.uint8)  # binary image

    # 1. Fill in the small gaps between parts
    if min_gap > 1:
        # maybe some other "gap filling" from mahotas pkg would be better
        M = morph.binary_dilation(M, footprint=morph.disk(min_gap))
        M = morph.binary_closing(M, footprint=morph.disk(min_gap))

    # 2. Find connected components:
    regs, nregs = morph.label(M, connectivity=2, return_num=True)
    if nregs == 0:
        return []
    regs, _, _ = segm.relabel_sequential(regs)

    props = mesr.regionprops(regs, X)
    props = sorted(props, key=lambda _p: _p.bbox[0])

    logger = logging.getLogger(__name__)
    logger.info(f"{nregs} ROIs detected")
    
    # Use available CPU cores, but allow configuration
    n_cores = min(multiprocessing.cpu_count(), 10)  # Cap at 10 cores
    logger.debug(f"Using {n_cores} cores for parallel processing")

    try:
        # Use /tmp as fallback if /dev/shm is not available
        temp_folder = '/dev/shm' if os.path.exists('/dev/shm') else '/tmp'
        ROIs = Parallel(n_jobs=n_cores, temp_folder=temp_folder)(
            delayed(_extract_roi_worker)(spectra, grid, pr, roi_root_path, keep_data)
            for pr in props
        )
    except Exception as e:
        logger.warning(f"Parallel processing failed, falling back to sequential: {str(e)}")
        ROIs = [_extract_roi_worker(spectra, grid, pr, roi_root_path, keep_data) 
                for pr in props]

    return ROIs


def create_roi_feature_dict(roi):
    """

    """
    features = {
        'roi_path': roi['roi_path'],
        'grid': {
            'res_pow10_mz':
                int(roi['grid']['res_pow10_mz']),
            'res_pow10_rt':
                int(roi['grid']['res_pow10_rt']),
            'mz_bins': (float(roi['grid']['mz_bins'].min()) /
                        (10 ** int(roi['grid']['res_pow10_mz'])),
                        float(roi['grid']['mz_bins'].max()) /
                        (10 ** int(roi['grid']['res_pow10_mz']))),
            'rt_bins': (float(roi['grid']['rt_bins'].min()) /
                        (10 ** int(roi['grid']['res_pow10_rt'])),
                        float(roi['grid']['rt_bins'].max()) /
                        (10 ** int(roi['grid']['res_pow10_rt']))),
            'binning_step':
                float(roi['grid']['binning_step'])
        },
        'bbox': roi['bbox'],
        'features': {
            'area':
                float(roi['area']),
            'PointsCount':
                int(len(roi['data'].index)),
            'eccentricity':
                float(roi['features']['eccentricity']),
            'max_intensity':
                float(roi['features']['max_intensity']),
            'solidity':
                float(roi['features']['solidity']),
            'weighted_local_centroid':
                (float(roi['features']['weighted_local_centroid'][0]),
                 float(roi['features']['weighted_local_centroid'][1])),
            'convex_area':
                float(roi['features']['convex_area'])
        }
    }

    return features


#
# TREE STRUCTURE
#
class Node(object):
    """Node class for the multiresolution tree structure.
    
    Represents a region of interest (ROI) in the mass spectrometry data
    at a specific resolution level.
    """

    def __init__(self,
                 name: str,
                 parent=None,
                 childs=None,
                 data=None,
                 mask=None,
                 features=None,
                 peaks=None):

        # structure
        self._parent = parent
        self._childs = childs if childs is not None else []

        # values
        self._name = name
        self._data = data if data is not None else pd.DataFrame()
        self._residues_data = pd.DataFrame()
        self._mask = mask if mask is not None else []
        self._features = features if features is not None else {}
        self._peaks = peaks if peaks is not None else pd.DataFrame()

        return

    @property
    def name(self):
        return self._name

    @property
    def parent(self):
        return self._parent

    @property
    def childs(self):
        return self._childs

    @property
    def data(self):
        return self._data

    @property
    def residues_data(self):
        return self._residues_data

    @property
    def mask(self):
        return self._mask

    @property
    def features(self):
        return self._features

    @property
    def peaks(self):
        return self._peaks

    @property
    def boundaries(self):
        return tuple([
            self.features['grid']['rt_bins'][0],
            self.features['grid']['rt_bins'][1],
            self.features['grid']['mz_bins'][0],
            self.features['grid']['mz_bins'][1]
        ])

    def get_data(self, aggregate=False, residual=False, data2=None, first=True):
        """Get data from this node and optionally its children.
        
        Args:
            aggregate (bool): Whether to aggregate data from children
            residual (bool): Whether to include residual data
            data2 (pd.DataFrame): Data accumulator for recursive calls
            first (bool): Whether this is the first call in recursion
            
        Returns:
            pd.DataFrame: Combined data
        """
        if data2 is None:
            data2 = pd.DataFrame()
            
        if first:
            data2 = self.data.copy() if not self.data.empty else pd.DataFrame()
        else:
            if aggregate and not self.data.empty:
                data2 = pd.concat([data2, self.data], ignore_index=True)
                
        if residual and not self.residues_data.empty:
            data2 = pd.concat([data2, self.residues_data], ignore_index=True)

        if self.data.empty and self.childs:
            for c in self.childs:
                child_data = c.get_data(aggregate=aggregate, residual=residual, data2=pd.DataFrame(), first=False)
                if not child_data.empty:
                    data2 = pd.concat([data2, child_data], ignore_index=True)

        # Remove duplicates if any
        if not data2.empty:
            data2 = data2.drop_duplicates().reset_index(drop=True)

        return data2

    def is_value_inside(self, rt_val, mz_val):
        """

        """
        isin = ((rt_val > self.boundaries[0]) &
                (rt_val < self.boundaries[1])) & (
                       (mz_val > self.boundaries[2]) &
                       (mz_val < self.boundaries[3]))

        return isin

    def compute_childs(self,
                       res_mz: int,
                       res_rt: int,
                       min_gap: int,
                       min_size=50):
        """Compute child nodes at higher resolution.
        
        Args:
            res_mz (int): m/z resolution power of 10
            res_rt (int): retention time resolution power of 10
            min_gap (int): minimum gap between regions
            min_size (int): minimum size for a region to become a child
        """
        logger = logging.getLogger(__name__)
        
        if self.data.empty:
            logger.debug(f'Node {self.name}: Data is empty, childs already computed')
            return
            
        logger.debug(f'Node {self.name}: Computing children with res_mz={res_mz}, res_rt={res_rt}')
        

        try:
            ROIs = extract_ROIs(spectra=self.data,
                                res_pow10_mz=res_mz,
                                res_pow10_rt=res_rt,
                                min_gap=min_gap,
                                roi_root_path=self.name)
            logger.info(f'Node {self.name}: Found {len(ROIs)} ROIs before filtering')
            valid_rois = 0
            filtered_out = 0
            indices_to_drop = []
            
            for roi in ROIs:
                # Check if ROI meets criteria
                if (len(roi['data'].index) >= min_size and 
                    not roi['data'].empty and
                    sps.variation(roi['data']['rt']) > 0):
                    # Create child node
                    child = Node(name=roi['roi_path'],
                                parent=self,
                                childs=[],
                                data=roi['data'].copy(),
                                mask=roi['mask'],
                                features=create_roi_feature_dict(roi))
                    self._childs.append(child)
                    # Mark data for removal from parent
                    indices_to_drop.extend(roi['data'].index.tolist())
                    valid_rois += 1
                else:
                    filtered_out += 1
            logger.info(f'Node {self.name}: {filtered_out} ROIs filtered out by min_size/variation criteria')
            # Remove data that went to children
            if indices_to_drop:
                self._residues_data = self._data.copy()
                self._data = self._data.drop(indices_to_drop).reset_index(drop=True)
            logger.info(f'Node {self.name}: Created {valid_rois} child nodes')
        except Exception as e:
            logger.error(f'Error computing children for node {self.name}: {str(e)}')
            raise

        return

    def write_on_disk(self, folder: str):
        """

        """
        tmp_dict = self.features
        if not os.path.exists(folder + '/' + tmp_dict['roi_path']):
            os.makedirs(folder + '/' + tmp_dict['roi_path'],
                        mode=0o777,
                        exist_ok=True)

            # save mask as compressed numpy array
        np.savez_compressed(folder + '/' + tmp_dict['roi_path'] + '/mask.npz',
                            mask=self.mask)

        # save features as JSON
        with open(folder + '/' + tmp_dict['roi_path'] + '/meta.json',
                  'w') as f:
            json.dump(tmp_dict, f, indent=4)

            # save data to hdf
        if not self.data.empty:
            with pd.HDFStore(folder + '/' + tmp_dict['roi_path'] +
                             '/data.h5') as store:
                store['data'] = self.data

        if not self.residues_data.empty:
            with pd.HDFStore(folder + '/' + tmp_dict['roi_path'] +
                             '/residue_data.h5') as store:
                store['data'] = self.residues_data

        return

    def view(self,
             interpolate=True,
             smooth=True,
             residual=True,
             lv=tuple(),
             agg='max'):
        """
        """
        if not lv:
            lv = (self.features['grid']['res_pow10_rt'],
                  self.features['grid']['res_pow10_mz'])

        X = self.get_data(aggregate=True, residual=residual)
        grid = Gridder(lv[1], lv[0], X['mz'].min(), X['rt'].min(),
                       X['mz'].max(), X['rt'].max())
        img = grid.summary(X, aggregator=agg)
        if interpolate:
            img = interpolate_grid(img, 'linear')
        if smooth:
            img = cv2.blur(img, (5, 5), borderType=0)

        return img

    def visualize(self, interpolate=True, smooth=True):
        """
        """
        X = self.data
        grid = Gridder(self.features['grid']['res_pow10_mz'],
                       self.features['grid']['res_pow10_rt'], X['mz'].min(),
                       X['rt'].min(), X['mz'].max(), X['rt'].max())
        img = grid.summary(X, aggregator='max')
        bg = (img == 0)

        if interpolate:
            img = interpolate_grid(img, 'linear')
            bg = (img == 0)
        if smooth:
            img = cv2.blur(img, (5, 5), borderType=0)
            img[bg] = 0  # set background to zero

        # definitions for the axes
        left, width = 0.1, 0.65
        bottom, height = 0.1, 0.65
        spacing = 0.005

        rect_scatter = [left, bottom, width, height]
        rect_histx = [left, bottom + height + spacing, width, 0.2]
        rect_histy = [left + width + spacing, bottom, 0.2, height]

        # start with a rectangular Figure
        plt.figure(figsize=(8, 8))

        ax_node = plt.axes(rect_scatter)
        ax_node.tick_params(direction='in', top=True, right=True)
        ax_histx = plt.axes(rect_histx)
        ax_histx.tick_params(direction='in', labelbottom=False)
        ax_histy = plt.axes(rect_histy)
        ax_histy.tick_params(direction='in', labelleft=False)

        # the scatter plot:
        ax_node.imshow(img)

        # now the side plots:
        ax_histx.plot(img.max(axis=0))
        ax_histy.plot(img.max(axis=1).T)

        plt.show()

        return img


#
# Tree creation
#
def expand_node(node, param, lv):
    for n in node.childs:
        if not n.childs:
            n.compute_childs(param[0][lv], param[1][lv], param[2][lv])
        else:
            expand_node(n, param, lv)


def create_Tree(spectra: pd.DataFrame,
                res_mz: list = [0, 2, 3, 4, 5],
                res_rt: list = [0, 0, 0, 0, 0],
                min_gap: list = [2, 2, 4, 5, 5]):
    """Create a multiresolution tree from mass spectrometry data.
    
    Args:
        spectra: DataFrame with columns 'rt', 'mz', 'intensity'
        res_mz: List of m/z resolution powers of 10 for each level
        res_rt: List of retention time resolution powers of 10 for each level  
        min_gap: List of minimum gaps between regions for each level
        
    Returns:
        Node: Root node of the multiresolution tree
        
    Raises:
        ValueError: If parameter lists have different lengths
    """
    logger = logging.getLogger(__name__)
    
    # Validate inputs
    if len(res_mz) != len(res_rt) or len(res_mz) != len(min_gap):
        raise ValueError("res_mz, res_rt, and min_gap must have the same length")
        
    if spectra.empty:
        logger.warning("Empty spectra provided for tree creation")
        return Node(name='0', parent=None, data=spectra)
    
    logger.info(f"Creating multiresolution tree with {len(res_mz)} levels")
    logger.info(f"Input data: {len(spectra)} data points")
    
    param = (res_mz, res_rt, min_gap)
    tree = Node(name='0', parent=None, data=spectra.copy())

    try:
        for level in range(len(res_mz)):
            logger.info(f"Processing level {level + 1}/{len(res_mz)} "
                        f"(res_mz={res_mz[level]}, res_rt={res_rt[level]}, min_gap={min_gap[level]})")
            if level == 0:
                # Decompose the root node at the first level
                tree.compute_childs(res_mz[0], res_rt[0], min_gap[0])
            else:
                expand_node(tree, param, level)
        logger.info("Tree creation completed successfully")
        return tree
    except Exception as e:
        logger.error(f"Error during tree creation: {str(e)}")
        raise
