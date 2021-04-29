# preprocessing
noise_model = 'constant_quantile'
noise_q = 0.2

# decomposition
res_mz = [0, 2, 3, 4, 5]
res_rt = [0, 0, 0, 0, 0]
min_gap = [2, 2, 4, 5, 5]

# peak_picking
lv = 2
mz_lv = res_mz[lv]
rt_lv = res_rt[lv]

# score
d = (0.001, 5)

# outputs
tree_name = 'MRH_tree.pk1'
peaks_name = 'MRH_peaks.csv'
