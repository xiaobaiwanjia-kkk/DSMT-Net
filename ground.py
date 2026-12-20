import numpy as np, scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

mat = sio.loadmat('./Cri.mat')
keys = [k for k in mat.keys() if not k.startswith('__')]
print("keys:", keys)

# ---- 找数据立方体（优先常见名字）----
data_key = None
for name in ('data', 'X', 'img', 'image', 'HSI', 'hsi'):
    if name in keys:
        data_key = name
        break
if data_key is None:
    # 退而求其次：挑不是标签的那个 3D 数组
    for k in keys:
        arr = mat[k]
        if isinstance(arr, np.ndarray) and arr.ndim == 3:
            data_key = k
            break

hsi = np.asarray(mat[data_key])
print(f"\n=== 数据立方体 ===")
print(f"key       : {data_key}")
print(f"shape     : {hsi.shape}")
print(f"dtype     : {hsi.dtype}")
print(f"min/max   : {hsi.min()} / {hsi.max()}")

# ---- 判断波段在哪一维 ----
# 常见约定：(H, W, B) 或 (B, H, W)
if hsi.shape[2] <= hsi.shape[0] and hsi.shape[2] <= hsi.shape[1]:
    n_bands = hsi.shape[2]
    layout = "(H, W, B)"
elif hsi.shape[0] <= hsi.shape[1] and hsi.shape[0] <= hsi.shape[2]:
    n_bands = hsi.shape[0]
    layout = "(B, H, W)"
else:
    n_bands = hsi.shape[2]
    layout = "(?, ?, B)"

print(f"layout    : {layout}")
print(f"波段数 B  : {n_bands}")

# 如果 mat 里存了波长/波段名，也一并打印
for wk in ('wavelength', 'wavelengths', 'bands', 'wls'):
    if wk in keys:
        wl = np.asarray(mat[wk]).squeeze()
        print(f"{wk}: shape={wl.shape}, 前5个={wl[:5]} ... 后5个={wl[-5:]}")
        break

# ---- 取一个波段可视化（比如第 0 波段）----
band_idx = 0
if layout == "(H, W, B)":
    band = hsi[:, :, band_idx]
else:
    band = hsi[band_idx, :, :]

# ---- 标签 ----
if 'gt' in keys:
    gt = np.asarray(mat['gt'])
else:
    cand = [k for k in keys if any(s in k.lower() for s in ('gt', 'label', 'ground'))]
    if not cand:
        cand = [k for k in keys
                if getattr(mat[k], 'ndim', 0) == 2 and mat[k].dtype != np.float64]
    gt = np.asarray(mat[cand[0]])
    print("using gt key:", cand[0])

print("\n=== 标签 ===")
print("gt shape:", gt.shape, "dtype:", gt.dtype)
print("values:", dict(zip(*np.unique(gt, return_counts=True))))

# ---- 画图 ----
fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].imshow(band, cmap='gray')
ax[0].set_title(f'{data_key} band#{band_idx}')

if len(np.unique(gt)) == 2:
    ax[1].imshow(gt > 0, cmap=mcolors.ListedColormap(['black', 'red']))
else:
    ax[1].imshow(gt, cmap='jet')
ax[1].set_title('GT')

# 简单平均波段图（伪彩）
if layout == "(H, W, B)":
    rgb = hsi[:, :, [n_bands//3, n_bands//2, 2*n_bands//3]]
else:
    rgb = np.transpose(hsi[[n_bands//3, n_bands//2, 2*n_bands//3], :, :], (1, 2, 0))
rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
ax[2].imshow(rgb)
ax[2].set_title('pseudo-RGB')

plt.tight_layout()
plt.show()