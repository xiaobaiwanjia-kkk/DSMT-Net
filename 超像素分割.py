# slic_hsi_demo.py
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.decomposition import PCA
from skimage.segmentation import slic, mark_boundaries
from skimage.color import label2rgb
from skimage.util import img_as_float

def load_hsi(mat_path, key=None):
    """
    读高光谱 .mat。
    常见格式: 变量名 'data' / 'HSI' / 'img'，形状 (H, W, B) 或 (B, H, W)
    自动识别维度顺序：把波段维放到最后。
    """
    mat = loadmat(mat_path)
    if key is None:
        # 自动挑选最大的 ndarray（排除 __header__ 等元数据）
        candidates = {
            k: v for k, v in mat.items()
            if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 3
        }
        assert candidates, "未找到 3D 数据"
        key = max(candidates, key=lambda k: candidates[k].size)
        print(f"[load_hsi] 自动选择变量: {key}, shape={mat[key].shape}")
    hsi = mat[key].astype(np.float32)

    # 让波段在最后一维
    if hsi.shape[0] < hsi.shape[-1] and hsi.shape[0] < 50:
        # 形如 (B, H, W)
        hsi = np.transpose(hsi, (1, 2, 0))
    elif hsi.shape[1] < 50 and hsi.shape[0] > 50:
        # 形如 (H, B, W)
        hsi = np.transpose(hsi, (0, 2, 1))
    print(f"[load_hsi] 转换后 shape={hsi.shape} (H, W, B)")
    return hsi


def hsi_pca_reduce(hsi, n_components=3):
    """
    把 (H, W, B) 压到 (H, W, n_components)，用于 SLIC 输入。
    先按每个波段做 z-score 标准化，避免高方差波段主导 PCA。
    """
    H, W, B = hsi.shape
    X = hsi.reshape(-1, B)
    X = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-8)

    pca = PCA(n_components=n_components, random_state=0)
    X_pca = pca.fit_transform(X)
    feat = X_pca.reshape(H, W, n_components)

    # 归一化到 [0,1] 方便可视化
    feat_norm = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
    print(f"[hsi_pca_reduce] PCA 解释方差比: {pca.explained_variance_ratio_}")
    return feat_norm, X_pca.reshape(H, W, n_components)


def slic_on_hsi(hsi, n_segments=400, compactness=15.0, sigma=1.0, pca_dim=3):
    feat, _ = hsi_pca_reduce(hsi, n_components=pca_dim)
    segments = slic(
        feat,
        n_segments=n_segments,
        compactness=compactness,
        sigma=sigma,
        start_label=0,
        channel_axis=-1,
    )
    return feat, segments


def visualize_hsi(hsi, feat, segments, rgb_bands=(60, 40, 20)):
    """
    hsi:      (H, W, B)
    feat:     (H, W, 3)  PCA 伪彩色
    segments: (H, W) 超像素标签
    rgb_bands: 三个波段索引，用来合成伪 RGB 显示
    """
    H, W, B = hsi.shape

    # 选三个波段做伪 RGB
    b = [min(i, B - 1) for i in rgb_bands]
    rgb = hsi[..., b].astype(np.float32)
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(rgb)
    axes[0].set_title(f"False RGB (bands {rgb_bands})")
    axes[0].axis("off")

    axes[1].imshow(feat)
    axes[1].set_title("PCA feature (3 comp)")
    axes[1].axis("off")

    axes[2].imshow(mark_boundaries(feat, segments, color=(1, 1, 0), mode="thick"))
    axes[2].set_title(f"Superpixel boundaries (n={segments.max()+1})")
    axes[2].axis("off")

    # 标签着色：均值色填充每个超像素（更能看出"块内一致性"）
    mean_color = np.zeros_like(feat)
    for k in range(segments.max() + 1):
        m = segments == k
        if m.any():
            mean_color[m] = feat[m].mean(axis=0)
    axes[3].imshow(mean_color)
    axes[3].set_title("Mean color per superpixel")
    axes[3].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # ====== 替换成你的 .mat 路径 ======
    mat_path = "./dataset/Sandiego_A.mat"
    # ==================================

    hsi = load_hsi(mat_path)
    feat, seg = slic_on_hsi(hsi, n_segments=200, compactness=15, sigma=1.0)

    # 打印超像素大小统计，方便调参
    sizes = np.bincount(seg.ravel())
    print(f"[stats] 超像素数={len(sizes)}, "
          f"最小={sizes.min()}, 最大={sizes.max()}, 均值={sizes.mean():.1f}")

    visualize_hsi(hsi, feat, seg)