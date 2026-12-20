import random
import torch
import torch.nn as nn
import numpy as np

# Ensure reproducibility of experiments
def same_seeds(seed):
    # Set seed for CPU to generate random numbers
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        # Set seed for specific GPU to generate random numbers
        torch.cuda.manual_seed(seed)
        # Set seed for all GPUs to generate random numbers
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    # This will make the program spend a bit more time at the start to find the best convolution algorithm for each convolution layer,
    # which can accelerate the network.
    torch.backends.cudnn.benchmark = False
    # Setting deterministic to True means that the returned convolution algorithms will be fixed, i.e., the default algorithm.
    # If combined with setting Torch's random seed to a fixed value, it should ensure that the output is fixed for the same input each time the network runs.
    torch.backends.cudnn.deterministic = True

# Model weight initialization
def init_weights(m):
    # If model m is nn.Conv1d type (1D convolutional layer)
    if isinstance(m, nn.Conv1d):
        # Use Kaiming initialization method (also known as He initialization) to initialize weights
        # This initialization method is typically used for convolutional layers and can speed up convergence.
        nn.init.kaiming_normal_(m.weight.data)

        # If the model has bias terms
        if m.bias is not None:
            # Initialize bias terms to 0
            m.bias.data.zero_()

    # If model m is nn.BatchNorm1d type (1D batch normalization layer)
    elif isinstance(m, nn.BatchNorm1d):
        # Initialize weight terms to 1
        m.weight.data.fill_(1)

        # Initialize bias terms to 0
        m.bias.data.zero_()

    # If model m is nn.Linear type (fully connected layer)
    elif isinstance(m, nn.Linear):
        # Initialize weights using normal distribution with mean 0 and standard deviation 0.01
        nn.init.normal_(m.weight.data, mean=0, std=0.01)

        # If the model has bias terms
        if m.bias is not None:
            # Initialize bias terms to 0
            m.bias.data.zero_()

    elif isinstance(m, nn.Conv3d):
        torch.nn.init.kaiming_normal_(m.weight.data)
        # If the model has bias terms
        if m.bias is not None:
            # Initialize bias terms to 0
            m.bias.data.zero_()

    elif isinstance(m, nn.BatchNorm3d):
        m.weight.data.fill_(1)
        m.bias.data.zero_()

# Standardization
def standard(X):
    max_value = np.max(X)
    min_value = np.min(X)
    if max_value == min_value:
        return X
    return (X - min_value) / (max_value - min_value)

# Convert tensor to numpy
def tensor_to_numpy(tensor):
    if isinstance(tensor, torch.Tensor):
        if tensor.is_cuda:  # Check if on GPU
            return tensor.cpu().detach().numpy()  # Move data to CPU and convert to NumPy
        else:
            return tensor.detach().numpy()  # Directly convert to NumPy
    else:
        return tensor  # If not Tensor, return original data

def cem(data, prior_target):
    # Basic implementation of the Constrained Energy Minimization (CEM) detector
    # Farrand, William H., and Joseph C. Harsanyi. "Mapping the distribution of mine tailings
    # in the Coeur d'Alene River Valley, Idaho, through the use of a constrained energy minimization
    # technique." Remote Sensing of Environment 59, no. 1 (1997): 64-76.
    size = data.shape  # Get the size of image matrix
    R = np.dot(data, data.T / size[1])  # R = X*X'/size(X,2);
    w = np.dot(np.linalg.pinv(R), prior_target)  # w = (R+lamda*eye(size(X,1)))\d ;
    result = np.dot(w.T, data).T  # y=w'* X;
    # result = result.reshape(100, 100)
    return result

def sam(data, prior_target):
    # Basic implementation of the Spectral Angle Mapper (SAM)
    # Kruse, Fred A., A. B. Lefkoff, J. W. Boardman, K. B. Heidebrecht, A. T. Shapiro, P. J. Barloon,
    # and A. F. H. Goetz. "The spectral image processing system (SIPS)—interactive visualization and analysis
    # of imaging spectrometer data." Remote sensing of environment 44, no. 2-3 (1993): 145-163.
    size = data.shape
    ld = np.sqrt(prior_target.T.dot(prior_target))
    result = np.zeros((1, size[1]))
    for i in range(size[1]):
        x = data[:, i]
        lx = np.sqrt(x.T.dot(x))
        cos_angle = x.dot(prior_target) / (lx * ld)
        angle = np.arccos(cos_angle)
        result[:, i] = 1 / abs(angle)
    result = result.T
    # result = result.reshape(100, 100)
    return result

def get_CEM_target(num, detection, HSIdata, datasetname, save=False):
    # Get indices of the largest num% data
    indices = np.argsort(detection.flatten())[-num:]
    save_numpy = HSIdata.data_2d[indices][:]
    save_label = detection[indices]

    if save:
        np.save("./dataset/data/Get_{}_{}_TargetSample.npy".format(datasetname, num), save_numpy)
        np.save("./dataset/data/Get_{}_{}_TargetSample_label.npy".format(datasetname, num), save_label)
        print("Coarse detection target data saved")
    return save_numpy, save_label


def ace_detector(image_2d, target_spectrum, lambda_reg=1e-6):
    """
    ACE 检测器，接口与 CEM 兼容。
    当协方差矩阵奇异时，自动增大正则化参数。
    """
    target_spectrum = np.asarray(target_spectrum).flatten()
    if image_2d.shape[0] == len(target_spectrum):
        X = image_2d.T
    else:
        X = image_2d

    N, p = X.shape

    # 去均值
    mean_vec = np.mean(X, axis=0)
    X_centered = X - mean_vec
    t_centered = target_spectrum - mean_vec

    # 协方差矩阵
    R_hat = np.cov(X_centered.T)
    reg = lambda_reg * np.eye(p)

    # 尝试求逆，若奇异则逐步增大正则化
    max_attempts = 5
    for attempt in range(max_attempts):
        try:
            G = np.linalg.inv(R_hat + reg)
            break
        except np.linalg.LinAlgError:
            reg *= 10   # 增大10倍
            if attempt == max_attempts - 1:
                # 最后一次尝试，使用伪逆作为后备
                G = np.linalg.pinv(R_hat + reg)

    # 计算 ACE 统计量
    sG = t_centered @ G @ t_centered          # 标量
    GX = G @ X_centered.T                     # (p, N)
    num = (t_centered @ GX) ** 2              # (N,)
    xGx = np.sum(X_centered * (GX.T), axis=1) # (N,)
    denom = sG * xGx
    denom[denom < 1e-12] = 1e-12
    detection = num / denom
    return detection

def get_ACE_target(num, image_2d, target_spectrum, datasetname, save=False, lambda_reg=1e-6):
    """
    用 ACE 检测器提取 top‑k 个最像目标的像素样本。
    接口与 get_CEM_target 完全一致，但内部使用 ACE 计算检测值。
    参数:
        num : int, 要提取的像素数
        image_2d : numpy.ndarray, shape (p, N) 或 (N, p)
        target_spectrum : numpy.ndarray, shape (p,)
        datasetname : str
        save : bool
        lambda_reg : float
    返回:
        save_numpy : (num, p) 光谱数据
        save_label : (num,) 检测值
    """
    # 1. 计算 ACE 检测值
    detection = ace_detector(image_2d, target_spectrum, lambda_reg)

    # 2. 取响应最大的 num 个像素索引
    indices = np.argsort(detection.flatten())[-num:]

    # 3. 提取对应的光谱和标签
    # 确保 image_2d 是 (N, p) 以便索引
    if image_2d.shape[0] != len(target_spectrum):
        X = image_2d  # 已经是 (N, p)
    else:
        X = image_2d.T
    save_numpy = X[indices, :]
    save_label = detection[indices]

    # 4. 保存（可选）
    if save:
        np.save(f"./dataset/data/Get_{datasetname}_{num}_TargetSample_ACE.npy", save_numpy)
        np.save(f"./dataset/data/Get_{datasetname}_{num}_TargetSample_label_ACE.npy", save_label)
        print("ACE coarse detection target data saved")

    return save_numpy, save_label


def get_ACE_background(num, image_2d, target_spectrum, HSIdata, datasetname, save=False, lambda_reg=1e-6):
    """
    使用 ACE 检测器提取最像背景的 num 个像素。
    参数:
        num : int, 要提取的像素数
        image_2d : numpy.ndarray, shape (p, N) 或 (N, p)
            高光谱数据
        target_spectrum : numpy.ndarray, shape (p,)
            目标光谱向量
        HSIdata : 数据集对象，需要包含 data_2d 属性
        datasetname : str
        save : bool
        lambda_reg : float, 正则化系数
    返回:
        save_numpy : (num, p) 光谱数据
        save_label : (num,) 检测值
    """
    # 1. 计算 ACE 检测值（调用已有的 ace_detector）
    detection = ace_detector(image_2d, target_spectrum, lambda_reg)

    # 2. 获取最小的 num 个像素的索引（最像背景）
    # 注意：ACE 值越小越像背景，所以取最小的 num 个
    indices_all = np.argsort(detection.flatten())  # 从小到大排序
    selected_indices = indices_all[:num]  # 取前 num 个

    # 3. 提取对应的光谱和标签
    # 确保 image_2d 是 (N, p) 以便索引
    if image_2d.shape[0] == len(target_spectrum):
        X = image_2d.T  # (p, N) -> (N, p)
    else:
        X = image_2d  # 已是 (N, p)

    save_numpy = X[selected_indices, :]
    save_label = detection[selected_indices]

    # 4. 可选：标准化（与 get_CEM_background 保持一致）
    # 但检测值已经是 ACE 响应，通常不需要再标准化，如果要做可以：
    # save_label = standard(save_label)   # 需要先定义 standard

    # 5. 保存
    if save:
        np.save(f"./dataset/data/Get_{datasetname}_{num}_BackgroundSample_ACE.npy", save_numpy)
        np.save(f"./dataset/data/Get_{datasetname}_{num}_BackgroundSample_label_ACE.npy", save_label)
        print("ACE coarse detection background data saved")

    return save_numpy, save_label

def get_CEM_background(num, detection, HSIdata, datasetname, save=False):
    # Get indices of the smallest num% data
    indices_all = np.argsort(detection.flatten())[:2000]

    random_indices = np.random.choice(indices_all.size, size=num, replace=False)
    selected_elements = indices_all[random_indices]

    detection[np.argsort(detection.flatten())[-1:]] = detection[np.argsort(detection.flatten())[-2:-1]]
    detection = standard(detection)

    save_numpy = HSIdata.data_2d[selected_elements][:]
    save_label = detection[selected_elements]

    if save:
        np.save("./dataset/data/Get_{}_{}_BackgroundSample.npy".format(datasetname, num), save_numpy)
        np.save("./dataset/data/Get_{}_{}_BackgroundSample_label.npy".format(datasetname, num), save_label)
        print("Coarse detection background data saved")
    return save_numpy, save_label

if __name__ == '__main__':
    a = "sa"
    print("./dataset/data/Get_SandiegoB_{}_BackgroundSample.npy".format(a))



