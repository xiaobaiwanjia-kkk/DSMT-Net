import torch


def cosin_similarity(x, y):
    assert x.shape[1] == y.shape[1]
    x_norm = torch.sqrt(torch.sum(x ** 2, dim=1))
    y_norm = torch.sqrt(torch.sum(y ** 2, dim=1))
    x_y_dot = torch.sum(torch.multiply(x, y), dim=1)
    return x_y_dot / (x_norm * y_norm + 1e-8)


def New_loss(prior, positive, negative, margin1=1.0, beta=16, margin2 = 0.98,epsilon = 5):
    p_sim = cosin_similarity(positive, prior)
    n_sim1 = cosin_similarity(negative, prior)
    n_sim2 = cosin_similarity(negative, positive)
    max_n_sim = torch.maximum(n_sim1, n_sim2)

    triplet_loss = (margin1 + max_n_sim - p_sim)
    triplet_loss = torch.relu(triplet_loss)

    Target_intra_loss = torch.relu(margin2 - p_sim)

    p_sim = torch.sigmoid(p_sim)
    n_sim = torch.sigmoid(1 - n_sim1)
    bce_loss = -0.5 * torch.mean(torch.log(p_sim + 1e-8) + torch.log(n_sim + 1e-8))
    # p_sim = torch.sigmoid(p_sim)
    # n_sim = torch.sigmoid(-n_sim1)
    # bce_loss = -0.5 * torch.mean(torch.log(p_sim + 1e-8) + torch.log(n_sim + 1e-8))
    loss = torch.mean(triplet_loss + beta * Target_intra_loss + epsilon * bce_loss)
    # loss = torch.mean(triplet_loss +  epsilon * bce_loss)

    return loss
import torch
import torch.nn.functional as F

def cosin_similarity(a, b):
    # 假设 a, b 是 [batch, dim] 的特征向量
    a_norm = F.normalize(a, p=2, dim=1)
    b_norm = F.normalize(b, p=2, dim=1)
    return (a_norm * b_norm).sum(dim=1)

# def New_loss(prior, positive, negative,
#                       margin1=0.5,          # 调小，建议 0.3~0.5
#                       margin2=0.95,         # 可根据需要调整
#                       beta=0.01,            # 原16太大，建议 < 0.1
#                       epsilon=5.0,          # 可不变
#                       tau=1.0):             # 温度系数（新增）
#     """
#     改进点：
#     1. 难度定义 h = margin1 + max_n_sim - p_sim（本身就是间隔，天然包含负侧）
#     2. 使用带温度的 softmax 生成样本权重，聚焦难样本
#     3. 将 triplet_loss 的 relu 换成 softplus，梯度更平滑
#     4. 大幅降低 beta 避免 TC 项主导
#     """
#     p_sim = cosin_similarity(positive, prior)
#     n_sim1 = cosin_similarity(negative, prior)
#     n_sim2 = cosin_similarity(negative, positive)
#     max_n_sim = torch.maximum(n_sim1, n_sim2)
#
#     # ----- 改进：难度分数（间隔） -----
#     h = margin1 + max_n_sim - p_sim          # 形状 [batch]
#     h = torch.clamp(h, min=0.0, max=2.0)     # 防止极端值
#
#     # ----- 改进：带温度的 softmax 权重 -----
#     weights = torch.softmax(h / tau, dim=0)   # [batch]
#
#     # ----- 改进：用 softplus 替代 relu（软间隔） -----
#     triplet_loss_raw = F.softplus(margin1 + max_n_sim - p_sim)  # [batch]
#
#     # 原有 TC 项（保持但权重调低）
#     Target_intra_loss = torch.relu(margin2 - p_sim)
#
#     # BCE 项保持不变
#     p_sim_sig = torch.sigmoid(p_sim)
#     n_sim_sig = torch.sigmoid(1 - n_sim1)
#     bce_loss = -0.5 * torch.mean(torch.log(p_sim_sig + 1e-8) + torch.log(n_sim_sig + 1e-8))
#
#     # ----- 关键：加权平均 -----
#     weighted_triplet = (weights * triplet_loss_raw).sum()          # 难样本聚焦
#     weighted_tc = (weights * Target_intra_loss).sum()             # 同样加权
#
#     loss = weighted_triplet + beta * weighted_tc + epsilon * bce_loss
#     return loss