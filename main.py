import argparse
import os
import torch
import numpy as np
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import ddpm_1d
import ddgan_1d
from evaluating_indicator.HSI_AUC import cal_auc, cal_auc_pd_tau, cal_auc_pf_tau
import util,model,dataOperation
from dataset import ts_generation
from ddpm_1d import TransformFeatureDimensions, read_GenTarget_pixel_To_numpy, tarin_diffusion, gen_newsample, exclude_repeatable_band
from ddgan_1d import train_ddgan, gen_newsample_ddgan
from lossfunction import New_loss


# ABUB1 / ABUB2 / ABUB3 / ABUB4
device = 0

parser = argparse.ArgumentParser(description='hyperspectral target detection')
parser.add_argument('--data_dir', type=str, default='./dataset/')
#  Sandiego_A    /  Sandiego_B    /  GrandIsle     /  HYDICE        /
#  abu-airport-1 /  abu-airport-2 /  abu-airport-3 /  abu-airport-4 /
#  abu-beach-1   /  abu-beach-2   /  abu-beach-3   /  abu-beach-4   /
#  abu-urban-1   /  abu-urban-2   /  abu-urban-3   /  abu-urban-4   /  abu-urban-5   /
#  UTD3          /  UTD5          /  UTD7          /
parser.add_argument("--dataset_name",type=str, default='Sandiego_A')
parser.add_argument('--decay', type=int, default=1000 , help="decay of learning rate")
parser.add_argument("--num_epoch", type=int, default=50, help="epoch number of pre_training")
parser.add_argument("--batch_size", type=int, default=64, help="batch size of training")
parser.add_argument("--lr", type=float, default=0.0001, help="adam: learning rate")
parser.add_argument('--weight_decay', type=float, default=1e-4, help="decay of optimizer")
parser.add_argument('--seed', type=int, default=1786, help="seed")
parser.add_argument('--margin1', type=float, default=0.98, help="margin1")
parser.add_argument('--margin2', type=float, default=0.98, help="margin2")
parser.add_argument('--beta', type=float, default=0.03, help="beta")
parser.add_argument('--epsilons', type=float, default=5.0, help="epsilons")
parser.add_argument('--patience', type=int, default=1000, help="patience of early stop")
parser.add_argument("--margin", type=float, default=0.6, help="the margin value of ContrastiveLoss")
parser.add_argument("--fusion_ratio", type=float, default=0.5, help="detection fusion rate")
parser.add_argument("--use_ddgan", action='store_true', help="use DDGAN instead of DDPM for generation")
parser.add_argument("--generator_type", type=str, default='ddgan', choices=['ddpm', 'ddgan'], help="type of generator to use")
parser.add_argument("--use_multiscale", action='store_true', default=True, help="use multi-scale transformer")
parser.add_argument("--num_scales", type=int, default=3, help="number of scales for multi-scale transformer")
parser.add_argument("--use_sparse_attn", action='store_true', help="use sparse attention in multi-scale transformer")

args = parser.parse_args()
print(args)
import numpy as np



def train(dataset_name, model1, prior_target, train_loader, optimizer, scheduler,
          num_epoch, seed, margin1, margin2, beta, epsilon,
          # ===== 新增参数：用于验证 =====
          val_data_2d,  # 形状 (N, bands) 的像素矩阵
          val_gt,  # 形状 (N,) 的标签向量（0/1）
          val_h, val_w,  # 图像高宽，用于重塑检测图（可选）
          eval_interval=5  # 每隔多少个epoch评估一次
          ):
    """
    训练三元组网络，并在训练中自动保存验证集上AUC最高的模型。
    """
    best_auc = 0.0
    best_epoch = 0
    # 准备验证所需的先验特征（只需计算一次）
    device = prior_target.device
    model1.eval()
    with torch.no_grad():
        prior_feat = model1.embed_net(prior_target)  # (1, feat_dim)
        prior_feat_np = prior_feat.cpu().numpy()
    model1.train()  # 恢复训练模式

    for epoch in range(num_epoch):
        if epoch != 0:
            # 加载断点（保留原逻辑）
            path_checkpoint = './EncoderModel_{}_seed_{}_margin1_{}_margin2_{}_beta_{}_epsilon_{}.pt'.format(
                dataset_name, seed, margin1, margin2, beta, epsilon)
            checkpoint = torch.load(path_checkpoint)
            model1.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        model1.train()
        train_loss = 0
        for positive, negative in train_loader:
            optimizer.zero_grad()
            PositiveFusion = dataOperation.mixup_generate_sample(prior_target, positive, positive.shape[0], alpha=0.01)
            out1, out2, out3 = model1(prior_target, PositiveFusion, negative)
            loss = New_loss(out1, out2, out3, margin1=margin1, beta=beta, margin2=margin2, epsilon=epsilon)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        scheduler.step()

        # 保存每个epoch的checkpoint（原逻辑）
        torch.save({
            'model_state_dict': model1.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, './EncoderModel_{}_seed_{}_margin1_{}_margin2_{}_beta_{}_epsilon_{}.pt'.format(
            dataset_name, seed, margin1, margin2, beta, epsilon))

        # ========== 新增：周期性评估并保存最优模型 ==========
        if (epoch + 1) % eval_interval == 0 or epoch == num_epoch - 1:
            current_auc = evaluate_auc_on_val(
                model1.embed_net, prior_feat_np, val_data_2d, val_gt
            )
            print(f'Epoch {epoch + 1}/{num_epoch}, Val AUC: {current_auc:.4f}')
            if current_auc > best_auc:
                best_auc = current_auc
                best_epoch = epoch
                # 保存最优模型权重（仅保存 embed_net 部分，便于检测）
                torch.save(model1.embed_net.state_dict(),
                           './BestEncoder_{}_seed_{}_auc_{:.4f}.pt'.format(
                               dataset_name, seed, best_auc))
                print(f'🎯 New best model saved! AUC={best_auc:.4f} at epoch {epoch + 1}')

    print(f'✅ Training completed! Best AUC: {best_auc:.4f} (epoch {best_epoch + 1})')

def evaluate_auc_on_val(embed_net, prior_feat, data_2d, gt):
    """
    在验证集上计算AUC。
    embed_net: 特征提取网络
    prior_feat: 先验目标特征（已提取好的numpy数组，shape (1, feat_dim)）
    data_2d: 所有像素光谱，shape (N, bands)
    gt: 标签，shape (N,)
    """
    embed_net.eval()
    device = next(embed_net.parameters()).device
    batch_size = 1024
    N = data_2d.shape[0]
    sim_list = []
    with torch.no_grad():
        for i in range(0, N, batch_size):
            batch = data_2d[i:i+batch_size]          # (B, bands)
            batch_t = torch.from_numpy(batch).float().to(device)
            feats = embed_net(batch_t)               # (B, feat_dim)
            feats_np = feats.cpu().numpy()           # <--- 这一行必须存在！
            # 计算余弦相似度
            sim = np.sum(feats_np * prior_feat, axis=1) / (
                np.linalg.norm(feats_np, axis=1) * np.linalg.norm(prior_feat) + 1e-8
            )
            sim_list.append(sim)
    sim_all = np.concatenate(sim_list)
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(gt, sim_all)
    return auc(fpr, tpr)

def detec(embed_net, prior_target, detec_data, height, width):
    embed_net.eval()
    val_loader = DataLoader(detec_data, batch_size=height, shuffle=False)
    detec_result = []
    detec_feature = []

    for data in val_loader:
        with torch.no_grad():
            output1 = embed_net(prior_target)
            output2 = embed_net(data)
            sim = F.cosine_similarity(output1, output2, dim=1)
            detec_feature.append(output2)
            detec_result.append(sim)

    detec_result = torch.squeeze(torch.stack(detec_result, dim=0))
    detec_result = torch.reshape(detec_result, (height * width, -1))

    return detec_result


if __name__ == '__main__':

    i = 0
    util.same_seeds(0)

    HSIdataset = dataOperation.HSIdata( os.path.join(args.data_dir, '{}.mat'.format(args.dataset_name) ), 9, device)
    Select_Prior, SelectPrior_X, SelectPrior_Y = ts_generation.ts_generation(HSIdataset.data_3d,HSIdataset.gt, 7)
    CorseDetection = util.standard(util.cem(HSIdataset.data_2d.transpose(1, 0), Select_Prior))

    background_num = int(10000 * 0.2)
    CorseDetectionBackground,CorseDetectionBackground_label = util.get_CEM_background(background_num, CorseDetection, HSIdataset, args.dataset_name, save=False)

    target_num = int(10000 * 0.004)
    CorseDetectionTarget, CorseDetectionTarget_label = util.get_CEM_target(target_num, CorseDetection, HSIdataset, args.dataset_name, save=False)

    Select_Prior = Select_Prior.transpose(1, 0)

    diffusion_traindata_numpy = CorseDetectionTarget
    diffusion_traindata_tensor = torch.FloatTensor(diffusion_traindata_numpy)

    diffusion_traindata_tensor = TransformFeatureDimensions(diffusion_traindata_tensor, args.dataset_name)

    gen_sample_nums = 2000

    # Choose generator type: DDGAN or DDPM
    if args.generator_type == 'ddgan' or args.use_ddgan:
        print("Using DDGAN for pseudo-target sample generation...")

        # Check if DDGAN model exists, otherwise train it
        if not os.path.exists('./pth/ddgan_{}_use_{}_sample.pt'.format(args.dataset_name, diffusion_traindata_tensor.shape[0])):
            print("Training DDGAN model...")
            generator_model = train_ddgan(diffusion_traindata_tensor, args.dataset_name, save=True)

        model_path = './pth/ddgan_{}_use_{}_sample.pt'.format(
            args.dataset_name, diffusion_traindata_tensor.shape[0])
        npy_path = "./dataset/data/From_{}_{}_GenSample_{}.npy".format(
            target_num, args.dataset_name, gen_sample_nums)

        if not os.path.exists(npy_path):
            # ---------- 1. 加载 checkpoint ----------
            ckpt = torch.load(model_path, map_location='cpu')

            if isinstance(ckpt, dict) and 'generator' in ckpt:
                state_dict = ckpt['generator']
                seq_length = ckpt['seq_length']
                target_center_use = ckpt['target_center']
                print(f"[info] 从 checkpoint 读取: seq_length={seq_length}, "
                      f"target_center.shape={tuple(target_center_use.shape)}")
            else:
                # 兼容旧格式
                state_dict = ckpt
                seq_length = diffusion_traindata_tensor.shape[2]
                target_center_use = Select_Prior
                print("[warn] 检测到旧格式 checkpoint")

            # ---------- 2. 构造生成器（含 condition_dim） ----------
            generator_model = ddgan_1d.DDGANGenerator1D(
                dim=128, dim_mults=(1, 2, 4, 8), channels=1,
                latent_dim=128,
                condition_dim=seq_length,  # ★ 必须传
            )
            generator_model.load_state_dict(state_dict)  # ★ 只传 generator 里的 state_dict

            # ---------- 3. 采样 ----------
            Generate_TargetSample = gen_newsample_ddgan(
                generator_model, args.dataset_name,
                seq_length,
                gen_sample_nums, target_num, device,
                target_center=target_center_use,  # ★ 用 checkpoint 里保存的
                save=True)
        else:
            Generate_TargetSample = read_GenTarget_pixel_To_numpy(npy_path)
            Generate_TargetSample = torch.FloatTensor(Generate_TargetSample).to(device)

    else:
        print("Using DDPM for pseudo-target sample generation...")

        # Original DDPM code
        if not os.path.exists('./pth/ddpm_{}_use_{}_sample.pt'.format(args.dataset_name, diffusion_traindata_tensor.shape[0])):
            diffusion_model = tarin_diffusion(diffusion_traindata_tensor, args.dataset_name, save=True)

        if not os.path.exists("./dataset/data/From_{}_{}_GenSample_{}.npy".format(target_num, args.dataset_name, gen_sample_nums)):
            m_state_dict = torch.load('./pth/ddpm_{}_use_{}_sample.pt'.format(args.dataset_name, diffusion_traindata_tensor.shape[0]))
            diffusion_model = ddpm_1d.Unet1D(dim=128, dim_mults=(1, 2, 4, 8), channels=1)
            diffusion_model.load_state_dict(m_state_dict)
            Generate_TargetSample = gen_newsample(diffusion_model, args.dataset_name, diffusion_traindata_tensor.shape[2],
                                                  gen_sample_nums, target_num, device, save=True)
        else:
            Generate_TargetSample = read_GenTarget_pixel_To_numpy("./dataset/data/From_{}_{}_GenSample_{}.npy".format(target_num, args.dataset_name, gen_sample_nums))
            Generate_TargetSample = torch.FloatTensor(Generate_TargetSample).to(device)

    Generate_TargetSample = exclude_repeatable_band(Generate_TargetSample, args.dataset_name)

    util.same_seeds(args.seed)
    embednet = model.ViT(dim=128, patch_size=1, channel=diffusion_traindata_tensor.shape[2], split_bandlength=9,
                         depth=2, heads=4, mlp_dim=8, dropout=0.1, emb_dropout=0.1,
                         use_multiscale=args.use_multiscale, num_scales=args.num_scales,
                         use_sparse_attn=args.use_sparse_attn, verbose=True)
    net = model.TripletNet(embednet).to(device)
    net.apply(util.init_weights)
    optimizer = optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.decay], gamma=0.1)
    train_set = dataOperation.data_loader(Select_Prior, Generate_TargetSample, CorseDetectionBackground,
                                          device)
    trainData = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)

    train(args.dataset_name, net, torch.FloatTensor(Select_Prior).to(device), trainData, optimizer, scheduler,
          args.num_epoch, args.seed, args.margin1, args.margin2, args.beta, args.epsilons,
          # 新增参数：
          val_data_2d=HSIdataset.data_2d,  # 整个图像的二维数据 (N, bands)
          val_gt=HSIdataset.label,  # 标签 (N,)
          val_h=HSIdataset.data_3d_tensor.shape[0],
          val_w=HSIdataset.data_3d_tensor.shape[1],
          eval_interval=5  # 每5个epoch评估一次
          )

    net.eval()
    # ========== 加载最后一个epoch的完整模型 ==========
    path_checkpoint = './EncoderModel_{}_seed_{}_margin1_{}_margin2_{}_beta_{}_epsilon_{}.pt'.format(
        args.dataset_name, args.seed, args.margin1, args.margin2, args.beta, args.epsilons)
    checkpoint = torch.load(path_checkpoint, map_location='cuda:0')
    net.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded checkpoint from {path_checkpoint}")

    import inspect

    print(inspect.signature(detec))
    detec_result = detec(net.embed_net, torch.FloatTensor(Select_Prior).to(device), HSIdataset.data_2d_tensor,
                         HSIdataset.data_3d_tensor.shape[0], HSIdataset.data_3d_tensor.shape[1])
    # import glob
    # import re
    #
    # # 1. 寻找所有最优模型文件
    # best_pattern = f'./BestEncoder_{args.dataset_name}_seed_{args.seed}_auc_*.pt'
    # best_files = glob.glob(best_pattern)
    #
    # if best_files:
    #     # 2. 解析文件名中的AUC值，选择最高者
    #     best_auc = -1
    #     best_path = None
    #     for f in best_files:
    #         match = re.search(r'auc_([\d.]+)\.pt', f)
    #         if match:
    #             auc_val = float(match.group(1))
    #             if auc_val > best_auc:
    #                 best_auc = auc_val
    #                 best_path = f
    #
    #     if best_path is not None:
    #         print(f"✅ Loading best model from {best_path} (AUC={best_auc:.4f})")
    #         # 加载最优的 embed_net 权重（因为 BestEncoder 只保存了 embed_net）
    #         net.embed_net.load_state_dict(torch.load(best_path, map_location='cuda:0'))
    #     else:
    #         # 如果正则没匹配到，直接取第一个文件
    #         print(f"⚠️  Using first found best model: {best_files[0]}")
    #         net.embed_net.load_state_dict(torch.load(best_files[0], map_location='cuda:0'))
    # else:
    #     # 如果没有最优模型，回退到最后一个epoch的完整checkpoint
    #     print("⚠️  No best model found, fallback to last checkpoint.")
    #     path_checkpoint = './EncoderModel_{}_seed_{}_margin1_{}_margin2_{}_beta_{}_epsilon_{}.pt'.format(
    #         args.dataset_name, args.seed, args.margin1, args.margin2, args.beta, args.epsilons)
    #     checkpoint = torch.load(path_checkpoint, map_location='cuda:0')
    #     net.load_state_dict(checkpoint['model_state_dict'])
    # import inspect
    #
    # print(inspect.signature(detec))  # 打印签名
    detec_result = detec(net.embed_net, torch.FloatTensor(Select_Prior).to(device), HSIdataset.data_2d_tensor,
                         HSIdataset.data_3d_tensor.shape[0], HSIdataset.data_3d_tensor.shape[1])

    detec_result = detec_result.cpu().numpy()
    # detec_result = (detec_result - detec_result.min()) / (detec_result.max() - detec_result.min())
    # gamma = 5 # 根据上述分析设定
    # detec_result = np.power(detec_result, gamma)


    # 5. 滤波后重新归一化（可选，但建议做）
    detec_result = (detec_result - detec_result.min()) / (detec_result.max() - detec_result.min() + 1e-8)
    auc1 = cal_auc(detec_result, HSIdataset.label)
    auc2 = cal_auc_pd_tau(detec_result, HSIdataset.label)
    auc3 = cal_auc_pf_tau(detec_result, HSIdataset.label)
    AUCodp = auc1 + auc2 - auc3
    AUCsnpr = auc2 / auc3

    print(f"margin1={args.margin1}, margin2={args.margin2}, beta={args.beta}, epsilon={args.epsilons}, auc={auc1}, pd={auc2}, pf={auc3}, OA={AUCodp}, SNPR={AUCsnpr}")
    # 动态从 gt 或数据里取 H, W
    H, W = detec_result.shape[:2]  # 若 gt 已在作用域内
    # 或：
    # H, W = HSIdataset.gt.shape   # 视你的 dataOperation 里 gt 的变量名而定

    det_map = detec_result.reshape(H, W)
    plt.show()

    # ==================== 保存检测结果 ====================
    import os
    os.makedirs('./results', exist_ok=True)

    # 动态获取图像高宽（不要硬编码 100x100）
    h = HSIdataset.data_3d_tensor.shape[0]
    w = HSIdataset.data_3d_tensor.shape[1]

    # 一维 → 二维
    detection_map  = detec_result.reshape(h, w).astype(np.float32)
    ground_truth_map = HSIdataset.gt.astype(np.int32)      # (H, W)
    y_true  = HSIdataset.label.astype(np.int32)            # (N,)
    y_score = detec_result.flatten().astype(np.float32)    # (N,)

    save_path = f'./results/{args.dataset_name}_detection_results.npz'
    np.savez(save_path,
             detection_map=detection_map,      # 二维检测图 (H, W)
             ground_truth=ground_truth_map,    # 二维真值图 (H, W)
             y_true=y_true,                    # 一维真值标签 (N,)
             y_score=y_score)                  # 一维预测分数 (N,)


