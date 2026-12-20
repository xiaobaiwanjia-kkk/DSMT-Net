import einops
import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange, repeat


class DWConv1D(nn.Module):
    def __init__(self, dim=768):
        super(DWConv1D, self).__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)

    def forward(self, x):
        x = x.transpose(1, 2).contiguous()
        x = self.dwconv(x)
        x = x.transpose(1, 2).contiguous()
        return x


class ConvolutionalGLU_1d(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0., kan_degree=3):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        hidden_features = int(2 * hidden_features / 3)
        self.fc1 = nn.Linear(in_features, hidden_features * 2)
        self.dwconv = DWConv1D(hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x, v = self.fc1(x).chunk(2, dim=-1)
        x = self.act(self.dwconv(x)) * v
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        temp = self.fn(x, **kwargs) + x
        return temp


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
        )

    def forward(self, x, mask=None):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale

        if mask is not None:
            mask = F.pad(mask.flatten(1), (1, 0), value=True)
            assert mask.shape[-1] == dots.shape[-1], 'mask has incorrect dimensions'
            mask = mask[:, None, :] * mask[:, :, None]
            dots.masked_fill_(~mask, float('-inf'))
            del mask

        attn = dots.softmax(dim=-1)

        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


# ============================================================================
# Multi-scale Transformer Components
# ============================================================================

class OverlappingPatchMerging(nn.Module):
    def __init__(self, dim, out_dim=None, kernel_size=3, stride=2):
        super().__init__()
        out_dim = out_dim or dim * 2
        self.conv = nn.Conv1d(
            in_channels=dim,
            out_channels=out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        return x


class OverlappingPatchExpanding(nn.Module):
    def __init__(self, dim, out_dim=None, kernel_size=3, stride=2):
        super().__init__()
        out_dim = out_dim or dim // 2
        self.deconv = nn.ConvTranspose1d(
            in_channels=dim,
            out_channels=out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            output_padding=1
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.deconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        return x


class SparseSubspaceAttention(nn.Module):
    def __init__(self, dim, heads=8, subspace_dim_ratio=0.5, top_k_ratio=0.5):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.subspace_dim = int(dim * subspace_dim_ratio)
        if self.subspace_dim % heads != 0:
            self.subspace_dim = ((self.subspace_dim + heads - 1) // heads) * heads
        self.top_k_ratio = top_k_ratio
        self.current_top_k_ratio = top_k_ratio
        self.to_subspace = nn.Linear(dim, self.subspace_dim)
        self.qkv = nn.Linear(self.subspace_dim, self.subspace_dim * 3, bias=False)
        self.to_out = nn.Linear(self.subspace_dim, dim)

    def set_sparsity(self, ratio):
        self.current_top_k_ratio = max(0.05, min(1.0, ratio))

    def forward(self, x, mask=None):
        b, n, _ = x.shape
        x_sub = self.to_subspace(x)
        qkv = self.qkv(x_sub).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        k_sparse = max(1, int(n * self.top_k_ratio))
        if k_sparse < n:
            top_k_values, top_k_indices = torch.topk(dots, k_sparse, dim=-1)
            dots_sparse = torch.full_like(dots, float('-inf'))
            dots_sparse.scatter_(-1, top_k_indices, top_k_values)
            dots = dots_sparse
        if mask is not None:
            mask = F.pad(mask.flatten(1), (1, 0), value=True)
            mask = mask[:, None, :] * mask[:, :, None]
            dots.masked_fill_(~mask, float('-inf'))
        attn = dots.softmax(dim=-1)
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class CrossAttention(nn.Module):
    def __init__(self, q_dim, kv_dim, heads=8):
        super().__init__()
        self.heads = heads
        self.scale = (q_dim // heads) ** -0.5
        self.to_q = nn.Linear(q_dim, q_dim, bias=False)
        self.to_kv = nn.Linear(kv_dim, q_dim * 2, bias=False)
        self.to_out = nn.Linear(q_dim, q_dim)

    def forward(self, q, kv, mask=None):
        b, _, _ = q.shape
        h = self.heads
        queries = self.to_q(q)
        queries = rearrange(queries, 'b n (h d) -> b h n d', h=h)
        k, v = self.to_kv(kv).chunk(2, dim=-1)
        k = rearrange(k, 'b n (h d) -> b h n d', h=h)
        v = rearrange(v, 'b n (h d) -> b h n d', h=h)
        dots = torch.einsum('bhid,bhjd->bhij', queries, k) * self.scale
        if mask is not None:
            dots.masked_fill_(~mask, float('-inf'))
        attn = dots.softmax(dim=-1)
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class TargetPrototypeUpdater(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.cross_attn = CrossAttention(q_dim=dim, kv_dim=dim, heads=heads)
        self.target_proj = nn.Linear(dim, dim)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.norm = nn.LayerNorm(dim)

    def forward(self, prototype, patch_features, target_proto=None):
        attn_feature = self.cross_attn(prototype, patch_features)
        if target_proto is not None:
            if target_proto.dim() == 2:
                target_proto = target_proto.unsqueeze(1)
            target_feature = self.target_proj(target_proto)
            prototype = prototype + self.alpha * attn_feature + self.beta * target_feature
        else:
            prototype = prototype + attn_feature
        prototype = self.norm(prototype)
        return prototype


class DynamicFusion(nn.Module):
    def __init__(self, dim, num_inputs=2):
        super().__init__()
        self.num_inputs = num_inputs
        self.weight_net = nn.Sequential(
            nn.Linear(dim * num_inputs, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, num_inputs),
            nn.Softmax(dim=-1)
        )
        self.feature_norms = nn.ModuleList([
            nn.LayerNorm(dim) for _ in range(num_inputs)
        ])

    def forward(self, *features):
        assert len(features) == self.num_inputs
        B, N, dim = features[0].shape
        normalized_features = [norm(feat) for norm, feat in zip(self.feature_norms, features)]
        concat_features = torch.cat(normalized_features, dim=-1)
        global_context = concat_features.mean(dim=1)
        weights = self.weight_net(global_context)
        weights = weights.unsqueeze(1).unsqueeze(-1)
        stacked_features = torch.stack(normalized_features, dim=2)
        fused = (stacked_features * weights).sum(dim=2)
        return fused


class GatedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, residual):
        gate = self.gate(x)
        x_gated = x * gate
        out = x_gated + residual
        return out


class MultiScaleTransformerStage(nn.Module):
    def __init__(self, dim, depth, heads, mlp_dim, dropout, use_sparse_attn=True,
                 subspace_dim_ratio=0.5, top_k_ratio=0.5):
        super().__init__()
        self.layers = nn.ModuleList([])

        for _ in range(depth):
            if use_sparse_attn:
                attn = SparseSubspaceAttention(
                    dim, heads=heads,
                    subspace_dim_ratio=subspace_dim_ratio,
                    top_k_ratio=top_k_ratio
                )
            else:
                attn = Attention(dim, heads=heads)

            self.layers.append(nn.ModuleList([
                Residual(PreNorm(dim, attn)),
                Residual(PreNorm(dim, ConvolutionalGLU_1d(dim)))
            ]))

    def forward(self, x, mask=None):
        for attn, ff in self.layers:
            x = attn(x, mask=mask)
            x = ff(x)
        return x

class CLSGAPDynamicFusion(nn.Module):
    """
    cls + GAP(patches) 的融合，零初始化 + 门控：
        fused = LayerNorm( cls + gate * proj(GAP(patches)) )
    - proj 最后一层 zero-init → 训练初期 fused ≡ cls，严格退化到原版
    - gate = sigmoid(MLP([cls, gap]))，逐维控制 gap 贡献强度
    输出 shape: (B, 1, dim)，可直接作为 final cls token。
    """
    def __init__(self, dim):
        super().__init__()
        # 残差投影（零初始化）
        self.proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.proj[1].weight)
        nn.init.zeros_(self.proj[1].bias)

        # 门控：输入 [cls, gap]，逐维 sigmoid 权重
        self.gate_net = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, cls, patches):
        # cls: (B, 1, dim); patches: (B, N, dim)
        gap = patches.mean(dim=1, keepdim=True)                    # (B, 1, dim)
        gate = self.gate_net(torch.cat([cls, gap], dim=-1))        # (B, 1, dim)
        fused = cls + gate * self.proj(gap)                        # 初期 ≡ cls
        return self.norm(fused)


class CLSGAPResidual(nn.Module):
    """
    GAP 残差融合：
        fused = LayerNorm( cls + proj(GAP(patches)) )
    proj 权重初始化为 0 → 训练初期 fused ≡ cls，严格退化为原版。
    """

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )
        # ★ 关键：Linear 权重/bias 初始化为 0，让 proj(gap)=0
        nn.init.zeros_(self.proj[1].weight)
        nn.init.zeros_(self.proj[1].bias)
        self.norm = nn.LayerNorm(dim)

    def forward(self, cls, gap):
        # cls: (B,1,dim), gap: (B,1,dim)
        return self.norm(cls + self.proj(gap))  # (B,1,dim)


# (B, 1, dim)
class MultiScaleTransformer(nn.Module):
    def __init__(self, dim, depths=[2, 2, 4], heads=[4, 8, 16], mlp_dim=2048,
                 dropout=0.1, num_scales=3, use_sparse_attn=True,
                 subspace_dim_ratio=0.5, top_k_ratio=0.5):
        super().__init__()
        self.num_scales = num_scales

        if len(depths) < num_scales:
            depths = depths + [depths[-1]] * (num_scales - len(depths))
        if len(heads) < num_scales:
            heads = heads + [heads[-1]] * (num_scales - len(heads))

        self.encoder_dims = [dim * (2 ** i) for i in range(num_scales)]

        self.prototype_updaters = nn.ModuleList()
        for i in range(num_scales):
            updater = TargetPrototypeUpdater(
                dim=self.encoder_dims[i],
                heads=heads[i]
            )
            self.prototype_updaters.append(updater)

        self.encoder_stages = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()

        for i in range(num_scales):
            stage = MultiScaleTransformerStage(
                dim=self.encoder_dims[i],
                depth=depths[i],
                heads=heads[i],
                mlp_dim=mlp_dim,
                dropout=dropout,
                use_sparse_attn=use_sparse_attn,
                subspace_dim_ratio=subspace_dim_ratio,
                top_k_ratio=top_k_ratio
            )
            self.encoder_stages.append(stage)

            if i < num_scales - 1:
                downsample = OverlappingPatchMerging(
                    dim=self.encoder_dims[i],
                    out_dim=self.encoder_dims[i + 1]
                )
                self.downsample_layers.append(downsample)

        self.prototype_projections = nn.ModuleList()
        for i in range(num_scales - 1):
            proj = nn.Linear(self.encoder_dims[i], self.encoder_dims[i + 1])
            self.prototype_projections.append(proj)

        self.decoder_stages = nn.ModuleList()
        self.upsample_layers = nn.ModuleList()
        self.fusion_layers = nn.ModuleList()
        self.cross_scale_attns = nn.ModuleList()
        self.dynamic_fusions = nn.ModuleList()

        for i in range(num_scales - 1, 0, -1):
            upsample = OverlappingPatchExpanding(
                dim=self.encoder_dims[i],
                out_dim=self.encoder_dims[i - 1]
            )
            self.upsample_layers.append(upsample)

            cross_attn = CrossAttention(
                q_dim=self.encoder_dims[i - 1],
                kv_dim=self.encoder_dims[i - 1],
                heads=heads[i - 1]
            )
            self.cross_scale_attns.append(cross_attn)

            dynamic_fusion = DynamicFusion(
                dim=self.encoder_dims[i - 1],
                num_inputs=2
            )
            self.dynamic_fusions.append(dynamic_fusion)

            fusion = nn.Sequential(
                nn.LayerNorm(self.encoder_dims[i - 1]),
                nn.Linear(self.encoder_dims[i - 1], self.encoder_dims[i - 1])
            )
            self.fusion_layers.append(fusion)

            decoder_stage = MultiScaleTransformerStage(
                dim=self.encoder_dims[i - 1],
                depth=depths[i - 1],
                heads=heads[i - 1],
                mlp_dim=mlp_dim,
                dropout=dropout,
                use_sparse_attn=use_sparse_attn,
                subspace_dim_ratio=subspace_dim_ratio,
                top_k_ratio=top_k_ratio
            )
            self.decoder_stages.append(decoder_stage)

        final_prototype_dim = self.encoder_dims[-1]
        if final_prototype_dim != dim:
            self.prototype_back_proj = nn.Linear(final_prototype_dim, dim)
        else:
            self.prototype_back_proj = nn.Identity()

        self.prototype_guide = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.Tanh()
        )
        # ★ 最终 cls 与 patches 的动态融合（替换原来的 cat）
        self.final_cls_fusion = CLSGAPDynamicFusion(dim)
        self.norm = nn.LayerNorm(dim)
        self.cls_gap_residual = CLSGAPResidual(dim)
    def forward(self, x, mask=None, target_proto=None):
        prototype = x[:, :1, :]
        patches = x[:, 1:, :]
        initial_patches = patches.clone()
        encoder_patch_features = []
        encoder_prototypes = []

        for i in range(self.num_scales):
            patches = self.encoder_stages[i](patches, mask)
            encoder_patch_features.append(patches)
            prototype = self.prototype_updaters[i](prototype, patches, target_proto=prototype)
            encoder_prototypes.append(prototype)
            if i < self.num_scales - 1:
                patches = self.downsample_layers[i](patches)
                prototype = self.prototype_projections[i](prototype)

        patches = encoder_patch_features[-1]

        for i in range(self.num_scales - 1):
            decoder_idx = i
            encoder_idx = self.num_scales - 2 - i
            patches = self.upsample_layers[decoder_idx](patches)
            skip_features = encoder_patch_features[encoder_idx]
            if patches.size(1) != skip_features.size(1):
                patches = patches.transpose(1, 2)
                patches = F.interpolate(patches, size=skip_features.size(1), mode='linear', align_corners=False)
                patches = patches.transpose(1, 2)
            proto_curr = encoder_prototypes[encoder_idx]
            proto_expanded = proto_curr.expand(-1, patches.size(1), -1)
            patches = patches + proto_expanded
            cross_attended = self.cross_scale_attns[decoder_idx](patches, skip_features)
            patches = self.dynamic_fusions[decoder_idx](cross_attended, skip_features)
            patches = self.fusion_layers[decoder_idx](patches)
            patches = self.decoder_stages[decoder_idx](patches, mask)

        if patches.size(1) != initial_patches.size(1):
            patches = patches.transpose(1, 2)
            patches = F.interpolate(patches, size=initial_patches.size(1), mode='linear', align_corners=False)
            patches = patches.transpose(1, 2)

        prototype = self.prototype_back_proj(prototype)
        prototype_guide = self.prototype_guide(prototype)
        prototype_expanded = prototype_guide.expand(-1, patches.size(1), -1)
        patches = patches + prototype_expanded
        patches = patches + initial_patches
        patches = self.norm(patches)

        # GAP + 动态融合（路线2核心）
        v_gap = patches.mean(dim=1, keepdim=True)  # (B,1,dim)
        fused = self.cls_gap_residual(prototype, v_gap)
        output = torch.cat([fused, patches], dim=1)
        return output


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, mlp_dim, dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Residual(PreNorm(dim, Attention(dim, heads=heads))),
                Residual(PreNorm(dim, ConvolutionalGLU_1d(dim)))
            ]))

    def forward(self, x, mask=None):
        for attn, ff in self.layers:
            x = attn(x, mask=mask)
            x = ff(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(in_channels=1, out_channels=9, kernel_size=9, stride=9)

    def forward(self, x):
        x = self.conv(x)
        return x


class ViT(nn.Module):
    def __init__(self, *, patch_size, channel, split_bandlength, dim, depth, heads, mlp_dim, dropout=0.1,
                 emb_dropout=0.1, use_multiscale=True, num_scales=3,
                 use_sparse_attn=True, subspace_dim_ratio=0.5, top_k_ratio=0.5, verbose=True):
        super().__init__()
        num_patches = int(channel / split_bandlength)
        patch_dim = patch_size

        self.patch_size = patch_size
        self.use_multiscale = use_multiscale

        # ========== 先计算真实的 num_patches，再创建位置编码 ==========
        overlap_ratio = 0.80
        stride = max(1, int(split_bandlength * (1 - overlap_ratio)))

        num_patches = (channel - split_bandlength) // stride + 1
        num_patches = max(1, num_patches)

        print(f"[ViT] channel={channel}, split_bandlength={split_bandlength}, "
              f"stride={stride}, num_patches={num_patches}")

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))

        self.patch_to_embedding = nn.Conv1d(
            in_channels=patch_dim,
            out_channels=dim,
            kernel_size=split_bandlength,
            stride=stride
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        # =============================================================

        if use_multiscale:
            if isinstance(depth, int):
                depths = [depth] * num_scales
            else:
                depths = depth

            if isinstance(heads, int):
                heads_list = [heads] * num_scales
            else:
                heads_list = heads

            self.transformer = MultiScaleTransformer(
                dim=dim,
                depths=depths,
                heads=heads_list,
                mlp_dim=mlp_dim,
                dropout=dropout,
                num_scales=num_scales,
                use_sparse_attn=use_sparse_attn,
                subspace_dim_ratio=subspace_dim_ratio,
                top_k_ratio=top_k_ratio
            )

            if verbose:
                print(f"[ViT] Using Multi-scale Transformer:")
                print(f"  - Number of scales: {num_scales}")
                print(f"  - Depths per scale: {depths}")
                print(f"  - Heads per scale: {heads_list}")
                print(f"  - Sparse attention: {use_sparse_attn}")
                if use_sparse_attn:
                    print(f"  - Subspace ratio: {subspace_dim_ratio}")
                    print(f"  - Top-k ratio: {top_k_ratio}")
        else:
            self.transformer = Transformer(dim, depth, heads, mlp_dim, dropout)
            if verbose:
                print(f"[ViT] Using Single-scale Transformer (original):")
                print(f"  - Depth: {depth}")
                print(f"  - Heads: {heads}")

        self.dropout = nn.Dropout(emb_dropout)
        self.to_cls_token = nn.Identity()

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, img, mask=None):
        img = img.unsqueeze(1)
        x = self.patch_to_embedding(img)
        x = x.transpose(1, 2)
        b, n, _ = x.shape
        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)
        x = self.transformer(x, mask)
        x = self.to_cls_token(x[:, 0])
        return x


class TripletNet(nn.Module):
    def __init__(self, embed_net):
        super(TripletNet, self).__init__()
        self.embed_net = embed_net

    def forward(self, a, p, n):
        embedded_a = self.embed_net(a)
        embedded_p = self.embed_net(p)
        embedded_n = self.embed_net(n)
        return embedded_a, embedded_p, embedded_n

    def feature_extract(self, x):
        return self.embed_net(x)

