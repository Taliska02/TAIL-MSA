"""
here is the mian backbone for DLF
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...subNets import BertTextEncoder
from ...subNets.transformers_encoder.transformer import TransformerEncoder


def _molan_block_factor(n):
    """TAIL：式(2)（MoLAN, arXiv 2508.09145）——在 n 的因子中取最接近 sqrt(n) 的作为块大小
    （均衡划分：块过大会残留噪声，过小会丢语义）。仅 molan 变体使用。"""
    root = float(n) ** 0.5
    f_best, d_best = 1, abs(1.0 - root)
    for f in range(2, n + 1):
        if n % f == 0 and abs(f - root) < d_best:
            f_best, d_best = f, abs(f - root)
    return f_best


class _ProphetHead(nn.Module):
    """TAIL：TAME（arXiv 2610.27571）式(7)(8) 的 Prophet Head——
    残差 MLP（Post-LN）特征提取 + µ（情感均值）/s（log-variance）双线性头。
    s 头按论文初始化（w_s~N(0,0.01), b_s=0 → σ²≈e^0=1），GNLL 由 trainer 计算。"""
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)
        self.ln = nn.LayerNorm(d)
        self.head_mu = nn.Linear(d, 1)
        self.head_s = nn.Linear(d, 1)
        nn.init.normal_(self.head_s.weight, std=0.01)
        nn.init.zeros_(self.head_s.bias)

    def forward(self, h):
        f = self.ln(self.fc2(F.gelu(F.dropout(self.fc1(h), p=0.1, training=self.training))) + h)
        return self.head_mu(f), self.head_s(f)


class DLF(nn.Module):
    def __init__(self, args):
        super(DLF, self).__init__()
        if args.use_bert:
            self.text_model = BertTextEncoder(use_finetune=args.use_finetune, transformers=args.transformers,
                                              pretrained=args.pretrained)
        self.use_bert = args.use_bert
        dst_feature_dims, nheads = args.dst_feature_dim_nheads
        if args.dataset_name == 'mosi':
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 375
        if args.dataset_name == 'mosei':
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 500
        if args.dataset_name in ('simsv2', 'sims'):
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 375
        self.orig_d_l, self.orig_d_a, self.orig_d_v = args.feature_dims
        self.d_l = self.d_a = self.d_v = dst_feature_dims
        self.num_heads = nheads     
        self.layers = args.nlevels 
        self.attn_dropout = args.attn_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.relu_dropout = args.relu_dropout
        self.embed_dropout = args.embed_dropout
        self.res_dropout = args.res_dropout
        self.output_dropout = args.output_dropout
        self.text_dropout = args.text_dropout
        self.attn_mask = args.attn_mask
        combined_dim_low = self.d_a    
        combined_dim_high = self.d_a 
        combined_dim = (self.d_l + self.d_a + self.d_v ) + self.d_l * 3  
        
        output_dim = 1

        # 1. Temporal convolutional layers for initial feature
        self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l, kernel_size=args.conv1d_kernel_size_l, padding=0, bias=False)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=args.conv1d_kernel_size_a, padding=0, bias=False)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=args.conv1d_kernel_size_v, padding=0, bias=False)

        # 2. Modality-specific encoder
        self.encoder_s_l = self.get_network(self_type='l', layers = self.layers)       
        self.encoder_s_v = self.get_network(self_type='v', layers = self.layers)
        self.encoder_s_a = self.get_network(self_type='a', layers = self.layers)

        #   Modality-shared encoder 
        self.encoder_c = self.get_network(self_type='l', layers = self.layers)        
        

        # 3. Decoder for reconstruct three modalities
        self.decoder_l = nn.Conv1d(self.d_l * 2, self.d_l, kernel_size=1, padding=0, bias=False)     
        self.decoder_v = nn.Conv1d(self.d_v * 2, self.d_v, kernel_size=1, padding=0, bias=False)
        self.decoder_a = nn.Conv1d(self.d_a * 2, self.d_a, kernel_size=1, padding=0, bias=False)

        # for calculate cosine sim between s_x
        self.proj_cosine_l = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)     
        self.proj_cosine_v = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.proj_cosine_a = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)

        # for align c_l, c_v, c_a
        self.align_c_l = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)
        self.align_c_v = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.align_c_a = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)

        self.self_attentions_c_l = self.get_network(self_type='l')
        self.self_attentions_c_v = self.get_network(self_type='v')
        self.self_attentions_c_a = self.get_network(self_type='a')

        self.proj1_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.proj2_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.out_layer_c = nn.Linear(self.d_l * 3, output_dim)


        # 4 Multimodal Crossmodal Attentions
        self.trans_l_with_a = self.get_network(self_type='la', layers = self.layers)  
        self.trans_l_with_v = self.get_network(self_type='lv', layers = self.layers) 
        self.trans_a_with_l = self.get_network(self_type='al')
        self.trans_a_with_v = self.get_network(self_type='av')
        self.trans_v_with_l = self.get_network(self_type='vl')
        self.trans_v_with_a = self.get_network(self_type='va')
        self.trans_l_mem = self.get_network(self_type='l_mem', layers=self.layers)
        self.trans_a_mem = self.get_network(self_type='a_mem', layers=3)
        self.trans_v_mem = self.get_network(self_type='v_mem', layers=3)


        # 5. fc layers for shared features
        self.proj1_l_low = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)
        self.proj2_l_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1))
        self.out_layer_l_low = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), output_dim)
        self.proj1_v_low = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.proj2_v_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1))
        self.out_layer_v_low = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), output_dim)
        self.proj1_a_low = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)
        self.proj2_a_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1))
        self.out_layer_a_low = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), output_dim)

        
        # 6. fc layers for specific features
        self.proj1_l_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_l_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_l_high = nn.Linear(combined_dim_high, output_dim)
        self.proj1_v_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_v_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_v_high = nn.Linear(combined_dim_high, output_dim)
        self.proj1_a_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_a_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_a_high = nn.Linear(combined_dim_high, output_dim)
        
        # 7. project for fusion
        self.projector_l = nn.Linear(self.d_l, self.d_l)
        self.projector_v = nn.Linear(self.d_v, self.d_v)
        self.projector_a = nn.Linear(self.d_a, self.d_a)
        self.projector_c = nn.Linear(3 * self.d_l, 3 * self.d_l)
        # TAIL：C7 残差校准头——加法式结构模块，与全部「改变训练动力学」的变体不同族：
        # 主干前向路径不动，仅在最终 logit 上叠加 delta = tanh(g)·MLP(last_hs)。
        # gate 参数初始化为 0（tanh(0)=0）→ 初始 delta≡0，训练起点逐位等价 base；
        # 梯度经 gate 流入（∂delta/∂g = calib_mlp 输出 ≠ 0），先学校门幅值再学修正方向。
        # 多源先例：Flamingo tanh-gating / ControlNet zero-conv 的「零起点附加容量」设计。
        self.calib_on = bool(getattr(args, 'calib_head', False))
        if self.calib_on:
            from torch import nn as _nn
            self.calib_mlp = _nn.Sequential(
                _nn.Linear(combined_dim, 64),
                _nn.ReLU(inplace=True),
                _nn.Dropout(p=args.output_dropout),
                _nn.Linear(64, 1))
            self.calib_gate = _nn.Parameter(torch.zeros(1))
        
        # 8. final project
        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.out_layer = nn.Linear(combined_dim, output_dim)

        # TAIL：MoLAN 块级动态去噪（C2 候选，MoLAN, ACL 2026 Findings, arXiv 2508.09145）。
        # 仅当 args.molan_mode 非空（'raw'|'01'）时构建并启用；base/其余变体路径逐位不变。
        # 缝合点=音/视特有编码器输出 s_v/s_a（式 7 MoLAN(X^t,X^v,X^a)，文本锚定，文本本身不去噪）。
        # 块划分按式(1)(2)：块大小取最接近 sqrt 的因子——视觉二维 (seq,dim)、音频一维 (seq)。
        # 去噪强度按式(4)(5)：块与文本锚的余弦相似度；Φ/Ψ 论文未给出具体形式（附录 D.4 未能获取），
        # 自选：Φ=块展平→可学习线性投影到文本维；Ψ=文本特有表征时间均值池化（恒等，无新参数）。
        # 'raw'=式(5) 原样（σ∈[-1,1]，负相关块翻转符号）；'01'=(1+σ)/2 映射 [0,1]（负相关块衰减到 0）。
        self.molan_mode = str(getattr(args, 'molan_mode', '') or '')
        # TAIL：molan 缝合范围——'all'=源头上编辑（重构/解耦/LFA 全用去噪特征，C2 原设计）；
        # 'lfa'=仅在 LFA/预测路径编辑（重构/解耦几何正则保留原始特征：molanraw 的主档增益
        # 来自 LFA，而 MAE 劣化可能来自编辑污染重构目标——D1' 缝合点重定位变体）
        self.molan_scope = str(getattr(args, 'molan_scope', 'all') or 'all')
        # TAIL：molan 编辑强度 γ（式(5) 的温和化：σ_eff = 1-γ+γ·σ，γ=1 精确还原原式，
        # γ<1 减弱块衰减/翻转幅度——molanraw 全强度主档最高但 MAE 劣化，γ=0.5 为定向补点）
        self.molan_gamma = float(getattr(args, 'molan_gamma', 1.0))
        if self.molan_mode:
            seq_l = self.len_l - args.conv1d_kernel_size_l + 1
            seq_v = self.len_v - args.conv1d_kernel_size_v + 1
            seq_a = self.len_a - args.conv1d_kernel_size_a + 1
            self.molan_kv = _molan_block_factor(seq_v)
            self.molan_jv = _molan_block_factor(self.d_v)
            self.molan_ka = _molan_block_factor(seq_a)
            self.molan_phi_v = nn.Linear(self.molan_kv * self.molan_jv, self.d_v)
            self.molan_phi_a = nn.Linear(self.molan_ka * self.d_a, self.d_a)
            print(f"[TAIL molan] mode={self.molan_mode} v:(k={self.molan_kv},j={self.molan_jv},seq={seq_v}) "
                  f"a:(k={self.molan_ka},seq={seq_a})")

        # TAIL：C3 样本级不确定性门控融合（TAME, arXiv 2610.27571, III-E/III-F，无官方代码自实现）。
        # 仅当 args.unc_mode 非空时构建并启用；base/其余变体路径逐位不变。
        # 缝合点=融合层静态 sigmoid 门：Prophet Head（式 7）从各模态专家表征 hs_proj_*_high 估计
        # 样本级 log-variance s_m → 先验 [-s_l,-s_v,-s_a] softmax（式 10，τ=1.0 论文实现值）成
        # 样本级路由权重 w → 按门' = 门·(1+λ·(3w−1)) 调制三个模态门（均值尺度不变，λ=0 精确关闭）。
        # 共享 c_fusion 门不动（对应 TAME 的 always-on 文本共享专家）。GNLL 辅助损失（式 8/14）在 trainer。
        self.unc_mode = str(getattr(args, 'unc_mode', '') or '')
        if self.unc_mode:
            self.unc_lambda = float(getattr(args, 'unc_lambda', 1.0))
            self.unc_tau = 1.0
            self.prophets = nn.ModuleList([_ProphetHead(self.d_l) for _ in range(3)])  # 顺序 l, v, a
            print(f"[TAIL unc] mode={self.unc_mode} lambda={self.unc_lambda} tau={self.unc_tau}")

    def get_network(self, self_type='l', layers=-1):
        if self_type in ['l', 'al', 'vl']:
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type in ['a', 'la', 'va']:
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type in ['v', 'lv', 'av']:
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v        
        elif self_type == 'l_mem':
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type == 'a_mem':
            embed_dim, attn_dropout = self.d_a, self.attn_dropout
        elif self_type == 'v_mem':
            embed_dim, attn_dropout = self.d_v, self.attn_dropout
        else:
            raise ValueError("Unknown network type")

        return TransformerEncoder(embed_dim=embed_dim,
                                  num_heads=self.num_heads,
                                  layers=max(self.layers, layers),
                                  attn_dropout=attn_dropout,
                                  relu_dropout=self.relu_dropout,
                                  res_dropout=self.res_dropout,
                                  embed_dropout=self.embed_dropout,
                                  attn_mask=self.attn_mask)


    def forward(self, text, audio, video):
        #extraction
        if self.use_bert:
            text = self.text_model(text)
        x_l = F.dropout(text.transpose(1, 2), p=self.text_dropout, training=self.training) 
        x_a = audio.transpose(1, 2)
        x_v = video.transpose(1, 2)
        

        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l) 
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a) 
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)
        
        proj_x_l = proj_x_l.permute(2, 0, 1)   
        proj_x_v = proj_x_v .permute(2, 0, 1)  
        proj_x_a = proj_x_a.permute(2, 0, 1)

        #disentanglement
        s_l = self.encoder_s_l(proj_x_l)    
        s_v = self.encoder_s_v(proj_x_v)
        s_a = self.encoder_s_a(proj_x_a)

        # TAIL：MoLAN 编辑（仅 molan 变体启用）——scope='all' 时特有表征进下游（重构/LFA/头）前
        # 清洗音视噪声；scope='lfa' 时此处不动，编辑延迟到 LFA 段（保留原始重构/解耦目标）
        if self.molan_mode and self.molan_scope != 'lfa':
            s_v = self._molan_edit(s_v, s_l, self.molan_phi_v, k=self.molan_kv, j=self.molan_jv, two_d=True)
            s_a = self._molan_edit(s_a, s_l, self.molan_phi_a, k=self.molan_ka, two_d=False)

        c_l = self.encoder_c(proj_x_l)
        c_v = self.encoder_c(proj_x_v)
        c_a = self.encoder_c(proj_x_a)


        s_l = s_l.permute(1, 2, 0)   
        s_v = s_v.permute(1, 2, 0)
        s_a = s_a.permute(1, 2, 0)

        c_l = c_l.permute(1, 2, 0)
        c_v = c_v.permute(1, 2, 0)
        c_a = c_a.permute(1, 2, 0)
        c_list = [c_l, c_v, c_a]


        c_l_sim = self.align_c_l(c_l.contiguous().view(x_l.size(0), -1))
        c_v_sim = self.align_c_v(c_v.contiguous().view(x_l.size(0), -1))
        c_a_sim = self.align_c_a(c_a.contiguous().view(x_l.size(0), -1))
        
        recon_l = self.decoder_l(torch.cat([s_l, c_list[0]], dim=1))
        recon_v = self.decoder_v(torch.cat([s_v, c_list[1]], dim=1))
        recon_a = self.decoder_a(torch.cat([s_a, c_list[2]], dim=1))

        recon_l = recon_l.permute(2, 0, 1)  
        recon_v = recon_v.permute(2, 0, 1)   
        recon_a = recon_a.permute(2, 0, 1)

        s_l_r = self.encoder_s_l(recon_l).permute(1, 2, 0)                                                                                             
        s_v_r = self.encoder_s_v(recon_v).permute(1, 2, 0)
        s_a_r = self.encoder_s_a(recon_a).permute(1, 2, 0)
        
        s_l = s_l.permute(2, 0, 1)  
        s_v = s_v.permute(2, 0, 1)   
        s_a = s_a.permute(2, 0, 1)

        c_l = c_l.permute(2, 0, 1)
        c_v = c_v.permute(2, 0, 1)
        c_a = c_a.permute(2, 0, 1)

        # TAIL：MoLAN 编辑（scope='lfa' 变体）——重构/解耦路径已用原始特征走完，
        # 此处仅对进入 LFA/预测路径的音视特有表征做去噪（文本锚 s_l 不动）
        if self.molan_mode and self.molan_scope == 'lfa':
            s_v = self._molan_edit(s_v, s_l, self.molan_phi_v, k=self.molan_kv, j=self.molan_jv, two_d=True)
            s_a = self._molan_edit(s_a, s_l, self.molan_phi_a, k=self.molan_ka, two_d=False)

       #enhancement
        hs_l_low = c_l.transpose(0, 1).contiguous().view(x_l.size(0), -1)  
        repr_l_low = self.proj1_l_low(hs_l_low)                            
        hs_proj_l_low = self.proj2_l_low(
            F.dropout(F.relu(repr_l_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_l_low += hs_l_low         
        logits_l_low = self.out_layer_l_low(hs_proj_l_low)

        hs_v_low = c_v.transpose(0, 1).contiguous().view(x_v.size(0), -1)
        repr_v_low = self.proj1_v_low(hs_v_low)
        hs_proj_v_low = self.proj2_v_low(
            F.dropout(F.relu(repr_v_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_v_low += hs_v_low
        logits_v_low = self.out_layer_v_low(hs_proj_v_low)

        hs_a_low = c_a.transpose(0, 1).contiguous().view(x_a.size(0), -1)
        repr_a_low = self.proj1_a_low(hs_a_low)
        hs_proj_a_low = self.proj2_a_low(
            F.dropout(F.relu(repr_a_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_a_low += hs_a_low
        logits_a_low = self.out_layer_a_low(hs_proj_a_low)

        
        c_l_att = self.self_attentions_c_l(c_l)  
        if type(c_l_att) == tuple:
            c_l_att = c_l_att[0]
        c_l_att = c_l_att[-1]

        c_v_att = self.self_attentions_c_v(c_v)
        if type(c_v_att) == tuple:
            c_v_att = c_v_att[0]
        c_v_att = c_v_att[-1]

        c_a_att = self.self_attentions_c_a(c_a)
        if type(c_a_att) == tuple:
            c_a_att = c_a_att[0]
        c_a_att = c_a_att[-1]

        c_fusion = torch.cat([c_l_att, c_v_att, c_a_att], dim=1)   

        c_proj = self.proj2_c(
            F.dropout(F.relu(self.proj1_c(c_fusion), inplace=True), p=self.output_dropout,
                      training=self.training))
        c_proj += c_fusion                       
        logits_c = self.out_layer_c(c_proj)     
        
        # LFA
        # L --> L                
        h_ls = s_l                     
        h_ls = self.trans_l_mem(h_ls)  
        if type(h_ls) == tuple:
            h_ls = h_ls[0]
        last_h_l = last_hs = h_ls[-1]  

        # A --> L
        h_l_with_as = self.trans_l_with_a(s_l, s_a, s_a) 
        h_as = h_l_with_as
        h_as = self.trans_a_mem(h_as)
        if type(h_as) == tuple:
            h_as = h_as[0]
        last_h_a = last_hs = h_as[-1]  

        # V --> L
        h_l_with_vs = self.trans_l_with_v(s_l, s_v, s_v)  
        h_vs = h_l_with_vs
        h_vs = self.trans_v_mem(h_vs)
        if type(h_vs) == tuple:
            h_vs = h_vs[0]
        last_h_v = last_hs = h_vs[-1]  


        hs_proj_l_high = self.proj2_l_high(
            F.dropout(F.relu(self.proj1_l_high(last_h_l), inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_l_high += last_h_l
        logits_l_high = self.out_layer_l_high(hs_proj_l_high)

        hs_proj_v_high = self.proj2_v_high(
            F.dropout(F.relu(self.proj1_v_high(last_h_v), inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_v_high += last_h_v
        logits_v_high = self.out_layer_v_high(hs_proj_v_high)

        hs_proj_a_high = self.proj2_a_high(
            F.dropout(F.relu(self.proj1_a_high(last_h_a), inplace=True), p=self.output_dropout,
                      training=self.training))
        hs_proj_a_high += last_h_a
        logits_a_high = self.out_layer_a_high(hs_proj_a_high)
        
        #fusion
        last_h_l = torch.sigmoid(self.projector_l(hs_proj_l_high))   
        last_h_v = torch.sigmoid(self.projector_v(hs_proj_v_high))
        last_h_a = torch.sigmoid(self.projector_a(hs_proj_a_high))

        # TAIL：C3 不确定性门控（仅 unc 变体启用）——Prophet Heads 估计样本级 log-variance，
        # 先验 softmax 成路由权重后调制三个模态门；共享 c_fusion 门保持不动
        if self.unc_mode:
            mu_all, s_all = None, None
            for m_idx, h_m in enumerate([hs_proj_l_high, hs_proj_v_high, hs_proj_a_high]):
                mu_m, s_m = self.prophets[m_idx](h_m)
                mu_all = mu_m if mu_all is None else torch.cat([mu_all, mu_m], dim=1)
                s_all = s_m if s_all is None else torch.cat([s_all, s_m], dim=1)
            w = torch.softmax(-s_all / self.unc_tau, dim=1)              # [bs,3]，式(10) 先验
            gates = torch.cat([last_h_l, last_h_v, last_h_a], dim=1)     # [bs,3d]
            scale = 1.0 + self.unc_lambda * (3.0 * w - 1.0)              # [bs,3]，均值尺度不变
            gates = gates * scale.repeat_interleave(self.d_l, dim=1)     # 每模态块同乘自己的缩放
            last_h_l = gates[:, :self.d_l]
            last_h_v = gates[:, self.d_l:2 * self.d_l]
            last_h_a = gates[:, 2 * self.d_l:]

        c_fusion = torch.sigmoid(self.projector_c(c_fusion))
        
        last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)   

        #prediction
        last_hs_proj = self.proj2(
            F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
        last_hs_proj += last_hs                          

        output = self.out_layer(last_hs_proj)

        # TAIL：C7 残差校准（zero-start 加法模块，calib_head=False 时逐位不变）
        if self.calib_on:
            output = output + torch.tanh(self.calib_gate) * self.calib_mlp(last_hs)

        res = {
            'origin_l': proj_x_l,
            'origin_v': proj_x_v,
            'origin_a': proj_x_a,
            's_l': s_l,        
            's_v': s_v,
            's_a': s_a,
            'c_l': c_l,
            'c_v': c_v,
            'c_a': c_a,
            's_l_r': s_l_r,
            's_v_r': s_v_r,
            's_a_r': s_a_r,
            'recon_l': recon_l,
            'recon_v': recon_v,
            'recon_a': recon_a,
            'c_l_sim': c_l_sim,
            'c_v_sim': c_v_sim,
            'c_a_sim': c_a_sim,
            'logits_l_hetero': logits_l_high,           
            'logits_v_hetero': logits_v_high, 
            'logits_a_hetero': logits_a_high,
            'logits_c': logits_c,
            'output_logit': output,
            # TAIL：暴露最终融合特征（门控 concat 共享+3特有），供 fds 变体做特征校准；
            # 共享头特征 c_proj 供 cl 变体做标签对比；
            # 仅新增字典键，base 及全部既有变体路径行为逐位不变
            'feat_final': last_hs,
            'feat_c': c_proj
        }
        if self.unc_mode:
            # TAIL：unc 变体暴露 Prophet Heads 输出（mu [bs,3], log-var s [bs,3]，顺序 l,v,a），
            # 供 trainer 计算 GNLL 辅助损失（TAME 式 8/14）；其余变体不生成
            res['prophet_mu'] = mu_all
            res['prophet_s'] = s_all
        return res

    def _molan_edit(self, x, anchor, phi, k, j=1, two_d=False):
        """TAIL：MoLAN 单模态块级动态去噪（式(1)-(6)）。x/anchor 均为 [S, bs, D]。
        块划分 → 每块与文本锚算余弦强度 σ（式 4）→ B̃=σ·B（式 5，molan_mode 决定 σ 变换）→ 重组（式 6）。
        σ 带梯度（Φ 可学习，特征本身参与），编辑发生在整个前向图内。"""
        bs, S, D = x.size(1), x.size(0), x.size(2)
        xm = x.permute(1, 0, 2)                                      # [bs, S, D]
        t_vec = anchor.mean(dim=0)                                   # [bs, D]，Ψ(X^t) 时间均值池化
        if two_d:
            P, Q = S // k, D // j
            xb = xm.reshape(bs, P, k, Q, j).permute(0, 1, 3, 2, 4).reshape(bs, P * Q, k * j)
        else:
            P = S // k
            xb = xm.reshape(bs, P, k * D)
        phi_b = phi(xb)                                              # [bs, P*Q, D]，Φ(B)
        sigma = torch.cosine_similarity(phi_b, t_vec.unsqueeze(1), dim=2)   # [bs, P*Q]，式(4)
        if self.molan_mode == '01':
            sigma = (sigma + 1.0) * 0.5                              # 映射 [0,1]：负相关块衰减不翻转
        if self.molan_gamma != 1.0:
            sigma = 1.0 - self.molan_gamma + self.molan_gamma * sigma  # 温和化：γ=1 精确还原式(5)
        xb_tilde = xb * sigma.unsqueeze(-1)                          # 式(5)
        if two_d:
            xd = xb_tilde.reshape(bs, P, Q, k, j).permute(0, 1, 3, 2, 4).reshape(bs, S, D)
        else:
            xd = xb_tilde.reshape(bs, S, D)
        return xd.permute(1, 0, 2)                                   # 式(6)，回 [S, bs, D]
