import math
import json
import os
import torch
import torch.nn.functional as F
from torch.nn import Module, Embedding, Linear, ModuleList, Dropout, LSTMCell

from config import DEVICE


class CognitiveRNNCell(Module):
    def __init__(self, input_size, hidden_size):
        super(CognitiveRNNCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.linear_forget = Linear(hidden_size + input_size + 1, hidden_size)
        self.linear_learn = Linear(hidden_size + input_size + 1, hidden_size)
        self.linear_candidate = Linear(hidden_size + input_size, hidden_size)

    def forward(self, input_data, h_prev, interval_time, response_time):
        # 输入: [Hidden, Input, Interval/ResponseTime]，用于建模遗忘与学习
        # interval_time: 距离上次学习的时间间隔（归一化）
        # response_time: 本次作答耗时（归一化）
        combined_forget = torch.cat((h_prev, input_data, interval_time), dim=1)
        combined_learn = torch.cat((h_prev, input_data, response_time), dim=1)
        combined_candidate = torch.cat((h_prev, input_data), dim=1)

        # 保留门：间隔越大，遗忘越强
        r_t = torch.sigmoid(self.linear_forget(combined_forget))
        # 学习门：响应时间影响本次学习增量
        l_t = torch.sigmoid(self.linear_learn(combined_learn))
        c_t = torch.tanh(self.linear_candidate(combined_candidate))
        # 状态更新：保留旧知 + 学习新知，再做稳定化
        h_new = torch.tanh(r_t * h_prev + l_t * c_t)
        return h_new, h_new


class FA_GIKT(Module):
    def __init__(
        self,
        num_question,
        num_skill,
        q_neighbors,
        s_neighbors,
        qs_table,
        agg_hops=3,
        emb_dim=100,
        dropout_linear=0.2,
        dropout_gnn=0.3,
        drop_edge_rate=0.0,
        feature_noise_scale=0.0,
        hard_recap=False,
        rank_k=20,
        state_model="cognitive",
        use_pid=True,
        pid_mode="domain",
        pid_ema_alpha=0.1,
        pid_lambda=0.5,
        pid_init_i=0.5,
        pid_init_d=0.1,
        guessing_prob_init=0.05,
        slipping_prob_init=0.02,
        use_4pl_irt=True,
        skill_domain_map=None,
    ):
        super(FA_GIKT, self).__init__()
        self.model_name = "fa_gikt"
        self.num_question = num_question
        self.num_skill = num_skill
        self.agg_hops = agg_hops
        self.qs_table = qs_table
        self.emb_dim = emb_dim
        self.dropout_linear_val = dropout_linear
        self.dropout_gnn_val = dropout_gnn
        self.drop_edge_rate = drop_edge_rate
        self.feature_noise_scale = feature_noise_scale
        # 硬回顾开关（当前配置固定为 True）
        self.hard_recap = hard_recap
        self.rank_k = rank_k
        
        self.state_model = state_model
        if self.state_model not in ["cognitive", "lstm"]:
            raise ValueError("state_model must be 'cognitive' or 'lstm'")

        self.use_4pl_irt = use_4pl_irt
        self.use_pid = use_pid
        
        self.pid_mode = pid_mode
        if self.pid_mode not in ["global", "domain"]:
            raise ValueError("pid_mode must be 'global' or 'domain'")
        
        self.pre_train = False

        self.register_buffer("q_neighbors_t", torch.as_tensor(q_neighbors, dtype=torch.long, device=DEVICE))
        self.register_buffer("s_neighbors_t", torch.as_tensor(s_neighbors, dtype=torch.long, device=DEVICE))
        self.q_neighbor_size = self.q_neighbors_t.shape[1]
        self.s_neighbor_size = self.s_neighbors_t.shape[1]

        self.emb_table_question = Embedding(num_question, emb_dim)
        self.emb_table_skill = Embedding(num_skill, emb_dim)
        self.emb_table_response = Embedding(2, emb_dim)

        if self.state_model == "cognitive":
            self.cognitive_cell = CognitiveRNNCell(input_size=emb_dim, hidden_size=emb_dim)
        else:
            self.lstm_cell = LSTMCell(input_size=emb_dim, hidden_size=emb_dim)

        self.input_trans_layer = Linear(emb_dim * 2, emb_dim)
        # 特征变换层：与原始实现对齐，用于增强特征空间
        self.feature_transform_layer = Linear(emb_dim, emb_dim)

        self.mlps4agg = ModuleList(Linear(emb_dim, emb_dim) for _ in range(agg_hops))
        self.MLP_AGG_last = Linear(emb_dim, emb_dim)
        self.dropout_lstm = Dropout(self.dropout_linear_val)
        self.dropout_gnn = Dropout(self.dropout_gnn_val)
        self.MLP_query = Linear(emb_dim, emb_dim)
        self.MLP_key = Linear(emb_dim, emb_dim)
        self.MLP_W = Linear(2 * emb_dim, 1)

        if self.use_4pl_irt:
            # 4PL IRT: 难度、区分度、猜测率、失误率
            self.difficulty_bias = Embedding(num_question, 1)
            self.skill_difficulty_bias = Embedding(num_skill, 1)
            self.discrimination_bias = Embedding(num_question, 1)
            self.guessing_bias = Embedding(num_question, 1)
            self.slipping_bias = Embedding(num_question, 1)

        if self.use_pid:
            # PID 控制器：用于能力值的积分/微分调节
            self.ema_alpha = pid_ema_alpha
            self.pid_lambda = pid_lambda
            if self.pid_mode == "domain":
                if skill_domain_map is None:
                    self.pid_mode = "global"
                else:
                    # Domain 模式：为每个领域学习独立 PID 权重
                    num_domains = int(max(skill_domain_map) + 1)
                    self.pid_num_domains = max(1, num_domains)
                    self.w_pid_i = torch.nn.Parameter(torch.full((self.pid_num_domains,), pid_init_i))
                    self.w_pid_d = torch.nn.Parameter(torch.full((self.pid_num_domains,), pid_init_d))

                    s2d_tensor = torch.tensor(skill_domain_map, device=DEVICE, dtype=torch.long)
                    s_domain_one_hot = F.one_hot(s2d_tensor.long(), num_classes=self.pid_num_domains).float()
                    # Q-D 关联矩阵：用于按题目选择领域权重
                    q_domain_counts = torch.matmul(self.qs_table.float(), s_domain_one_hot)
                    q_domain_mask = (q_domain_counts > 0).float()
                    self.register_buffer("q_domain_mask_buffer", q_domain_mask)
            if self.pid_mode == "global":
                self.pid_num_domains = 1
                self.w_pid_i = torch.nn.Parameter(torch.tensor(pid_init_i))
                self.w_pid_d = torch.nn.Parameter(torch.tensor(pid_init_d))

        self.c_max = 0.50
        self.d_max = 0.20
        # 4PL 初始化偏置，确保初始猜测/失误率可控
        safe_guess_init = min(max(guessing_prob_init, 1e-5), self.c_max - 1e-5)
        safe_slip_init = min(max(slipping_prob_init, 1e-5), self.d_max - 1e-5)
        # 常量偏置用于将初值映射到指定概率
        self.guess_offset = math.log(safe_guess_init / (self.c_max - safe_guess_init))
        self.slip_offset = math.log(safe_slip_init / (self.d_max - safe_slip_init))

        self.reset_parameters()

    def forward(self, question, response, mask, interval_time=None, response_time=None):
        # question: [batch, seq_len] / response: [batch, seq_len]
        batch_size, seq_len = question.shape
        # h2_pre: 初始隐状态
        h2_pre = torch.nn.init.xavier_uniform_(
            torch.zeros(self.emb_dim, device=DEVICE).repeat(batch_size, 1)
        )
        y_hat = torch.zeros(batch_size, seq_len, device=DEVICE)

        if self.use_pid:
            if self.pid_mode == "domain":
                pid_ema = torch.full((batch_size, self.pid_num_domains), 0.5, device=DEVICE)
                pid_diff = torch.zeros((batch_size, self.pid_num_domains), device=DEVICE)
            else:
                pid_ema = torch.full((batch_size,), 0.5, device=DEVICE)
                pid_diff = torch.zeros((batch_size,), device=DEVICE)
        else:
            pid_ema = None
            pid_diff = None

        # 预计算唯一问题的多跳聚合，减少重复开销
        flat_questions = question.view(-1)
        unique_q, inverse_ind = torch.unique(flat_questions, return_inverse=True)

        unique_neighbors_cache = [unique_q]
        cache_curr = unique_q
        for hop in range(self.agg_hops):
            if hop % 2 == 0:
                cache_next = self.q_neighbors_t[cache_curr]
            else:
                cache_next = self.s_neighbors_t[cache_curr]
            unique_neighbors_cache.append(cache_next)
            cache_curr = cache_next

        # 交替取 Q/S 的邻居嵌入（Q-S-Q-...）
        emb_unique_neighbors = []
        for i, nodes in enumerate(unique_neighbors_cache):
            if i % 2 == 0:
                # 问题节点 Embedding
                emb = self.emb_table_question(nodes)
            else:
                # 知识点节点 Embedding
                emb = self.emb_table_skill(nodes)
            if self.training and self.feature_noise_scale > 1e-6:
                emb = emb + torch.randn_like(emb) * self.feature_noise_scale
            emb_unique_neighbors.append(emb)

        agg_unique_q, agg_list_unique = self.aggregate(emb_unique_neighbors)
        precomputed_gnn_features = agg_unique_q[inverse_ind].view(batch_size, seq_len, self.emb_dim)
        precomputed_gnn_skills = agg_list_unique[1][inverse_ind].view(batch_size, seq_len, -1, self.emb_dim)

        # 历史缓存：Key/Value 分离，避免 in-place 影响 autograd
        projected_keys_list = []
        state_history_list = []

        for t in range(seq_len - 1):
            question_t = question[:, t]
            response_t = response[:, t]
            mask_t = torch.eq(mask[:, t], 1)
            emb_response_t = self.emb_table_response(response_t)
            emb_question_t = precomputed_gnn_features[:, t]

            if self.use_pid:
                # PID 积分/微分更新
                if self.pid_mode == "domain":
                    mask_domains = self.q_domain_mask_buffer[question_t]
                    curr_resp_exp = response_t.float().unsqueeze(1)
                    pid_ema_new = self.ema_alpha * curr_resp_exp + (1.0 - self.ema_alpha) * pid_ema
                    valid_update_mask = mask_domains * mask_t.unsqueeze(1).float()
                    pid_ema_updated = valid_update_mask * pid_ema_new + (1.0 - valid_update_mask) * pid_ema
                    pid_diff_new = pid_ema_updated - pid_ema
                    pid_ema = pid_ema_updated
                    pid_diff = pid_diff_new
                else:
                    current_response_float = response_t.float()
                    pid_ema_new = self.ema_alpha * current_response_float + (1.0 - self.ema_alpha) * pid_ema
                    pid_diff_new = pid_ema_new - pid_ema
                    pid_ema = torch.where(mask_t, pid_ema_new, pid_ema)
                    pid_diff = torch.where(mask_t, pid_diff_new, torch.zeros_like(pid_diff))

            # 特征变换后拼接答题结果
            emb_question_trans = torch.relu(self.feature_transform_layer(emb_question_t))
            lstm_input = torch.cat((emb_question_trans, emb_response_t), dim=1)
            recap_feature = self.input_trans_layer(lstm_input)
            lstm_cell_input = recap_feature

            if self.state_model == "cognitive":
                # Classic CognitiveRNNCell（需要时间特征）
                if interval_time is None or response_time is None:
                    raise ValueError("CognitiveRNNCell requires interval_time and response_time")
                curr_interval = interval_time[:, t].unsqueeze(1)
                curr_response = response_time[:, t].unsqueeze(1)
                h_new, _ = self.cognitive_cell(lstm_cell_input, h2_pre, curr_interval, curr_response)
                lstm_output = self.dropout_lstm(h_new) if self.training else h_new
            else:
                # 传统 LSTM（消融）
                lstm_cell_output = self.lstm_cell(lstm_cell_input)[0]
                lstm_output = self.dropout_lstm(lstm_cell_output) if self.training else lstm_cell_output

            q_next = question[:, t + 1]

            # HSEI: 使用目标题目与其技能邻居构造注意力输入
            emb_q_next = precomputed_gnn_features[:, t + 1]
            emb_q_next = torch.relu(self.feature_transform_layer(emb_q_next))
            emb_skills_next_batch = precomputed_gnn_skills[:, t + 1]
            emb_skills_next_batch = torch.relu(self.feature_transform_layer(emb_skills_next_batch))
            qs_concat = torch.cat((emb_q_next.unsqueeze(1), emb_skills_next_batch), dim=1)

            if t == 0:
                y_hat[:, 0] = 0.0
                pid_data = (pid_ema, pid_diff) if self.use_pid else None
                y_hat[:, 1] = self.predict(
                    qs_concat,
                    torch.unsqueeze(lstm_output, dim=1),
                    q_target=q_next,
                    pid_data=pid_data,
                )
                zero_state = torch.zeros(batch_size, self.emb_dim, device=q_next.device)
                projected_keys_list.append(torch.tanh(self.MLP_query(zero_state)))
                state_history_list.append(zero_state)
                continue

            if self.hard_recap:
                # 硬回顾：基于同技能历史题目检索
                history_mask = self.recap_hard(q_next, question[:, 0:t])
                sorted_mask, sorted_indices = torch.sort(history_mask.int(), dim=1, descending=True)
                k_active = sorted_mask.sum(dim=1).max().item()
                curr_state_expanded = lstm_output.unsqueeze(1)

                if k_active == 0:
                    current_history_state = curr_state_expanded
                    cached_keys_tensor = torch.tanh(self.MLP_query(curr_state_expanded))
                    neighbor_source = recap_feature
                else:
                    gather_cols = sorted_indices[:, :k_active]
                    valid_mask = sorted_mask[:, :k_active].unsqueeze(-1)
                    temp_history_tensor = torch.stack(state_history_list, dim=1)
                    gather_indices = gather_cols.unsqueeze(-1).expand(-1, -1, self.emb_dim)
                    selected_history = torch.gather(temp_history_tensor, 1, gather_indices) * valid_mask
                    current_history_state = torch.cat((curr_state_expanded, selected_history), dim=1)

                    if len(projected_keys_list) > 0:
                        temp_keys_buffer = torch.stack(projected_keys_list, dim=1)
                        selected_keys = torch.gather(temp_keys_buffer, 1, gather_indices) * valid_mask
                    else:
                        selected_keys = torch.zeros(batch_size, k_active, self.emb_dim, device=DEVICE)

                    curr_key = torch.tanh(self.MLP_query(curr_state_expanded))
                    cached_keys_tensor = torch.cat((curr_key, selected_keys), dim=1)
                    neighbor_source = recap_feature
            else:
                neighbor_source = recap_feature
                current_state = lstm_output.unsqueeze(dim=1)
                curr_key = torch.tanh(self.MLP_query(current_state))

                if t <= self.rank_k:
                    hist_vals = torch.stack(state_history_list, dim=1)
                    current_history_state = torch.cat((current_state, hist_vals), dim=1)
                    if t == 0:
                        cached_keys_tensor = curr_key
                    else:
                        hist_keys = torch.stack(projected_keys_list, dim=1)
                        cached_keys_tensor = torch.cat((curr_key, hist_keys), dim=1)
                else:
                    Q = self.emb_table_question(q_next).clone().detach().unsqueeze(dim=-1)
                    K = self.emb_table_question(question[:, 0:t]).clone().detach()
                    product_score = torch.bmm(K, Q).squeeze(dim=-1)
                    _, indices = torch.topk(product_score, k=self.rank_k, dim=1)

                    temp_history_tensor = torch.stack(state_history_list, dim=1)
                    idx_expanded_raw = indices.unsqueeze(-1).expand(-1, -1, self.emb_dim)
                    select_history = torch.gather(temp_history_tensor, 1, idx_expanded_raw)
                    current_history_state = torch.cat((current_state, select_history), dim=1)

                    temp_keys_buffer = torch.stack(projected_keys_list, dim=1)
                    idx_expanded = indices.unsqueeze(-1).expand(-1, -1, self.emb_dim)
                    select_keys = torch.gather(temp_keys_buffer, 1, idx_expanded)
                    cached_keys_tensor = torch.cat((curr_key, select_keys), dim=1)

            # 预测下一题：注意力聚合 + PID/4PL 修正
            pid_data = (pid_ema, pid_diff) if self.use_pid else None
            y_hat[:, t + 1] = self.predict(
                qs_concat,
                current_history_state,
                q_target=q_next,
                pid_data=pid_data,
                cached_keys=cached_keys_tensor,
            )

            new_state = neighbor_source
            state_history_list.append(new_state)
            projected_val = torch.tanh(self.MLP_query(new_state))
            projected_keys_list.append(projected_val)
            h2_pre = lstm_output

        return y_hat

    def aggregate(self, emb_node_neighbor):
        # GCN 风格聚合：多跳递归传播
        for i in range(self.agg_hops):
            for j in range(self.agg_hops - i):
                emb_node_neighbor[j] = self.sum_aggregate(emb_node_neighbor[j], emb_node_neighbor[j + 1], j)
        final_res = torch.tanh(self.MLP_AGG_last(emb_node_neighbor[0]))
        return final_res, emb_node_neighbor

    def sum_aggregate(self, emb_self, emb_neighbor, hop):
        # 邻居均值聚合 + 残差
        if self.training and self.drop_edge_rate > 0.0:
            edge_keep_prob = 1.0 - self.drop_edge_rate
            edge_mask = torch.bernoulli(
                torch.full((*emb_neighbor.shape[:-1], 1), edge_keep_prob, device=emb_neighbor.device)
            )
            emb_neighbor_masked = emb_neighbor * edge_mask
            kept_count = edge_mask.sum(dim=-2, keepdim=True).clamp(min=1.0)
            emb_sum_neighbor = emb_neighbor_masked.sum(dim=-2) / kept_count.squeeze(-1)
        else:
            emb_sum_neighbor = torch.mean(emb_neighbor, dim=-2)

        emb_sum = emb_sum_neighbor + emb_self
        mlp_output = self.mlps4agg[hop](emb_sum)
        gnn_output = self.dropout_gnn(mlp_output) if self.training else mlp_output
        return torch.tanh(gnn_output)

    def recap_hard(self, q_next, q_history):
        # 硬回顾：仅选择与当前题目共享技能的历史题目
        batch_size = q_next.shape[0]
        q_next = q_next.reshape(-1)
        skill_related = self.q_neighbors_t[q_next]
        q_related = self.s_neighbors_t[skill_related].reshape(batch_size, -1)

        history_expanded = q_history.unsqueeze(-1)
        related_expanded = q_related.unsqueeze(1)
        matches = history_expanded.eq(related_expanded)
        valid_history = q_history.ne(0)
        match_any = matches.any(dim=-1) & valid_history
        return match_any

    def predict(self, qs_concat, current_history_state, q_target=None, pid_data=None, cached_keys=None):
        # 注意力聚合 + PID/4PL 修正，输出 Logits
        output_g = torch.bmm(qs_concat, torch.transpose(current_history_state, 1, 2))

        if cached_keys is not None:
            K_base = cached_keys
        else:
            K_base = torch.tanh(self.MLP_query(current_history_state))

        Q_base = torch.tanh(self.MLP_key(qs_concat))
        w1 = self.MLP_W.weight[:, :self.emb_dim]
        w2 = self.MLP_W.weight[:, self.emb_dim:]
        b = self.MLP_W.bias

        score_q = F.linear(Q_base, w1)
        score_k = F.linear(K_base, w2)
        tmp = score_q.unsqueeze(2) + score_k.unsqueeze(1) + b
        tmp = torch.squeeze(tmp, dim=-1)
        alpha = torch.softmax(tmp, dim=2)
        p = torch.sum(alpha * output_g, dim=(1, 2))

        if pid_data is not None:
            pid_ema, pid_diff = pid_data
            if self.pid_mode == "domain" and q_target is not None:
                target_mask = self.q_domain_mask_buffer[q_target]
                domain_count = target_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                all_term_i = (pid_ema - 0.5) * self.w_pid_i.unsqueeze(0)
                all_term_d = torch.tanh(self.pid_lambda * pid_diff) * self.w_pid_d.unsqueeze(0)
                pid_bias = (all_term_i * target_mask + all_term_d * target_mask).sum(dim=1) / domain_count.squeeze(-1)
            else:
                term_i = pid_ema - 0.5
                term_d = torch.tanh(self.pid_lambda * pid_diff)
                pid_bias = self.w_pid_i * term_i + self.w_pid_d * term_d
            p = p + pid_bias

        if q_target is not None and self.use_4pl_irt:
            q_diff = torch.squeeze(self.difficulty_bias(q_target), dim=-1)
            related_mask = self.qs_table[q_target].to(torch.float32)
            s_diff_sum = torch.matmul(related_mask, self.skill_difficulty_bias.weight).squeeze(-1)
            s_count = torch.sum(related_mask, dim=1)
            s_diff_avg = s_diff_sum / (s_count + 1e-8)
            difficulty = q_diff + s_diff_avg

            a_q = 0.5 + F.softplus(torch.squeeze(self.discrimination_bias(q_target), dim=-1))
            c_q = self.c_max * torch.sigmoid(torch.squeeze(self.guessing_bias(q_target), dim=-1) + self.guess_offset)
            d_q = self.d_max * torch.sigmoid(torch.squeeze(self.slipping_bias(q_target), dim=-1) + self.slip_offset)

            logits = a_q * (p - difficulty)
            p_base = torch.sigmoid(logits)
            p_final = c_q + (1.0 - c_q - d_q) * p_base
            p_final = torch.clamp(p_final, 1e-7, 1.0 - 1e-7)
            p = torch.log(p_final / (1.0 - p_final))

        return p

    def reset_parameters(self):
        for name, param in self.named_parameters():
            if "weight" in name:
                if len(param.shape) >= 2:
                    torch.nn.init.xavier_uniform_(param)
                else:
                    torch.nn.init.uniform_(param, -0.1, 0.1)
            elif "bias" in name:
                torch.nn.init.zeros_(param)
