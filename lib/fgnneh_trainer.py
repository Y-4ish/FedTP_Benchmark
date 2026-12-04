import time
import copy
import math
import os
import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model.FGNNEH import FGNNEH_Server
from lib.gradient_clipping import enable_p90_gradient_clipping
from lib.load_dataset import _build_compact_edge_index_from_distance, load_road_distances
# ⚠️ 这里补上了上一版不小心漏掉的 evaluate_client_model
from lib.utils import raw_absolute_error_sum
from lib.utils import ExplicitEarlyStopper, EarlyStopSignal, evaluate_client_model
from privacy.protection import l2_norm
from privacy.runtime_protection import (
    protected_arbiter_put, record_he_ttp_downlink, unprotect_he_ttp_payload,
)
from privacy.attack_trace import capture_he_ttp_insider_upper_bound
from lib.wape import sum_abs, wape_percent


def _partial_hypernode_view(hypernode, args):
    """Fixed-prefix leakage for the explicitly labelled partial-view study."""
    ratio = float(os.environ.get("FGNNEH_HYPERNODE_LEAK_RATIO", "1.0"))
    if not 0.0 < ratio <= 1.0:
        raise ValueError("FGNNEH_HYPERNODE_LEAK_RATIO must be in (0, 1].")
    count = max(1, min(hypernode.shape[-1], int(round(hypernode.shape[-1] * ratio))))
    return hypernode[..., :count]


def _quantize_public_prediction(prediction):
    """Fixed public quantizer for the explicitly labelled side-channel study."""
    bits = int(os.environ.get("FGNNEH_QUANT_PRED_BITS", "4"))
    clip = float(os.environ.get("FGNNEH_QUANT_PRED_CLIP", "3.0"))
    if bits < 2 or clip <= 0:
        raise ValueError("FGNNEH_QUANT_PRED_BITS must be >=2 and FGNNEH_QUANT_PRED_CLIP must be >0.")
    levels = float((1 << (bits - 1)) - 1)
    return (prediction.clamp(-clip, clip) * (levels / clip)).round().mul(clip / levels)

def extract_ctx_data(ctx, data_list):
    """FATE 通信列表解包工具"""
    if isinstance(data_list, list):
        if len(data_list) == 1:
            return data_list[0]
        else:
            my_idx = ctx.rank - 1 
            if 0 <= my_idx < len(data_list):
                return data_list[my_idx]
            return data_list[0] 
    return data_list

def _initial_client_hypergraph(args):
    """Connect client regions that share a road edge in the PeMS graph."""
    adjacency = torch.eye(args.num_clients, device=args.device)
    distance_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", args.dataset_name, "distance.csv"
    )
    if not os.path.exists(distance_path):
        print(f"[FGNNEH] Missing {distance_path}; initial hypergraph has no cross-client edges.", flush=True)
        return adjacency
    nodes_per = getattr(args, "nodes_per", None)
    if nodes_per is None and args.dataset_name == "PeMS03" and args.num_clients == 4:
        from data.dividing import PeMS03FLOW_4p_metis
        nodes_per = PeMS03FLOW_4p_metis
    if nodes_per is None:
        # PeMS03/07/08 use the legacy contiguous split, which is normally
        # created only inside get_setting() on the clients.
        node_counts = {"PeMS03": 358, "PeMS04": 307, "PeMSD7": 228, "PeMS08": 170}
        num_nodes = node_counts.get(args.dataset_name)
        if num_nodes is None:
            raise ValueError(f"Unknown node count for {args.dataset_name}")
        quotient, remainder = divmod(num_nodes, args.num_clients)
        sizes = [quotient + (client < remainder) for client in range(args.num_clients)]
        boundaries = np.cumsum([0] + sizes)
        nodes_per = [list(range(int(boundaries[i]), int(boundaries[i + 1])))
                     for i in range(args.num_clients)]
    num_nodes = sum(len(nodes) for nodes in nodes_per)
    distances = load_road_distances(distance_path, args.dataset_name)
    try:
        edges = _build_compact_edge_index_from_distance(distances, num_nodes, args.dataset_name)
    except (ValueError, KeyError) as exc:
        if args.dataset_name == "PeMS03":
            raise
        print(f"[FGNNEH] Cannot map road edges to clients: {exc}; using no cross-client edges.", flush=True)
        return adjacency
    owners = {}
    for client, nodes in enumerate(nodes_per):
        for node in nodes:
            owners[int(node)] = client
    for source, target in edges.T.tolist():
        src_client = owners.get(source)
        dst_client = owners.get(target)
        if src_client is not None and dst_client is not None and src_client != dst_client:
            adjacency[src_client, dst_client] = 0.5
            adjacency[dst_client, src_client] = 0.5
    edge_count = int(torch.count_nonzero(torch.triu(adjacency, diagonal=1)).item())
    print(f"[FGNNEH] Road-adjacent client hyperedges={edge_count}", flush=True)
    return adjacency


def train_fgnneh_task(ctx, args, get_setting_fn):
    if ctx.is_on_arbiter:
        # 加上 flush=True，强制立刻把日志写到文件，绝不憋在缓冲区
        print(f"[FGNNEH Server Rank {ctx.rank}] Starting road-graph topology adaptation...", flush=True)
        server_model = FGNNEH_Server(args.num_clients, args.hidden_dim).to(args.device)
        optimizer_server = torch.optim.Adam(server_model.parameters(), lr=args.lr)
        enable_p90_gradient_clipping(optimizer_server, "FGNNEH server")
        
        hyper_adj = _initial_client_hypergraph(args)
            
        prev_perfs = [float('inf')] * args.num_clients
        delta_prime = getattr(args, 'fgnneh_delta', 0.5)  
        alpha = getattr(args, 'fgnneh_alpha', 0.1)  
        beta = getattr(args, 'fgnneh_beta', 0.05)    
        gamma = 1e-5                                
        epsilon_weight = 0.5                        
        dp_hyper_clip = None
        dp_ctx_grad_clip = None
        
    else:
        print(f"🚀 [FGNNEH Client {ctx.rank}] Starting with End-to-End Gradients...", flush=True)
        train_set, val_set, test_set, model, optimizer, loss_func, _, _, _, scaler, _ = get_setting_fn(ctx)
        
        for dset in [train_set, val_set, test_set]:
            if hasattr(dset, 'data') and isinstance(dset.data, np.ndarray):
                dset.data = torch.from_numpy(dset.data).to(args.device)

        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
        
        steps = len(train_loader)
        print(f"✅ [Client {ctx.rank}] Data Loaders ready, sending steps ({steps}) to Server...", flush=True)
        ctx.arbiter.put("steps", steps)
        
        best_norm_mae, best_epoch = float('inf'), -1
        best_model_wts = None
        total_train_time, total_val_time = 0.0, 0.0
        stopper = ExplicitEarlyStopper(ctx, args, patience=50, min_delta=1e-4)
        dp_hyper_clip = None
        dp_ctx_grad_clip = None

    # ================= 步数同步 =================
    if ctx.is_on_arbiter:
        print(f"⏳ [Server] Waiting for 'steps' from Guest and Hosts...", flush=True)
        s_guest = ctx.guest.get("steps")
        s_hosts = ctx.hosts.get("steps")
        if not isinstance(s_hosts, list): s_hosts = [s_hosts]
        STEPS = min([s_guest] + s_hosts)
        print(f"✅ [Server] Synced STEPS: {STEPS}. Entering training loop...", flush=True)
    else:
        STEPS = steps 

    actual_epochs = 0

    try:
        for epoch in range(args.epochs):
            
            if not ctx.is_on_arbiter: # ==== Client 逻辑 ====
                model.train()
                epoch_loss = 0.0
                train_start_t = time.time()
                
                for i, (x, y) in enumerate(train_loader):
                    if i >= STEPS: break
                    
                    # 探针：只在第一轮的第一个 Batch 打印，看是不是卡在 PyTorch 前向传播
                    if i == 0 and epoch == 0:
                        print(f"   ---> [Client {ctx.rank}] Entered Batch 0. Starting Forward Local...", flush=True)

                    x, y = x.to(args.device), y.to(args.device)
                    optimizer.zero_grad()
                    tag = f"e{epoch}_s{i}"
                    
                    h, h_backbone = model.forward_local(x, model.backbone_extractor.adj)
                    hyper_node_vec = model.generate_hypernode(h_backbone) 
                    hyper_node_vec.retain_grad()
                    
                    if i == 0 and epoch == 0:
                        print(f"   ---> [Client {ctx.rank}] Forward done. Sending hypernode to Server...", flush=True)
                        
                    hyper_upload = hyper_node_vec.detach().cpu()
                    if args.protection == "dp":
                        ctx.arbiter.put(f"fgnneh_dp_hyper_norm_{tag}", float(l2_norm(hyper_upload).item()) if dp_hyper_clip is None else None)
                        if dp_hyper_clip is None:
                            dp_hyper_clip = ctx.arbiter.get(f"fgnneh_dp_hyper_clip_{tag}")
                            if isinstance(dp_hyper_clip, (list, tuple)): dp_hyper_clip = dp_hyper_clip[0]
                            dp_hyper_clip = float(dp_hyper_clip)
                        protected_arbiter_put(ctx, args, f"hyper_{tag}", hyper_upload, clip_norm=dp_hyper_clip)
                    elif args.protection == "he":
                        # The quantized-prediction study intentionally does
                        # not save the hypernode. Its only target-dependent
                        # observation is captured after prediction below.
                        if not bool(os.environ.get("PRIVACY_TRACE_FGNNEH_QUANTIZED_PREDICTION", "")):
                            observed_hypernode = _partial_hypernode_view(hyper_upload, args)
                            leak_ratio = float(os.environ.get("FGNNEH_HYPERNODE_LEAK_RATIO", "1.0"))
                            capture_he_ttp_insider_upper_bound(
                                ctx, args, f"fgnneh_hyper_{tag}",
                                observed_leak=observed_hypernode,
                                model_state_dict=model.state_dict(),
                                leak_type="activation",
                                threat_model=(
                                    "HE-TTP trusted-Arbiter partial-hypernode upper bound "
                                    f"(deterministic disclosed ratio={leak_ratio:.6g})"
                                ),
                            )
                        protected_arbiter_put(ctx, args, f"hyper_{tag}", hyper_upload)
                    else:
                        ctx.arbiter.put(f"hyper_{tag}", hyper_upload)
                    
                    if i == 0 and epoch == 0:
                        print(f"   ---> [Client {ctx.rank}] Waiting for global context from Server...", flush=True)
                        
                    context_data = extract_ctx_data(ctx, ctx.arbiter.get(f"ctx_{tag}"))
                    context_data = record_he_ttp_downlink(args, context_data)
                    context_vec = context_data.to(args.device).requires_grad_()
                    
                    pred = model.forward_predict(h, context_vec)
                    if y.dim() == 4 and y.shape[-1] == 1: y = y.squeeze(-1)
                    if pred.dim() == 4 and pred.shape[-1] == 1: pred = pred.squeeze(-1)

                    if args.protection == "he" and bool(os.environ.get("PRIVACY_TRACE_FGNNEH_QUANTIZED_PREDICTION", "")):
                        capture_he_ttp_insider_upper_bound(
                            ctx, args, f"fgnneh_quantized_prediction_{tag}",
                            observed_leak=(
                                _quantize_public_prediction(pred.detach().cpu()),
                                context_data.detach().cpu(),
                            ),
                            model_state_dict=model.state_dict(),
                            leak_type="activation",
                            threat_model=(
                                "Server-plus-public-model quantized-prediction side-channel: "
                                "server observes the returned context and a fixed-point client prediction; "
                                "no hypernode plaintext is exposed."
                            ),
                        )
                    
                    loss = loss_func(pred, y)
                    loss.backward(retain_graph=True) 
                    
                    ctx_grad_upload = context_vec.grad.detach().cpu()
                    if args.protection == "dp":
                        ctx.arbiter.put(f"fgnneh_dp_ctx_grad_norm_{tag}", float(l2_norm(ctx_grad_upload).item()) if dp_ctx_grad_clip is None else None)
                        if dp_ctx_grad_clip is None:
                            dp_ctx_grad_clip = ctx.arbiter.get(f"fgnneh_dp_ctx_grad_clip_{tag}")
                            if isinstance(dp_ctx_grad_clip, (list, tuple)): dp_ctx_grad_clip = dp_ctx_grad_clip[0]
                            dp_ctx_grad_clip = float(dp_ctx_grad_clip)
                        protected_arbiter_put(ctx, args, f"g_ctx_{tag}", ctx_grad_upload, clip_norm=dp_ctx_grad_clip)
                    elif args.protection == "he":
                        protected_arbiter_put(ctx, args, f"g_ctx_{tag}", ctx_grad_upload)
                    else:
                        ctx.arbiter.put(f"g_ctx_{tag}", ctx_grad_upload)
                    g_hyper_data = extract_ctx_data(ctx, ctx.arbiter.get(f"g_hyper_{tag}"))
                    g_hyper_data = record_he_ttp_downlink(args, g_hyper_data)
                    g_hyper = g_hyper_data.to(args.device)
                    hyper_node_vec.backward(g_hyper) 
                    
                    optimizer.step()
                    epoch_loss += loss.item()
                    
                    if i == 0 and epoch == 0:
                        print(f"   ---> [Client {ctx.rank}] Batch 0 completed successfully! The pipeline is unblocked.", flush=True)
                
                total_train_time += (time.time() - train_start_t)
                
                # ----------------- 2. 验证阶段 (归一化数据) -----------------
                model.eval()
                val_start_t = time.time()
                val_mae, val_rmse = 0.0, 0.0
                val_abs_raw = 0.0
                val_elements = 0
                paper_feedback_sum, paper_feedback_count = 0.0, 0
                val_abs_target_sum = 0.0
                
                with torch.no_grad():
                    for x_val, y_val in val_loader:
                        x_val, y_val = x_val.to(args.device), y_val.to(args.device)
                        h_val, h_backbone_val = model.forward_local(x_val, model.backbone_extractor.adj)
                        eval_ctx = model.generate_hypernode(h_backbone_val)
                        pred_val = model.forward_predict(h_val, eval_ctx)
                        
                        if y_val.dim() == 4 and y_val.shape[-1] == 1: y_val = y_val.squeeze(-1)
                        if pred_val.dim() == 4 and pred_val.shape[-1] == 1: pred_val = pred_val.squeeze(-1)
                        if pred_val.shape != y_val.shape:
                            pred_val = pred_val.reshape_as(y_val)

                        y_real = scaler.inverse_transform(y_val).cpu().numpy()
                        pred_real = scaler.inverse_transform(pred_val).cpu().numpy()
                        val_abs_target_sum += sum_abs(y_real)
                        real_mask = y_real > 0.5
                        if np.any(real_mask):
                            paper_feedback_sum += np.sum(
                                np.abs(y_real[real_mask] - pred_real[real_mask]) / y_real[real_mask]
                            )
                            paper_feedback_count += np.count_nonzero(real_mask)
                        
                        y_cpu = y_val.cpu().numpy()
                        pred_cpu = pred_val.cpu().numpy()
                        
                        val_mae += np.sum(np.abs(y_cpu - pred_cpu))
                        val_abs_raw += raw_absolute_error_sum(pred_cpu, y_cpu, scaler)
                        val_rmse += np.sum((y_cpu - pred_cpu) ** 2)
                        val_elements += y_cpu.size
                        
                
                norm_val_mae = val_mae / val_elements
                val_mae_raw = val_abs_raw / max(val_elements, 1)
                norm_val_rmse = math.sqrt(val_rmse / val_elements)
                
                total_val_time += (time.time() - val_start_t)
                
                # 【修改】：在 print 中加上 Norm Val WAPE 的打印
                val_wape = wape_percent(val_abs_raw, val_abs_target_sum)
                print(f"[Client {ctx.rank}] Epoch {epoch} | Train Loss: {epoch_loss/max(1, STEPS):.4f} | Norm Val MAE: {norm_val_mae:.4f} | Norm Val RMSE: {norm_val_rmse:.4f} | Raw Val WAPE: {val_wape:.2f}%", flush=True)
                


                feedback_score = paper_feedback_sum / max(paper_feedback_count, 1)
                ctx.arbiter.put(f"perf_{epoch}", float(feedback_score))

                is_best, should_stop = stopper.check_and_sync(val_mae_raw)
                if is_best:
                    best_norm_mae = norm_val_mae
                    best_epoch = epoch
                    best_model_wts = copy.deepcopy(model.state_dict())
                if ctx.is_on_guest:
                    # The Arbiter owns the split-training loop and must leave
                    # it when the Guest's synchronized 50-round decision fires.
                    ctx.arbiter.put(f"fgnneh_stop_{epoch}", bool(should_stop))
                if should_stop:
                    print(f"Rank {ctx.rank}: 🛑 收到全局早停信号，抛出中断异常！", flush=True)
                    raise EarlyStopSignal("触发早停")

            else: # ==== Server 逻辑 ====
                for step in range(STEPS):
                    tag = f"e{epoch}_s{step}"
                    
                    if step == 0 and epoch == 0:
                        print(f"   ---> [Server] Waiting for Client hypernodes (Batch 0)...", flush=True)
                        
                    if args.protection == "dp" and dp_hyper_clip is None:
                        hyper_norm_guest = ctx.guest.get(f"fgnneh_dp_hyper_norm_{tag}")
                        hyper_norm_hosts = ctx.hosts.get(f"fgnneh_dp_hyper_norm_{tag}")
                        hyper_norm_hosts = hyper_norm_hosts if isinstance(hyper_norm_hosts, list) else [hyper_norm_hosts]
                        dp_hyper_clip = float(np.quantile([float(v) for v in [hyper_norm_guest] + hyper_norm_hosts], 0.9))
                        ctx.guest.put(f"fgnneh_dp_hyper_clip_{tag}", dp_hyper_clip)
                        ctx.hosts.put(f"fgnneh_dp_hyper_clip_{tag}", [dp_hyper_clip] * len(hyper_norm_hosts))
                        print(f"[DPCalibration] FGNNEH target=hypernode clip_norm={dp_hyper_clip:.8f}", flush=True)
                    hyper_guest = unprotect_he_ttp_payload(args, ctx.guest.get(f"hyper_{tag}"))
                    hyper_hosts = ctx.hosts.get(f"hyper_{tag}")
                    hyper_hosts = hyper_hosts if isinstance(hyper_hosts, list) else [hyper_hosts]
                    hyper_hosts = [unprotect_he_ttp_payload(args, value) for value in hyper_hosts]
                    
                    if step == 0 and epoch == 0:
                        print(f"   ---> [Server] Received hypernodes! Computing global context...", flush=True)
                        
                    all_embs = [hyper_guest] + hyper_hosts
                    all_embs = [e.cpu() if isinstance(e, torch.Tensor) else torch.tensor(e) for e in all_embs]
                    hyper_embs_tensor = torch.stack(all_embs).to(args.device).requires_grad_()
                    
                    optimizer_server.zero_grad()
                    global_context = server_model(hyper_embs_tensor, hyper_adj) 
                    
                    ctx.guest.put(f"ctx_{tag}", global_context[0].detach().cpu())
                    host_ctxs = [c.detach().cpu() for c in global_context[1:]]
                    ctx.hosts.put(f"ctx_{tag}", host_ctxs)
                    
                    if args.protection == "dp" and dp_ctx_grad_clip is None:
                        grad_norm_guest = ctx.guest.get(f"fgnneh_dp_ctx_grad_norm_{tag}")
                        grad_norm_hosts = ctx.hosts.get(f"fgnneh_dp_ctx_grad_norm_{tag}")
                        grad_norm_hosts = grad_norm_hosts if isinstance(grad_norm_hosts, list) else [grad_norm_hosts]
                        dp_ctx_grad_clip = float(np.quantile([float(v) for v in [grad_norm_guest] + grad_norm_hosts], 0.9))
                        ctx.guest.put(f"fgnneh_dp_ctx_grad_clip_{tag}", dp_ctx_grad_clip)
                        ctx.hosts.put(f"fgnneh_dp_ctx_grad_clip_{tag}", [dp_ctx_grad_clip] * len(grad_norm_hosts))
                        print(f"[DPCalibration] FGNNEH target=context_gradient clip_norm={dp_ctx_grad_clip:.8f}", flush=True)
                    g_ctx_guest = unprotect_he_ttp_payload(args, ctx.guest.get(f"g_ctx_{tag}"))
                    g_ctx_hosts = ctx.hosts.get(f"g_ctx_{tag}")
                    g_ctx_hosts = g_ctx_hosts if isinstance(g_ctx_hosts, list) else [g_ctx_hosts]
                    g_ctx_hosts = [unprotect_he_ttp_payload(args, value) for value in g_ctx_hosts]
                    all_g_ctx = [g_ctx_guest] + g_ctx_hosts
                    g_global_context = torch.stack([g.to(args.device) for g in all_g_ctx])
                    
                    global_context.backward(g_global_context)
                    optimizer_server.step()
                    
                    g_hyper = hyper_embs_tensor.grad.detach().cpu()
                    ctx.guest.put(f"g_hyper_{tag}", g_hyper[0])
                    ctx.hosts.put(f"g_hyper_{tag}", [g for g in g_hyper[1:]] if len(g_hyper) > 2 else g_hyper[1])
                
                # Algorithm 2 超图演化
                p_guest = ctx.guest.get(f"perf_{epoch}")
                p_hosts = ctx.hosts.get(f"perf_{epoch}")
                curr_perfs = [p_guest] + p_hosts if isinstance(p_hosts, list) else [p_guest, p_hosts]
                
                if epoch > 0:
                    sorted_indices = np.argsort(curr_perfs) 
                    mid = len(sorted_indices) // 2
                    G_good = sorted_indices[:mid]
                    G_poor = sorted_indices[mid:]
                    
                    for i in range(args.num_clients):
                        delta_p = prev_perfs[i] - curr_perfs[i] 
                        for j in range(args.num_clients):
                            if i == j: continue
                            if hyper_adj[i, j] > 0:
                                if delta_p > delta_prime:
                                    hyper_adj[i, j] += alpha * delta_p
                                else:
                                    hyper_adj[i, j] -= beta * (abs(delta_p) + gamma)
                                
                                if hyper_adj[i, j] < epsilon_weight:
                                    hyper_adj[i, j] = 0.0
                    
                    for poor_node in G_poor:
                        unconnected_good = [g for g in G_good if hyper_adj[poor_node, g] == 0]
                        if unconnected_good:
                            target = np.random.choice(unconnected_good)
                            hyper_adj[poor_node, target] = 0.5
                            hyper_adj[target, poor_node] = 0.5
                    
                    hyper_adj = torch.clamp(hyper_adj, 0.0, 1.0)
                    hyper_adj = (hyper_adj + hyper_adj.T) / 2.0 
                    hyper_adj.fill_diagonal_(1.0)
                    print(f"Server Epoch {epoch}: Topology Updated. Current G_poor: {G_poor}", flush=True)
                
                prev_perfs = curr_perfs
                if bool(ctx.guest.get(f"fgnneh_stop_{epoch}")):
                    print(f"[FGNNEH Server] synchronized early stop after epoch {epoch}", flush=True)
                    break

            if not ctx.is_on_arbiter:
                actual_epochs = epoch + 1

    except EarlyStopSignal:
        if not ctx.is_on_arbiter:
            actual_epochs = epoch + 1
            print(f"Rank {ctx.rank}: 🎉 成功穿透死循环 (实际运行 {actual_epochs} 轮)！准备回滚权重...", flush=True)

    if not ctx.is_on_arbiter:
        if best_model_wts is not None:
            model.load_state_dict(best_model_wts)
            
        print(f"Rank {ctx.rank}: 🚀 开始测试集评估 (反归一化)...", flush=True)
        model.eval()
        test_start_t = time.time()
        test_mae, test_rmse, test_wape = 0.0, 0.0, 0.0
        test_elements, valid_abs_target_sum = 0, 0
        
        with torch.no_grad():
            for x_test, y_test in test_loader:
                x_test, y_test = x_test.to(args.device), y_test.to(args.device)
                
                h_val, h_backbone_test = model.forward_local(x_test, model.backbone_extractor.adj)
                eval_ctx = model.generate_hypernode(h_backbone_test)
                pred_test = model.forward_predict(h_val, eval_ctx)
                
                if y_test.dim() == 4 and y_test.shape[-1] == 1: y_test = y_test.squeeze(-1)
                if pred_test.dim() == 4 and pred_test.shape[-1] == 1: pred_test = pred_test.squeeze(-1)
                if pred_test.shape != y_test.shape:
                    pred_test = pred_test.reshape_as(y_test)
                
                y_real = scaler.inverse_transform(y_test).cpu().numpy()
                pred_real = scaler.inverse_transform(pred_test).cpu().numpy()
                
                test_mae += np.sum(np.abs(y_real - pred_real))
                test_rmse += np.sum((y_real - pred_real) ** 2)
                test_elements += y_real.size
                
                test_wape += sum_abs(y_real - pred_real)
                valid_abs_target_sum += sum_abs(y_real)

        acc_mae = test_mae / test_elements
        acc_rmse = math.sqrt(test_rmse / test_elements)
        acc_wape = (test_wape / valid_abs_target_sum) * 100.0 if valid_abs_target_sum > 0 else float("nan")
        
        eff_test_time = time.time() - test_start_t
        eff_val_time = total_val_time / max(actual_epochs, 1) 
        
        eff_flops = 0.0
        try:
            from thop import profile
            class FGNNEH_Wrapper(torch.nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m
                def forward(self, x_in):
                    h_val, h_backbone_val = self.m.forward_local(x_in, self.m.backbone_extractor.adj)
                    eval_ctx = self.m.generate_hypernode(h_backbone_val)
                    return self.m.forward_predict(h_val, eval_ctx)

            wrapper = FGNNEH_Wrapper(model).to(args.device)
            dummy_x, _ = next(iter(val_loader))
            flops, _ = profile(wrapper, inputs=(dummy_x.to(args.device),), verbose=False)
            eff_flops = round(flops / 1e9, 4)
        except Exception:
            pass
            
        comm_params_per_batch = 4 * args.hidden_dim
        total_comm_params = comm_params_per_batch * STEPS * actual_epochs

        return (best_epoch, acc_mae, acc_rmse, acc_wape, total_train_time, eff_val_time, eff_test_time, actual_epochs, eff_flops, total_comm_params, test_wape * 100.0, valid_abs_target_sum)
