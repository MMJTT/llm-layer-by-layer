"""第二轮对 MiniMind 官方仓库的两处改动（不改原文件，生成新文件；可重复运行）。

    python patch_minimind_r2.py --repo $RUN/repos/minimind

1. trainer/train_dpo_r2.py：在官方 train_dpo.py 基础上，日志里多打 6 个 DPO 诊断量（8 卡 all_reduce 后的均值）：
   chosen_logp / rejected_logp  策略模型在 chosen / rejected 回答上的平均每 token 对数概率
   chosen_reward / rejected_reward  beta * (策略 - 参考) 的序列对数概率差，也就是 DPO 的隐式奖励
   margin  chosen_reward - rejected_reward，应稳定上涨
   reward_acc  margin > 0 的比例，从 0.5 开始往上走
2. trainer/train_pretrain.py 加 --aux_coef（第一轮已手动加过的话自动跳过）。

只在 2026-11-26 的仓库版本（commit 96de892）上验证过；字符串对不上会直接报错，不会悄悄改坏。
"""
import argparse, os, shutil

DPO_LOSS_OLD = """    logits = pi_logratios - ref_logratios
    loss = -F.logsigmoid(beta * logits)
    return loss.mean()
"""
DPO_LOSS_NEW = """    logits = pi_logratios - ref_logratios
    loss = -F.logsigmoid(beta * logits)
    # r2：DPO 诊断量。logp 用每 token 平均（便于跨长度比较），reward 用序列和（与 loss 一致）
    n_tok = mask.sum(dim=1).clamp(min=1)
    with torch.no_grad():
        stats = torch.stack([
            (chosen_policy_log_probs / n_tok[:batch_size // 2]).mean(),
            (reject_policy_log_probs / n_tok[batch_size // 2:]).mean(),
            (beta * (chosen_policy_log_probs - chosen_ref_log_probs)).mean(),
            (beta * (reject_policy_log_probs - reject_ref_log_probs)).mean(),
            (beta * logits).mean(),
            (logits > 0).float().mean(),
        ]).float()
    return loss.mean(), stats
"""
CALL_OLD = "            dpo_loss_val = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=beta)\n"
CALL_NEW = "            dpo_loss_val, dpo_stats = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=beta)\n"
LOG_OLD = "            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, dpo_loss: {current_dpo_loss:.4f}, aux_loss: {current_aux_loss:.4f}, learning_rate: {current_lr:.8f}, epoch_time: {eta_min:.3f}min')\n"
LOG_NEW = """            st = dpo_stats.detach().clone()
            if dist.is_initialized():
                dist.all_reduce(st); st /= dist.get_world_size()
            cl, rl, cr, rr, mg, acc = st.tolist()
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, dpo_loss: {current_dpo_loss:.4f}, aux_loss: {current_aux_loss:.4f}, learning_rate: {current_lr:.8f}, chosen_logp: {cl:.4f}, rejected_logp: {rl:.4f}, chosen_reward: {cr:.4f}, rejected_reward: {rr:.4f}, margin: {mg:.4f}, reward_acc: {acc:.4f}, epoch_time: {eta_min:.3f}min')
"""
WANDB_OLD = "            if wandb: wandb.log({\"loss\": current_loss, \"dpo_loss\": current_dpo_loss,"
DEL_OLD = "        del ref_outputs, ref_logits, ref_log_probs, outputs, logits, policy_log_probs, loss\n"
DEL_NEW = "        del ref_outputs, ref_logits, ref_log_probs, outputs, logits, policy_log_probs, loss, dpo_stats\n"

PRE_ARG = "parser.add_argument('--use_moe'"
PRE_CFG = "use_moe=bool(args.use_moe))"


def must_replace(s, old, new, what):
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"[patch] {what}: 期望找到 1 处，实际 {n} 处。仓库版本和 commit 96de892 不同，请手动按本文件的 NEW 片段修改。")
    return s.replace(old, new, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    a = p.parse_args()
    tr = os.path.join(a.repo, "trainer")

    src = open(os.path.join(tr, "train_dpo.py"), encoding="utf-8").read()
    s = must_replace(src, DPO_LOSS_OLD, DPO_LOSS_NEW, "dpo_loss 返回值")
    s = must_replace(s, CALL_OLD, CALL_NEW, "dpo_loss 调用")
    s = must_replace(s, LOG_OLD, LOG_NEW, "日志行")
    assert s.count(WANDB_OLD) == 1
    s = must_replace(s, DEL_OLD, DEL_NEW, "del 行")
    out = os.path.join(tr, "train_dpo_r2.py")
    open(out, "w", encoding="utf-8").write(s)
    print("[patch] wrote", out)

    pp = os.path.join(tr, "train_pretrain.py")
    s = open(pp, encoding="utf-8").read()
    if "--aux_coef" in s:
        print("[patch] train_pretrain.py 已有 --aux_coef，跳过")
    else:
        shutil.copy(pp, pp + ".orig")
        s = must_replace(s, PRE_ARG, "parser.add_argument('--aux_coef', default=5e-4, type=float, help='MoE 负载均衡辅助损失系数')\n    " + PRE_ARG, "--use_moe 参数")
        s = must_replace(s, PRE_CFG, "use_moe=bool(args.use_moe), router_aux_loss_coef=args.aux_coef)", "MiniMindConfig")
        open(pp, "w", encoding="utf-8").write(s)
        print("[patch] train_pretrain.py 加了 --aux_coef（原文件备份为 .orig）")


if __name__ == "__main__":
    main()
