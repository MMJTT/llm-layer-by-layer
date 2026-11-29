"""Build dist/index.html (the course map) from src/index.template.html, src/core.css and urls.json."""
import json, html, pathlib

ROOT = pathlib.Path(__file__).parent
U = json.loads((ROOT / 'urls.json').read_text())
CSS = (ROOT / 'src/core.css').read_text()

GROUPS = [
    {'name': '架构基础', 'c': '--q', 'from': 0, 'to': 2, 'desc': '先看清模型里每个零件在算什么：注意力怎么混合上下文，整机怎么搭起来，位置信息从哪来。'},
    {'name': '推理', 'c': '--v', 'from': 3, 'to': 3, 'desc': '模型训好以后怎么高效地一个 token 一个 token 往外吐。'},
    {'name': '微调', 'c': '--o', 'from': 4, 'to': 5, 'desc': '让预训练模型学会对话：只在回答上算 loss，以及只训练一小撮参数的 LoRA。'},
    {'name': '后训练', 'c': '--s', 'from': 6, 'to': 7, 'desc': '用偏好和奖励继续调：DPO 直接学「哪个更好」，PPO / GRPO 用强化学习推高好回答。'},
]

TH = {
    'attention': ''.join(
        f'<rect x="{30 + j * 18}" y="{8 + i * 18}" width="15" height="15" rx="3" class="{"fs" if j <= i else "fl"}" opacity="{(0.35 + 0.65 * ((i * 7 + j * 3) % 5) / 4) if j <= i else 1}"/>'
        for i in range(4) for j in range(4)),
    'architecture': ''.join(
        f'<rect x="{26 + abs(i - 2) * 4}" y="{8 + i * 15}" width="{80 - abs(i - 2) * 8}" height="11" rx="3" class="{"fq" if i == 2 else "fx"}" opacity="{1 if i == 2 else 0.22}"/>'
        for i in range(5)) + '<path d="M66 19v4M66 34v4M66 49v4M66 64v4" class="i"/>',
    'rope': '<circle cx="66" cy="44" r="32" class="l" stroke-width="1.5"/><path d="M66 44L92 26" class="sq" stroke-width="4" stroke-linecap="round"/>'
            '<path d="M66 44L96 52" class="sk" stroke-width="4" stroke-linecap="round"/><path d="M84 33A22 22 0 0 1 87 50" fill="none" class="ss" stroke-width="2"/>',
    'kvcache': ''.join(
        f'<rect x="38" y="{8 + i * 15}" width="24" height="11" rx="2" class="fk" opacity="{1 if i == 4 else 0.45}"/>'
        f'<rect x="70" y="{8 + i * 15}" width="24" height="11" rx="2" class="fv" opacity="{1 if i == 4 else 0.45}"/>' for i in range(5)),
    'lora': '<rect x="14" y="12" width="56" height="56" rx="4" class="fx" opacity=".2"/><rect x="84" y="12" width="10" height="56" rx="2" class="fv"/>'
            '<rect x="100" y="12" width="22" height="10" rx="2" class="fk"/><text x="42" y="82" text-anchor="middle" font-size="10" fill="currentColor" opacity=".6">W₀</text>'
            '<text x="104" y="82" text-anchor="middle" font-size="10" fill="currentColor" opacity=".6">B·A</text>',
    'sft': ''.join(
        f'<rect x="{10 + i * 11.4}" y="34" width="9" height="20" rx="2" class="{"fo" if i >= 6 else "fl"}"/>' for i in range(10))
           + '<path d="M10 64h63" class="i" stroke-dasharray="3 3"/><path d="M78 64h43" class="so" stroke-width="2"/>',
    'dpo': '<path d="M14 46h104" class="l" stroke-width="1.5"/><rect x="36" y="14" width="22" height="32" rx="3" class="fv"/>'
           '<rect x="74" y="46" width="22" height="26" rx="3" class="fk"/><path d="M47 10l-5 6h10z" class="fv"/><path d="M85 78l-5-6h10z" class="fk"/>',
    'grpo': '<rect x="50" y="8" width="24" height="70" class="fq" opacity=".12"/><path d="M12 72L74 26H120" fill="none" class="sv" stroke-width="3"/>'
            '<path d="M74 26L120 -8" fill="none" class="i" stroke-dasharray="3 3"/><path d="M12 78H124" class="l" stroke-width="1.5"/>',
}

ST = [
    ('attention', '注意力 QKV', 'Q·Kᵀ、掩码、softmax', '4 个 token、2 个头，从 embedding 逐格算到 softmax、加权求和、W_O 和残差，最后看 MiniMind 的 GQA（8 个 Q 头共用 4 组 KV）。', 16, '架构基础'),
    ('architecture', '整体架构', '一个 token 从进到出', 'tokenizer → embedding → 8 个 Block → lm_head → 采样，每个方框都能点进去；RMSNorm、SwiGLU、温度和 top-p，以及 63.9M 参数都花在了哪。', 13, '架构基础'),
    ('rope', 'RoPE', '用旋转写入位置', '为什么注意力本身分不清词序，旋转如何让分数只看相对距离；rotate_half 的配对方式、cos/sin 表、远程衰减和 YaRN 外推。', 11, '架构基础'),
    ('kvcache', 'KV Cache', 'prefill 与 decode', '不用 cache 时的重复计算，prefill 和 decode 两个阶段，cache 一行行长大；每个 token 占多少显存，GQA 为什么能把它砍半。', 10, '推理'),
    ('lora', 'LoRA', '低秩旁路', '全参微调的代价，ΔW = B·A 的低秩分解，主路加旁路的前向，B = 0 初始化，只有 A、B 拿梯度，以及合并和插拔 adapter。', 11, '微调'),
    ('sft', 'SFT', 'loss mask', 'labels 为什么错一位，每个位置一次 6400 选 1 的交叉熵；套上 chat template 后用 −100 只在助手回答上算 loss，还有截断的坑。', 9, '微调'),
    ('dpo', 'DPO', '偏好直接变 loss', '同一问题一好一坏，四个序列 log 概率怎样变成 −log σ(β·h)；梯度给排错的样本更大权重，从 RLHF 目标推出 DPO，和常见失败模式。', 11, '后训练'),
    ('grpo', 'PPO / GRPO', 'clip 与组内优势', '策略梯度和基线，PPO 的比率、clip 和 GAE；GRPO 一题采 6 个回答、组内标准化得到优势，k3 KL 惩罚，以及为什么省掉了 critic。', 12, '后训练'),
]

stations, bands = [], []
for i, (k, name, short, desc, n, grp) in enumerate(ST):
    stations.append({'n': i + 1, 'name': name, 'short': short, 'url': U[k]['url']})
for g in GROUPS:
    cards = []
    for i in range(g['from'], g['to'] + 1):
        k, name, short, desc, n, _ = ST[i]
        cards.append(
            f'<a class="card" href="{html.escape(U[k]["url"])}" style="--c:var({g["c"]})">'
            f'<svg class="th" viewBox="0 0 132 88" aria-hidden="true">{TH[k]}</svg>'
            f'<div><h3><span>{i + 1}</span>{html.escape(name)}</h3><p>{html.escape(desc)}</p>'
            f'<div class="meta"><b>{n} 步</b> · {html.escape(short)}</div></div></a>')
    bands.append(f'<section class="band" style="--c:var({g["c"]})"><h2><i></i>{g["name"]}</h2><p>{g["desc"]}</p>'
                 f'<div class="cards">{"".join(cards)}</div></section>')

groups = [{'name': g['name'], 'c': g['c'], 'from': g['from'], 'to': g['to']} for g in GROUPS]
out = (ROOT / 'src/index.template.html').read_text()
out = out.replace('{{CSS}}', CSS).replace('{{BANDS}}', '\n'.join(bands))
out = out.replace('{{STATIONS}}', json.dumps(stations, ensure_ascii=False)).replace('{{GROUPS}}', json.dumps(groups, ensure_ascii=False))
(ROOT / 'dist/index.html').write_text(out)
print('built index', len(out))
