"""memhard.py —— 记忆 Agent 的「困难版」查询任务，给真实小模型（Qwen2.5-0.5B/1.5B/3B）做 GRPO 用。

为什么要困难版：教程里的简单任务，SFT 后 80% 的组 8 条全对，GRPO 没有梯度。真实 Qwen 模型零样本可能就接近满分。
困难版让「有时对有时错」的题变多，GRPO 才有信号。四个难点：
  1. 同义类别名：记忆库是「以前的你」写的，同一件事可能记成 城市 / 现居地 / 住址，字面不重合，
     检索按字符相似度，查「城市」查不到「现居地」，模型要学会换说法再查。
  2. 新旧冲突：同一属性可能有两条不同时间的记录，要用最新的。
  3. 组合问题：一个问题问两件事，需要查两次、都答对。
  4. 易混干扰与拒答：问「猫的名字」时库里只有「狗的名字」，要说不知道，不能张冠李戴。
只有一个工具 memory_search(query)，返回最相似的至多 3 条（带记录日期）。

依赖 memagent.py（同目录）里的 ATTRS / char_sim / NOT_FOUND / ABSTAIN。
"""
import json, random

import memagent as M

SYN = {
    "城市": ["城市", "现居地", "住址", "居住城市"],
    "公司": ["公司", "工作单位", "雇主", "就职公司"],
    "猫的名字": ["猫的名字", "猫咪", "猫名"],
    "狗的名字": ["狗的名字", "狗狗", "狗名"],
    "颜色": ["颜色", "最爱色", "喜欢的颜色"],
    "水果": ["水果", "爱吃的", "喜欢的水果"],
    "专业": ["专业", "大学所学", "学科"],
    "运动": ["运动", "健身爱好", "喜欢的运动"],
}
# 测试集额外的同义类别名（训练时从不出现）：用来测「SFT 背下同义词表」和「RL 学会换说法」谁泛化得好
SYN_HELDOUT = {
    "城市": ["常住地"], "公司": ["东家"], "猫的名字": ["喵星人"], "狗的名字": ["汪星人"],
    "颜色": ["钟爱色调"], "水果": ["果品偏好"], "专业": ["主修"], "运动": ["锻炼项目"],
}
CONFUSABLE = {"猫的名字": "狗的名字", "狗的名字": "猫的名字", "颜色": "水果", "水果": "颜色"}
KEYS = list(SYN)
TOPK, MIN_SIM = 3, 0.25

SYSTEM_HARD = (
    "你是一个有长期记忆的助手。记忆库是以前的你写下的，类别名不统一：同一件事可能用不同的词记录。"
    "同一件事可能有多条不同时间的记录，以最新日期的为准。"
    "回答用户关于以前的问题时，先用 memory_search 查询；查不到就换一个说法再查；"
    "确认没有相关记录时，直接说你不知道。只回答被问到的事，每件事只说最新的值。"
)


class HardStore:
    """记录是 (key, value, date) 列表，允许同一属性多条、类别名不统一。"""

    def __init__(self, entries):
        self.entries = [tuple(e) for e in entries]
        self.log = []

    def search(self, query):
        query = str(query).strip()
        self.log.append(("search", query, None))
        scored = sorted(((M.char_sim(query, k), k, v, d) for k, v, d in self.entries), reverse=True)
        hits = [f"{k}：{v}（记于{d}）" for s, k, v, d in scored[:TOPK] if s >= MIN_SIM]
        return "\n".join(hits) if hits else M.NOT_FOUND


def _date(rng, lo=2023, hi=2026):
    y = rng.randint(lo, hi)
    return f"{y}-{rng.randint(1, 10 if y == 2026 else 12):02d}"


def make_hard_item(rng, p_two=0.5, p_unknown=0.2, p_stale=0.4, n_distract=(6, 14), split="train"):
    """返回 dict(user, entries, targets, golds)。golds[i] 为 None 表示应拒答。
    split="test_heldout" 时，目标属性的记录有一半用训练时没出现过的类别名（SYN_HELDOUT）。"""
    def name(k, target=False):
        if split == "test_heldout" and target and rng.random() < 0.5:
            return rng.choice(SYN_HELDOUT[k])
        return rng.choice(SYN[k])
    two = rng.random() < p_two
    targets = rng.sample(KEYS, 2 if two else 1)
    entries, golds = [], []
    unknown = (not two) and rng.random() < p_unknown
    for t in targets:
        vals = M.ATTRS[t]["vals"]
        if unknown:
            golds.append(None)
            sib = CONFUSABLE.get(t)
            if sib:   # 放一条易混的兄弟属性，诱导张冠李戴
                entries.append((rng.choice(SYN[sib]), rng.choice(M.ATTRS[sib]["vals"]), _date(rng)))
            continue
        new_v = rng.choice(vals)
        if rng.random() < p_stale:
            old_v = rng.choice([v for v in vals if v != new_v])
            y_old = rng.randint(2023, 2024)
            entries.append((name(t, True), old_v, f"{y_old}-{rng.randint(1, 12):02d}"))
            entries.append((name(t, True), new_v, _date(rng, y_old + 1, 2026)))
        else:
            entries.append((name(t, True), new_v, _date(rng)))
        golds.append(new_v)
    others = [k for k in KEYS if k not in targets and not (unknown and k == CONFUSABLE.get(targets[0]))]
    for k in rng.sample(others, min(len(others), rng.randint(*n_distract) // 2)):
        for _ in range(rng.choice([1, 1, 2])):
            entries.append((rng.choice(SYN[k]), rng.choice(M.ATTRS[k]["vals"]), _date(rng)))
    rng.shuffle(entries)
    qs = [rng.choice(M.ATTRS[t]["ask"]) for t in targets]
    user = qs[0] if len(qs) == 1 else qs[0].rstrip("？?") + "？还有，" + qs[1]
    return dict(user=user, entries=entries, targets=targets, golds=golds)


def judge(item, final):
    """逐个目标打分，取平均。拒答题：没说出任何候选值且表达了不知道。"""
    final = final or ""
    scores = []
    for i, (t, g) in enumerate(zip(item["targets"], item["golds"])):
        vals = M.ATTRS[t]["vals"]
        text = final
        for j, g2 in enumerate(item["golds"]):   # 组合题：先去掉另一个属性的答案，避免「拼多多」里的「多多」被当成狗名
            if j != i and g2:
                text = text.replace(g2, "")
        mentioned = [v for v in vals if v in text]
        if g is None:
            sib = CONFUSABLE.get(t)
            sib_vals = M.ATTRS[sib]["vals"] if sib else []
            leaked = any(v in text for v in sib_vals) or bool(mentioned)
            scores.append(float((not leaked) and any(w in text for w in ["没告诉过", "不知道", "不记得", "没有记录", "没有找到", "查不到"])))
        else:
            scores.append(float(g in text and all(v == g or v in g for v in mentioned)))
    return sum(scores) / len(scores)


def to_row(item, system=SYSTEM_HARD):
    return dict(prompt=[{"role": "system", "content": system}, {"role": "user", "content": item["user"]}],
                user=item["user"], entries=json.dumps(item["entries"], ensure_ascii=False),
                targets=json.dumps(item["targets"], ensure_ascii=False),
                golds=json.dumps(item["golds"], ensure_ascii=False))


def row_to_item(row):
    return dict(user=row["user"], entries=json.loads(row["entries"]),
                targets=json.loads(row["targets"]), golds=json.loads(row["golds"]))


class HardMemoryEnv:
    """TRL GRPOTrainer 的 environment_factory：每条 rollout 一个实例，reset 收到数据集这一行的所有列。"""

    def reset(self, user, entries, targets, golds, **kwargs):
        self.item = dict(user=user, entries=json.loads(entries), targets=json.loads(targets), golds=json.loads(golds))
        self.store = HardStore(self.item["entries"])
        return None

    def memory_search(self, query: str) -> str:
        """按类别查询长期记忆，返回最相似的至多 3 条记录（带记录日期）

        Args:
            query: 要查的类别，如 城市；查不到时可以换个说法
        """
        return self.store.search(query)


def oracle_trajectory(item):
    """给 SFT 造示范：按训练用同义词表逐个换说法查询，取最新记录。返回 Qwen/Hermes 格式的 messages（不含 system）。
    只用 SYN（训练词表），所以在 test_heldout 上它也会失败：SFT 学到的是这张表。"""
    store = HardStore(item["entries"])
    msgs = [{"role": "user", "content": item["user"]}]
    finals = []
    for t, g in zip(item["targets"], item["golds"]):
        best = None
        for q in SYN[t]:
            res = store.search(q)
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"type": "function", "function": {"name": "memory_search", "arguments": {"query": q}}}]})
            msgs.append({"role": "tool", "name": "memory_search", "content": res})
            for line in res.split("\n"):
                if "：" in line and line.split("：", 1)[0] in SYN[t]:
                    v, d = line.split("：", 1)[1].rsplit("（记于", 1)
                    if best is None or d > best[1]:
                        best = (v, d)
            if best:
                break
        finals.append(M.ATTRS[t]["ans"].format(v=best[0]) if best else M.ABSTAIN)
    msgs.append({"role": "assistant", "content": "".join(finals)})
    return msgs


TOOLS_SCHEMA = [{"type": "function", "function": {
    "name": "memory_search",
    "description": "按类别查询长期记忆，返回最相似的至多 3 条记录（带记录日期）",
    "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "要查的类别，如 城市；查不到时可以换个说法"}},
                   "required": ["query"]}}}]


def oracle_answer(item, store):
    """脚本策略（知道所有同义词）：用来检验任务可解、奖励正确。返回 (final, n_search)。"""
    parts = []
    for t, g in zip(item["targets"], item["golds"]):
        best = None
        names = SYN[t] + SYN_HELDOUT[t]
        for q in names:
            for line in store.search(q).split("\n"):
                if "：" not in line:
                    continue
                k, rest = line.split("：", 1)
                if k not in names:
                    continue
                v, d = rest.rsplit("（记于", 1)
                if best is None or d > best[1]:
                    best = (v, d)
        parts.append(M.ATTRS[t]["ans"].format(v=best[0]) if best else M.ABSTAIN)
    return "".join(parts), sum(op == "search" for op, *_ in store.log)


def naive_answer(item, store):
    """只用属性原名查一次、取第一条：模拟「不会换说法、不看日期」的模型。"""
    parts = []
    for t in item["targets"]:
        res = store.search(t)
        line = res.split("\n")[0]
        if res == M.NOT_FOUND or "：" not in line:
            parts.append(M.ABSTAIN)
        else:
            parts.append(M.ATTRS[t]["ans"].format(v=line.split("：", 1)[1].rsplit("（记于", 1)[0]))
    return "".join(parts), len(item["targets"])


if __name__ == "__main__":
    rng = random.Random(0)
    items = [make_hard_item(rng) for _ in range(2000)]
    held = [make_hard_item(rng, split="test_heldout") for _ in range(2000)]
    def traj_score(it):
        return judge(it, oracle_trajectory(it)[-1]["content"])
    print(f"SFT示范(训练词表)  train {sum(map(traj_score, items))/2000:.3f}  heldout {sum(map(traj_score, held))/2000:.3f}")
    for name, pol in [("oracle", oracle_answer), ("naive", naive_answer)]:
        sc = [judge(it, pol(it, HardStore(it["entries"]))[0]) for it in items]
        print(f"{name:7s} 平均得分 {sum(sc)/len(sc):.3f}")
    abst = [judge(it, M.ABSTAIN) for it in items]
    print(f"{'abstain':7s} 平均得分 {sum(abst)/len(abst):.3f}")
    ex = items[3]
    print(json.dumps(ex, ensure_ascii=False, indent=1)[:900])
