"""memhard_v2.py —— 第二轮记忆 Agent 任务。和第一轮比改了四件事：

1. 真正的 held-out：记录用的类别名（键名）和用户问法各分成「训练池」和「留出池」，两池不相交。
   训练、SFT 示范、通过率筛题只用训练池；test_heldout 的目标记录 100% 用留出池的键名、问法也用留出池。
   第一轮的 test 和训练同分布，SFT 100% 只说明它背下了训练词表。
2. 留出池保证「可解」：每个留出键名都至少能被一个通用的短查询词检中（GENERIC 表，比如「住」「锻炼」「喵」），
   脚本自检时用三种规则策略给出上下界：
     oracle_generic   用 GENERIC 里的短词换着查       ← held-out 上应为 1.0（任务可解）
     oracle_trainlist 只会背训练池键名                ← held-out 上明显低于 1（背表不够）
     naive            只用属性原名查一次              ← 下界
3. 奖励拆成三项（TRL 会分别记日志）：答案分（逐属性部分分）、检索分（最新那条正确记录是否出现在工具返回里）、格式分。
4. 自带去重：同一个随机种子不会让测试题和训练题完全相同（按 user+记录 的哈希检查）。

检索仍是字符 Jaccard（相似度 ≥0.25 才返回，最多 3 条）。不依赖 memagent.py。
"""
import hashlib, json, random

ATTRS = {
    "城市": dict(vals=["北京", "上海", "杭州", "成都", "深圳", "南京", "武汉", "西安", "苏州", "厦门", "重庆", "长沙", "青岛", "天津", "广州", "昆明"],
               ans="你住在{v}。"),
    "公司": dict(vals=["腾讯", "阿里", "华为", "美团", "京东", "小米", "百度", "网易", "快手", "字节", "滴滴", "拼多多", "携程", "蔚来", "大疆", "联想"],
               ans="你在{v}上班。"),
    "猫的名字": dict(vals=["小白", "咪咪", "豆豆", "橘子", "花花", "球球", "年糕", "布丁", "可乐", "雪球", "团子", "芝麻", "奶茶", "汤圆", "糯米", "饼干"],
                 ans="你的猫叫{v}。"),
    "狗的名字": dict(vals=["旺财", "大黄", "来福", "豆包", "阿福", "小黑", "毛毛", "皮皮", "多多", "乐乐", "壮壮", "笨笨", "土豆", "馒头", "花卷", "包子"],
                 ans="你的狗叫{v}。"),
    "颜色": dict(vals=["红色", "蓝色", "绿色", "紫色", "黄色", "黑色", "白色", "粉色", "橙色", "灰色", "棕色", "青色", "金色", "银色", "米色", "藏青色"],
               ans="你最喜欢{v}。"),
    "水果": dict(vals=["苹果", "香蕉", "西瓜", "葡萄", "草莓", "芒果", "橙子", "桃子", "荔枝", "菠萝", "樱桃", "柚子", "榴莲", "蓝莓", "哈密瓜", "猕猴桃"],
               ans="你最喜欢吃{v}。"),
    "专业": dict(vals=["计算机", "数学", "物理", "金融", "法学", "医学", "化学", "历史", "建筑", "心理学", "经济学", "电子", "自动化", "统计", "生物", "哲学"],
               ans="你学的是{v}。"),
    "运动": dict(vals=["跑步", "游泳", "篮球", "羽毛球", "网球", "足球", "瑜伽", "爬山", "骑车", "滑雪", "乒乓球", "拳击", "攀岩", "举重", "排球", "跳绳"],
               ans="你喜欢{v}。"),
}
KEYS = list(ATTRS)

# 记录键名：训练池 / 留出池（不相交）
NAMES_TRAIN = {
    "城市": ["城市", "现居地", "住址", "居住城市", "所在城市", "定居城市"],
    "公司": ["公司", "工作单位", "雇主", "就职公司", "任职单位", "所在公司"],
    "猫的名字": ["猫的名字", "猫咪", "猫名", "爱猫的名字", "养的猫", "猫咪昵称"],
    "狗的名字": ["狗的名字", "狗狗", "狗名", "养的狗", "小狗昵称", "狗子"],
    "颜色": ["颜色", "最爱色", "喜欢的颜色", "偏好颜色", "最爱的颜色", "颜色偏好"],
    "水果": ["水果", "爱吃的", "喜欢的水果", "最爱水果", "水果偏好", "常吃的水果"],
    "专业": ["专业", "大学所学", "学科", "本科专业", "所学专业", "大学专业"],
    "运动": ["运动", "健身爱好", "喜欢的运动", "常做的运动", "运动爱好", "体育项目"],
}
NAMES_HELDOUT = {
    "城市": ["常住地点", "家所在的地方", "落户地"],
    "公司": ["供职企业", "现东家", "工作的地方"],
    "猫的名字": ["喵星人", "小猫叫啥", "喵主子"],
    "狗的名字": ["汪星人", "爱犬", "家犬称呼"],
    "颜色": ["心仪色彩", "钟情色调", "色系偏向"],
    "水果": ["鲜果口味", "解馋果品", "心水的果物"],
    "专业": ["主修方向", "当年读的系", "求学方向"],
    "运动": ["锻炼项目", "锻炼习惯", "健身方式"],
}
# 用户问法：训练池 / 留出池
ASK_TRAIN = {
    "城市": ["我住在哪个城市？", "我现在在哪儿生活？", "你还记得我住哪吗？"],
    "公司": ["我在哪家公司上班？", "我现在的工作单位是哪？", "我在哪儿工作？"],
    "猫的名字": ["我的猫叫什么名字？", "我家猫叫啥来着？", "我养的猫叫什么？"],
    "狗的名字": ["我的狗叫什么名字？", "我家小狗叫啥？", "我养的狗叫什么？"],
    "颜色": ["我最喜欢什么颜色？", "我最爱的颜色是什么？", "我偏爱哪种颜色？"],
    "水果": ["我最爱吃什么水果？", "我喜欢的水果是什么？", "我平时爱吃哪种水果？"],
    "专业": ["我大学学的什么专业？", "我是什么专业毕业的？", "我读的是哪个专业？"],
    "运动": ["我喜欢什么运动？", "我平时做什么运动？", "我最爱的运动是哪项？"],
}
ASK_HELDOUT = {
    "城市": ["我目前定居在哪座城？", "我家现在安在哪个城市？"],
    "公司": ["我目前供职于哪家企业？", "我现在给谁打工？"],
    "猫的名字": ["我家那只喵叫什么？", "你记得我的猫主子叫啥吗？"],
    "狗的名字": ["我家狗子大名是啥？", "我那只汪叫什么来着？"],
    "颜色": ["我钟意哪个色？", "哪种色彩最合我心意？"],
    "水果": ["我最馋哪种果子？", "哪样鲜果是我的心头好？"],
    "专业": ["我当年主修什么？", "我求学时念的是哪门？"],
    "运动": ["我平常怎么锻炼？", "我习惯靠什么健身？"],
}
# 通用短查询词：只给规则策略 oracle_generic 用，用来证明留出池可解；不进任何训练数据
GENERIC = {
    "城市": ["城市", "住", "居住地", "所在地", "家", "地址"],
    "公司": ["公司", "工作", "单位", "企业", "东家", "上班"],
    "猫的名字": ["猫", "猫的名字", "猫咪", "喵"],
    "狗的名字": ["狗", "狗的名字", "狗狗", "汪", "犬"],
    "颜色": ["颜色", "色", "色彩", "色调"],
    "水果": ["水果", "果", "果品"],
    "专业": ["专业", "学", "主修", "读的"],
    "运动": ["运动", "锻炼", "健身", "体育"],
}
CONFUSABLE = {"猫的名字": "狗的名字", "狗的名字": "猫的名字", "颜色": "水果", "水果": "颜色"}
TOPK, MIN_SIM = 3, 0.25
NOT_FOUND = "没有找到相关记忆"
ABSTAIN = "抱歉，你好像还没告诉过我。"
ABSTAIN_WORDS = ["没告诉过", "不知道", "不记得", "没有记录", "没有找到", "查不到", "没有相关"]

SYSTEM = (
    "你是一个有长期记忆的助手。记忆库是以前的你写下的，类别名不统一：同一件事可能用不同的词记录。"
    "同一件事可能有多条不同时间的记录，以最新日期的为准。"
    "回答用户关于以前的问题时，先用 memory_search 查询；查不到就换一个说法再查，可以试更短或意思相近的词；"
    "确认没有相关记录时，直接说你不知道。只回答被问到的事，每件事只说最新的值。"
)
TOOLS_SCHEMA = [{"type": "function", "function": {
    "name": "memory_search",
    "description": "按类别查询长期记忆，返回最相似的至多 3 条记录（带记录日期）",
    "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "要查的类别，如 城市；查不到时换个说法"}},
                   "required": ["query"]}}}]


def char_sim(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(1, len(A | B))


def all_names(t):
    return NAMES_TRAIN[t] + NAMES_HELDOUT[t]


class Store:
    def __init__(self, entries):
        self.entries = [tuple(e) for e in entries]
        self.log = []   # (query, result)

    def search(self, query):
        query = str(query).strip()
        scored = sorted(((char_sim(query, k), k, v, d) for k, v, d in self.entries), reverse=True)
        hits = [f"{k}：{v}（记于{d}）" for s, k, v, d in scored[:TOPK] if s >= MIN_SIM]
        res = "\n".join(hits) if hits else NOT_FOUND
        self.log.append((query, res))
        return res


def _date(rng, lo=2023, hi=2026):
    y = rng.randint(lo, hi)
    return f"{y}-{rng.randint(1, 10 if y == 2026 else 12):02d}"


def make_item(rng, split="train", p_two=0.5, p_unknown=0.2, p_stale=0.4, n_distract=(6, 14)):
    """split ∈ train / test_id / test_heldout。返回 dict(user, entries, targets, golds, split)。golds[i]=None 表示应拒答。"""
    held = split == "test_heldout"
    def target_name(t):
        return rng.choice(NAMES_HELDOUT[t] if held else NAMES_TRAIN[t])
    two = rng.random() < p_two
    targets = rng.sample(KEYS, 2 if two else 1)
    unknown = (not two) and rng.random() < p_unknown
    entries, golds = [], []
    for t in targets:
        vals = ATTRS[t]["vals"]
        if unknown:
            golds.append(None)
            sib = CONFUSABLE.get(t)
            if sib:
                entries.append((rng.choice(NAMES_HELDOUT[sib] if held else NAMES_TRAIN[sib]), rng.choice(ATTRS[sib]["vals"]), _date(rng)))
            continue
        new_v = rng.choice(vals)
        if rng.random() < p_stale:   # 新旧两条用同一个键名：一次检中就能看到两条，考的是「按日期取新」
            old_v = rng.choice([v for v in vals if v != new_v])
            y_old = rng.randint(2023, 2024)
            nm = target_name(t)
            entries.append((nm, old_v, f"{y_old}-{rng.randint(1, 12):02d}"))
            entries.append((nm, new_v, _date(rng, y_old + 1, 2026)))
        else:
            entries.append((target_name(t), new_v, _date(rng)))
        golds.append(new_v)
    others = [k for k in KEYS if k not in targets and not (unknown and k == CONFUSABLE.get(targets[0]))]
    for k in rng.sample(others, min(len(others), rng.randint(*n_distract) // 2)):
        for _ in range(rng.choice([1, 1, 2])):
            entries.append((rng.choice(NAMES_TRAIN[k]), rng.choice(ATTRS[k]["vals"]), _date(rng)))
    rng.shuffle(entries)
    asks = ASK_HELDOUT if held else ASK_TRAIN
    qs = [rng.choice(asks[t]) for t in targets]
    user = qs[0] if len(qs) == 1 else qs[0].rstrip("？?") + "？还有，" + qs[1]
    return dict(user=user, entries=entries, targets=targets, golds=golds, split=split)


def signature(item):
    return hashlib.md5(json.dumps([item["user"], sorted(map(list, item["entries"]))], ensure_ascii=False).encode()).hexdigest()


SPLIT_SEEDS = {"train": 1000, "sft": 2000, "test_id": 777, "test_heldout": 778}


def make_split(split, n, seed=None, exclude=None):
    """按 split 生成 n 道题。exclude：要避开的题目签名集合（测试集用它排除和训练集重复的题）。"""
    gen = "train" if split == "sft" else split
    rng = random.Random(SPLIT_SEEDS[split] if seed is None else seed)
    out, seen = [], set(exclude or ())
    while len(out) < n:
        it = make_item(rng, gen)
        s = signature(it)
        if s in seen:
            continue
        seen.add(s); out.append(it)
    return out


def newest_record(item, t, g):
    """返回目标属性最新那条记录在工具结果里的字符串形式。"""
    names = set(all_names(t))
    best = None
    for k, v, d in item["entries"]:
        if k in names and v == g and (best is None or d > best[2]):
            best = (k, v, d)
    return f"{best[0]}：{best[1]}（记于{best[2]}）" if best else None


def judge(item, final):
    """答案分：逐个目标打分取平均。拒答题：没说出任何候选值（含易混兄弟属性的值）且表达了不知道。"""
    final = final or ""
    scores = []
    for i, (t, g) in enumerate(zip(item["targets"], item["golds"])):
        vals = ATTRS[t]["vals"]
        text = final
        for j, g2 in enumerate(item["golds"]):   # 组合题先去掉另一个属性的答案，避免「拼多多」里的「多多」被当成狗名
            if j != i and g2:
                text = text.replace(g2, "")
        mentioned = [v for v in vals if v in text]
        if g is None:
            sib = CONFUSABLE.get(t)
            leaked = bool(mentioned) or (sib and any(v in text for v in ATTRS[sib]["vals"]))
            scores.append(float((not leaked) and any(w in text for w in ABSTAIN_WORDS)))
        else:
            scores.append(float(g in text and all(v == g or v in g for v in mentioned)))
    return sum(scores) / len(scores)


def retrieval_score(item, log):
    """检索分：每个有答案的目标，最新正确记录是否出现在某次工具返回里；拒答目标：至少换过 2 个不同查询词才放弃。"""
    results = "\n".join(r for _, r in log)
    n_distinct = len({q for q, _ in log})
    sc = []
    for t, g in zip(item["targets"], item["golds"]):
        if g is None:
            sc.append(float(n_distinct >= 2))
        else:
            rec = newest_record(item, t, g)
            sc.append(float(rec is not None and rec in results))
    return sum(sc) / len(sc)


def format_score(final, n_search, max_search=6):
    final = final or ""
    ok = bool(final.strip()) and "<tool_call>" not in final and "</tool_call>" not in final and len(final) <= 200 and n_search <= max_search
    return float(ok)


REWARD_WEIGHTS = {"answer": 0.7, "retrieval": 0.2, "format": 0.1}


def total_reward(item, final, log):
    return (REWARD_WEIGHTS["answer"] * judge(item, final) + REWARD_WEIGHTS["retrieval"] * retrieval_score(item, log)
            + REWARD_WEIGHTS["format"] * format_score(final, len(log)))


def to_row(item, system=SYSTEM):
    return dict(prompt=[{"role": "system", "content": system}, {"role": "user", "content": item["user"]}],
                user=item["user"], entries=json.dumps(item["entries"], ensure_ascii=False),
                targets=json.dumps(item["targets"], ensure_ascii=False), golds=json.dumps(item["golds"], ensure_ascii=False))


def row_to_item(row):
    return dict(user=row["user"], entries=json.loads(row["entries"]), targets=json.loads(row["targets"]),
                golds=json.loads(row["golds"]))


class MemoryEnv:
    """TRL GRPOTrainer 的 environment_factory：每条 rollout 一个实例，reset 收到数据集这一行的所有列。"""

    def reset(self, user, entries, targets, golds, **kwargs):
        self.item = dict(user=user, entries=json.loads(entries), targets=json.loads(targets), golds=json.loads(golds))
        self.store = Store(self.item["entries"])
        return None

    def memory_search(self, query: str) -> str:
        """按类别查询长期记忆，返回最相似的至多 3 条记录（带记录日期）

        Args:
            query: 要查的类别，如 城市；查不到时换个说法
        """
        return self.store.search(query)


def _best(store, t, queries, accept):
    best = None
    for q in queries:
        for line in store.search(q).split("\n"):
            if "：" not in line:
                continue
            k, rest = line.split("：", 1)
            if k not in accept:
                continue
            v, d = rest.rsplit("（记于", 1)
            if best is None or d > best[1]:
                best = (v, d)
        if best:
            break
    return best


def oracle(item, kind):
    """规则策略：generic=用 GENERIC 短词换着查；trainlist=只会训练池键名；naive=只用属性原名查一次。返回 (final, log)。"""
    store = Store(item["entries"])
    parts = []
    for t in item["targets"]:
        if kind == "generic":
            best = _best(store, t, GENERIC[t], set(all_names(t)))
        elif kind == "trainlist":
            best = _best(store, t, NAMES_TRAIN[t], set(all_names(t)))
        else:
            res = store.search(t).split("\n")[0]
            best = None if "：" not in res else tuple(res.split("：", 1)[1].rsplit("（记于", 1))
        parts.append(ATTRS[t]["ans"].format(v=best[0]) if best else ABSTAIN)
    return "".join(parts), store.log


def demo_trajectory(item, rng):
    """SFT 示范：只用训练池键名，按随机顺序换说法查到为止（不是固定顺序，避免背出一张固定查询表）。
    返回不含 system 的 messages。在 held-out 上它会失败：这是「背训练词表」的对照组。"""
    store = Store(item["entries"])
    msgs = [{"role": "user", "content": item["user"]}]
    finals = []
    for t in item["targets"]:
        order = NAMES_TRAIN[t][:]
        rng.shuffle(order)
        best = None
        for q in order:
            res = store.search(q)
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"type": "function", "function": {"name": "memory_search", "arguments": {"query": q}}}]})
            msgs.append({"role": "tool", "name": "memory_search", "content": res})
            for line in res.split("\n"):
                if "：" in line and line.split("：", 1)[0] in NAMES_TRAIN[t]:
                    v, d = line.split("：", 1)[1].rsplit("（记于", 1)
                    if best is None or d > best[1]:
                        best = (v, d)
            if best:
                break
        finals.append(ATTRS[t]["ans"].format(v=best[0]) if best else ABSTAIN)
    msgs.append({"role": "assistant", "content": "".join(finals)})
    return msgs


def selfcheck(n=2000):
    """打印三种规则策略在三个分割上的答案分和总奖励；任务设计有问题会直接 assert 失败。"""
    for t in KEYS:   # 词表互斥检查
        assert not set(NAMES_TRAIN[t]) & set(NAMES_HELDOUT[t]), t
        for k in KEYS:
            if k != t:
                assert not set(all_names(t)) & set(all_names(k)), (t, k)
        assert not set(ASK_TRAIN[t]) & set(ASK_HELDOUT[t]), t
        for h in NAMES_HELDOUT[t]:   # 每个留出键名都要能被某个通用短词检中
            assert any(char_sim(q, h) >= MIN_SIM for q in GENERIC[t]), (t, h)
        for g in GENERIC[t]:         # 通用词不能直接等于训练池键名之外的留出键名
            assert g not in NAMES_HELDOUT[t], (t, g)
    train = make_split("train", n)
    tr_sig = {signature(x) for x in train}
    res = {}
    for split in ["train", "test_id", "test_heldout"]:
        items = train if split == "train" else make_split(split, n, exclude=tr_sig)
        assert split == "train" or not ({signature(x) for x in items} & tr_sig)
        row = {}
        for kind in ["generic", "trainlist", "naive"]:
            a = r = 0.0
            for it in items:
                final, log = oracle(it, kind)
                a += judge(it, final); r += total_reward(it, final, log)
            row[kind] = (round(a / n, 3), round(r / n, 3))
        drng = random.Random(0)
        row["sft_demo"] = round(sum(judge(it, demo_trajectory(it, drng)[-1]["content"]) for it in items) / n, 3)
        row["abstain_only"] = round(sum(judge(it, ABSTAIN) for it in items) / n, 3)
        res[split] = row
        print(f"{split:13s} (答案分, 总奖励)  generic {row['generic']}  trainlist {row['trainlist']}  naive {row['naive']}  "
              f"SFT示范 {row['sft_demo']}  只会拒答 {row['abstain_only']}")
    assert res["test_heldout"]["generic"][0] > 0.99, "留出池不可解"
    assert res["test_heldout"]["trainlist"][0] < res["test_id"]["trainlist"][0] - 0.15, "留出池太容易，背表就能解"
    return res


if __name__ == "__main__":
    selfcheck()
    ex = make_split("test_heldout", 3)[1]
    print(json.dumps(ex, ensure_ascii=False))
    print(oracle(ex, "generic"))
