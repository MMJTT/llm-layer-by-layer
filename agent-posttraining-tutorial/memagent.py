"""memagent.py —— 「会读写长期记忆的 Agent」后训练教程的公共代码。

内容：
  1. 玩具记忆任务：属性/取值、事实陈述、提问、闲聊、更新（覆盖旧值）
  2. 记忆库 MemoryStore 和两个工具 memory_write / memory_search
  3. 多轮会话（episode）生成器：写入会话 + 查询会话，记忆库跨会话保留
  4. tokenizer（MiniMind 的 tokenizer.json + Qwen2.5 的 chat template）与小号 Qwen2 模型
  5. 按「段」拼 token 的渲染函数（token-in / token-out，同时给出 loss mask）
  6. 解析工具调用、多轮 rollout、奖励函数、评测
所有 notebook 都 import 这个文件；教程里会逐段讲解它。
"""
import json, math, random, re, os, time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# 1. 玩具世界：用户的个人信息
# ---------------------------------------------------------------------------
# 每个属性（key）有：陈述模板、更新模板、提问模板、回答模板、取值池
ATTRS = {
    "城市": dict(
        say=["我住在{v}。", "我现在在{v}生活。", "我家在{v}。"],
        update=["我搬家了，现在住在{v}。", "我已经搬到{v}了。"],
        ask=["我住在哪个城市？", "我现在在哪儿生活？", "你还记得我住哪吗？"],
        ans="你住在{v}。",
        vals=["北京", "上海", "杭州", "成都", "深圳", "南京", "武汉", "西安", "苏州", "厦门", "重庆", "长沙", "青岛", "天津", "广州", "昆明"]),
    "公司": dict(
        say=["我在{v}上班。", "我的工作单位是{v}。"],
        update=["我跳槽了，现在在{v}上班。", "我换工作了，去了{v}。"],
        ask=["我在哪家公司上班？", "我现在的工作单位是哪？"],
        ans="你在{v}上班。",
        vals=["腾讯", "阿里", "华为", "美团", "京东", "小米", "百度", "网易", "快手", "字节", "滴滴", "拼多多", "携程", "蔚来", "大疆", "联想"]),
    "猫的名字": dict(
        say=["我的猫叫{v}。", "我家猫咪的名字是{v}。"],
        update=["我给猫改名了，现在叫{v}。"],
        ask=["我的猫叫什么名字？", "我家猫叫啥来着？"],
        ans="你的猫叫{v}。",
        vals=["小白", "咪咪", "豆豆", "橘子", "花花", "球球", "年糕", "布丁", "可乐", "雪球", "团子", "芝麻", "奶茶", "汤圆", "糯米", "饼干"]),
    "狗的名字": dict(
        say=["我的狗叫{v}。", "我家小狗名字是{v}。"],
        update=["我给狗改名了，现在叫{v}。"],
        ask=["我的狗叫什么名字？", "我家小狗叫啥？"],
        ans="你的狗叫{v}。",
        vals=["旺财", "大黄", "来福", "豆包", "阿福", "小黑", "毛毛", "皮皮", "多多", "乐乐", "壮壮", "笨笨", "土豆", "馒头", "花卷", "包子"]),
    "颜色": dict(
        say=["我最喜欢的颜色是{v}。", "我最爱{v}。"],
        update=["我现在更喜欢{v}了。"],
        ask=["我最喜欢什么颜色？", "我最爱的颜色是什么？"],
        ans="你最喜欢{v}。",
        vals=["红色", "蓝色", "绿色", "紫色", "黄色", "黑色", "白色", "粉色", "橙色", "灰色", "棕色", "青色", "金色", "银色", "米色", "藏青色"]),
    "水果": dict(
        say=["我最喜欢吃{v}。", "我最爱的水果是{v}。"],
        update=["我现在最爱吃{v}了。"],
        ask=["我最喜欢吃什么水果？", "我最爱的水果是什么？"],
        ans="你最喜欢吃{v}。",
        vals=["苹果", "香蕉", "西瓜", "葡萄", "草莓", "芒果", "橙子", "桃子", "荔枝", "菠萝", "樱桃", "柚子", "榴莲", "蓝莓", "哈密瓜", "猕猴桃"]),
    "专业": dict(
        say=["我大学学的是{v}。", "我的专业是{v}。"],
        update=["我转专业了，现在学{v}。"],
        ask=["我学的是什么专业？", "我大学读的什么？"],
        ans="你学的是{v}。",
        vals=["计算机", "数学", "物理", "金融", "法学", "医学", "化学", "历史", "建筑", "心理学", "经济学", "电子", "自动化", "统计", "生物", "哲学"]),
    "运动": dict(
        say=["我平时最爱的运动是{v}。", "我经常{v}。"],
        update=["最近我改成{v}了。"],
        ask=["我平时喜欢什么运动？", "我最爱的运动是什么？"],
        ans="你喜欢{v}。",
        vals=["跑步", "游泳", "篮球", "羽毛球", "网球", "足球", "瑜伽", "爬山", "骑车", "滑雪", "乒乓球", "拳击", "攀岩", "健身", "排球", "跳绳"]),
}
KEYS = list(ATTRS)
CHITCHAT = ["今天天气不错。", "最近有点累。", "哈哈，好的。", "周末想出去走走。", "刚吃完饭。",
            "这周工作好忙。", "你好呀。", "晚上想看个电影。", "外面在下雨。", "早上起晚了。"]
ACK_WRITE = "好的，我记住了。"
ACK_CHAT = "嗯嗯，我明白了。"
NOT_FOUND = "没有找到相关记忆"
ABSTAIN = "抱歉，你好像还没告诉过我。"

# 训练和测试用同一个取值池：我们的小模型从零训练，没见过的字对它来说 embedding 是随机的，根本抄不出来。
# 测试集的泛化体现在：新的随机组合、多段会话串起来（训练时只见过单段）、中途更新。
def split_vals(split):
    return {k: list(a["vals"]) for k, a in ATTRS.items()}

SYSTEM = ("你是一个有长期记忆的助手。每段对话开始时你看不到以前的对话，只能用工具读写记忆库。"
          "用户说出关于自己的事实时，用 memory_write 保存；用户问以前说过的事，先用 memory_search 查，再回答；查不到就说不知道。")

# ---------------------------------------------------------------------------
# 2. 记忆库与工具
# ---------------------------------------------------------------------------
def char_sim(a, b):
    """两个短字符串的字符 Jaccard 相似度，充当最简陋的“语义检索”。"""
    A, B = set(a), set(b)
    return len(A & B) / max(1, len(A | B))

class MemoryStore:
    """key-value 记忆库。写入同一个 key 会覆盖旧值（处理“搬家了”这类更新）。"""
    def __init__(self, data=None):
        self.data = dict(data or {})
        self.log = []                      # 记录每次工具调用，奖励函数会用到

    def write(self, key, value):
        key, value = str(key).strip(), str(value).strip()
        self.log.append(("write", key, value))
        if not key or not value:
            return "写入失败：key 和 value 不能为空"
        self.data[key] = value
        return "已保存"

    def search(self, query):
        query = str(query).strip()
        self.log.append(("search", query, None))
        if not self.data:
            return NOT_FOUND
        best = max(self.data, key=lambda k: char_sim(query, k))
        if char_sim(query, best) < 0.5:
            return NOT_FOUND
        return f"{best}：{self.data[best]}"

# 两个工具的“函数签名”。TRL / transformers 会从类型注解和 docstring 自动生成 JSON schema
def memory_write(key: str, value: str) -> str:
    """保存一条关于用户的长期记忆

    Args:
        key: 记忆的类别，如 城市
        value: 具体内容，如 杭州
    """
    raise NotImplementedError  # 真正执行时用 MemoryStore；这里只用来生成 schema

def memory_search(query: str) -> str:
    """按类别查询长期记忆

    Args:
        query: 要查的类别，如 城市
    """
    raise NotImplementedError

def tool_schemas():
    from transformers.utils import get_json_schema
    # 顺序按函数名字母序：TRL 从环境类收集方法时用 inspect.getmembers，也是字母序。两边必须一字不差
    return [get_json_schema(memory_search), get_json_schema(memory_write)]

def execute_tool(store, call):
    """call = {"name":..., "arguments":{...}}，返回工具输出字符串。"""
    name, args = call.get("name"), call.get("arguments", {})
    try:
        if name == "memory_write":
            return store.write(args["key"], args["value"])
        if name == "memory_search":
            return store.search(args["query"])
        return f"未知工具：{name}"
    except Exception as e:  # 参数缺失等
        return f"工具调用出错：{type(e).__name__}"

# ---------------------------------------------------------------------------
# 3. 会话 / episode 生成
# ---------------------------------------------------------------------------
@dataclass
class Session:
    kind: str                    # "write" 或 "read"
    user: str
    facts: list = field(default_factory=list)   # write：[(key, value)]，本段应写入的事实（按出现顺序）
    key: str = None              # read：问的是哪个属性
    gold: str = None             # read：正确答案（None 表示用户从没说过，应拒答）

def make_write_session(rng, vals, n_facts=None, keys=None, update=False):
    n_facts = rng.choice([0, 1, 1, 2, 2, 3]) if n_facts is None else n_facts
    keys = keys or rng.sample(KEYS, n_facts)
    parts, facts = [], []
    for k in keys:
        v = rng.choice(vals[k])
        tpl = rng.choice(ATTRS[k]["update"] if update else ATTRS[k]["say"])
        parts.append(tpl.format(v=v)); facts.append((k, v))
    n_chat = rng.choice([0, 1]) if parts else rng.choice([1, 2])
    for _ in range(n_chat):
        parts.insert(rng.randint(0, len(parts)), rng.choice(CHITCHAT))
    return Session("write", "".join(parts), facts=facts)

def make_read_session(rng, key, gold):
    return Session("read", rng.choice(ATTRS[key]["ask"]), key=key, gold=gold)

def make_episode(rng, split="train", n_write=2, n_read=3, p_update=0.5, p_unknown=0.2):
    """一个 episode = 若干写入会话 + 若干查询会话，记忆库在会话之间保留。
    其中可能有「更新」：后面的会话改了前面说过的事实，正确答案是最新值。"""
    vals = split_vals(split)
    sessions, truth = [], {}
    for i in range(n_write):
        if i > 0 and truth and rng.random() < p_update:
            k = rng.choice(list(truth))
            cand = [v for v in vals[k] if v != truth[k]]
            v = rng.choice(cand)
            s = Session("write", rng.choice(ATTRS[k]["update"]).format(v=v), facts=[(k, v)])
        else:
            free = [k for k in KEYS if k not in truth]
            s = make_write_session(rng, vals, n_facts=rng.choice([1, 2]), keys=None)
            s.facts = [(k, v) for k, v in s.facts]
        for k, v in s.facts:
            truth[k] = v
        sessions.append(s)
    reads = []
    for _ in range(n_read):
        if truth and rng.random() > p_unknown:
            k = rng.choice(list(truth)); reads.append(make_read_session(rng, k, truth[k]))
        else:
            unk = [k for k in KEYS if k not in truth]
            k = rng.choice(unk); reads.append(make_read_session(rng, k, None))
    return sessions + reads, truth

def make_read_store(rng, split, key, has_answer=True, n_distract=None):
    """单独训练“查询会话”时，给记忆库预先放一些条目：目标条目（或没有）+ 干扰条目。"""
    vals = split_vals(split)
    others = [k for k in KEYS if k != key]
    n_distract = rng.randint(0, 3) if n_distract is None else n_distract
    store = {k: rng.choice(vals[k]) for k in rng.sample(others, n_distract)}
    gold = None
    if has_answer:
        gold = rng.choice(vals[key]); store[key] = gold
    items = list(store.items()); rng.shuffle(items)
    return dict(items), gold

# 示范（oracle）策略：给 SFT 造数据
def oracle_turns(sess, store):
    """返回一段会话里 assistant 应该说的话：[(assistant_text, tool_calls)]，以及执行后的工具输出。
    assistant_text 是要训练的原文（含 <tool_call> 块），tool_calls 用于执行。"""
    if sess.kind == "write":
        if not sess.facts:
            return [(ACK_CHAT, [])]
        calls = [{"name": "memory_write", "arguments": {"key": k, "value": v}} for k, v in sess.facts]
        return [(render_calls(calls), calls), (ACK_WRITE, [])]
    calls = [{"name": "memory_search", "arguments": {"query": sess.key}}]
    res = store.search(sess.key)  # 只看，不改（search 会写日志，无妨）
    if res == NOT_FOUND or res.split("：", 1)[0] != sess.key:   # 模糊检索可能返回别的 key，要核对
        final = ABSTAIN
    else:
        final = ATTRS[sess.key]["ans"].format(v=res.split("：", 1)[1])
    return [(render_calls(calls), calls), (final, [])]

# ---------------------------------------------------------------------------
# 4. tokenizer 与模型
# ---------------------------------------------------------------------------
# 精简版 Qwen2.5 模板：和官方模板只有一处不同——system 里的工具说明从完整 JSON schema（约 380 token）
# 压缩成每个工具一行中文（约 60 token）。工具调用和工具返回的格式（<tool_call> JSON、user 轮里的 <tool_response>）
# 与官方逐字一致。这样 prompt 短了 3 倍多，CPU 上的训练和生成也快 3 倍多。
# 另外加了 {% generation %} 标记（TRL 的 SFT 靠它算 assistant_only_loss），不影响渲染结果。
# 真实模型请直接用它自带的模板（第 4、5 章）。
COMPACT_TEMPLATE = (
    "{%- if tools %}"
    "{{- '<|im_start|>system\\n' }}"
    "{%- if messages[0]['role'] == 'system' %}{{- messages[0]['content'] }}{%- endif %}"
    "{{- '\\n\\n# 工具\\n' }}"
    "{%- for tool in tools %}{%- set f = tool.function if tool.function is defined else tool %}"
    "{{- '- ' + f.name + '：' + f.description + '。参数：' }}"
    "{%- set ns = namespace(first=true) %}"
    "{%- for p, s in f.parameters.properties.items() %}{%- if s is mapping %}"
    "{%- if not ns.first %}{{- '，' }}{%- endif %}{{- p + '（' + s.description + '）' }}{%- set ns.first = false %}"
    "{%- endif %}{%- endfor %}"
    "{{- '\\n' }}"
    "{%- endfor %}"
    "{{- '调用格式：<tool_call>\\n{\"name\": 工具名, \"arguments\": {参数}}\\n</tool_call><|im_end|>\\n' }}"
    "{%- else %}"
    "{%- if messages[0]['role'] == 'system' %}{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}{%- endif %}"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{%- if (message.role == 'user') or (message.role == 'system' and not loop.first) %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}"
    "{%- elif message.role == 'assistant' %}"
    "{{- '<|im_start|>assistant\\n' }}{%- generation %}"
    "{%- if not message.tool_calls %}{{- message.content + '<|im_end|>' }}"
    "{%- else %}"
    "{%- if message.content %}{{- message.content }}{%- endif %}"
    "{%- for tool_call in message.tool_calls %}{%- if tool_call.function is defined %}{%- set tool_call = tool_call.function %}{%- endif %}"
    "{%- if message.content or not loop.first %}{{- '\\n' }}{%- endif %}"
    "{{- '<tool_call>\\n{\"name\": \"' }}{{- tool_call.name }}{{- '\", \"arguments\": ' }}{{- tool_call.arguments | tojson }}{{- '}\\n</tool_call>' }}"
    "{%- endfor %}{{- '<|im_end|>' }}"
    "{%- endif %}{%- endgeneration %}{{- '\\n' }}"
    "{%- elif message.role == 'tool' %}"
    "{%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != 'tool') %}{{- '<|im_start|>user' }}{%- endif %}"
    "{{- '\\n<tool_response>\\n' }}{{- message.content }}{{- '\\n</tool_response>' }}"
    "{%- if loop.last or (messages[loop.index0 + 1].role != 'tool') %}{{- '<|im_end|>\\n' }}{%- endif %}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)

def load_tokenizer(official_template=False):
    """MiniMind 的 6400 词表 BPE tokenizer + Qwen2.5 风格的 chat template。
    official_template=True 用 TRL 自带的官方 Qwen2.5 模板（工具说明是完整 JSON schema，prompt 长约 490 token）；
    默认用上面的精简模板（约 150 token）。两者生成的工具调用格式完全一样。"""
    from transformers import PreTrainedTokenizerFast
    from trl.chat_template_utils import qwen2_5_chat_template, qwen3_template
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(HERE, "tokenizer.json"))
    tok.add_special_tokens({"pad_token": "<|endoftext|>", "eos_token": "<|im_end|>", "bos_token": "<|im_start|>"})
    tok.chat_template = qwen2_5_chat_template if official_template else COMPACT_TEMPLATE
    # 告诉 transformers / TRL 怎么从模型输出里解析工具调用（Qwen2.5 和 Qwen3 的工具调用格式相同，TRL 内部也是这么对应的）
    tok.response_template = qwen3_template
    tok.padding_side = "left"
    return tok

def make_model(tok, hidden=256, layers=4, heads=4, kv_heads=2, seed=0):
    """小号 Qwen2：结构和 Qwen2.5-0.5B 完全一样（RMSNorm、RoPE、GQA、SwiGLU），只是窄、浅。"""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=hidden, intermediate_size=hidden * 8 // 3 // 64 * 64 + 64,
                      num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv_heads,
                      max_position_embeddings=1024, tie_word_embeddings=True, rope_theta=10000.0,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return Qwen2ForCausalLM(cfg)

def n_params(m):
    return sum(p.numel() for p in m.parameters())

# ---------------------------------------------------------------------------
# 5. 渲染：按段拼 token（和 Qwen2.5 模板逐字一致），同时产出 loss mask
# ---------------------------------------------------------------------------
_PREFIX_CACHE = {}
def prompt_prefix(tok, user, short=False):
    """system + tools + 第一条 user + '<|im_start|>assistant\\n'，与 apply_chat_template(..., add_generation_prompt=True) 一致。
    short=True：只有 user 一轮，不带 system 和工具说明（只在“造小基座”那一步用，见第 2 章）。"""
    if short:
        return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tools=tool_schemas_cached(), tokenize=False, add_generation_prompt=True)

_SCHEMAS = None
def tool_schemas_cached():
    global _SCHEMAS
    if _SCHEMAS is None:
        _SCHEMAS = tool_schemas()
    return _SCHEMAS

def render_calls(calls):
    """把工具调用写成 Qwen2.5 的格式（与模板里 tojson 的输出一致）。"""
    return "\n".join('<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>' % (c["name"], json.dumps(c["arguments"], ensure_ascii=False))
                     for c in calls)

def tool_block(results):
    """assistant 发出工具调用并以 <|im_end|> 结束后，环境要追加的文本（直到下一个 assistant 开头）。"""
    body = "".join("\n<tool_response>\n%s\n</tool_response>" % r for r in results)
    return "\n<|im_start|>user" + body + "<|im_end|>\n<|im_start|>assistant\n"

def enc(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"]

# ---------------------------------------------------------------------------
# 6. 解析工具调用
# ---------------------------------------------------------------------------
CALL_RE = re.compile(r"<tool_call>\s*(.+?)\s*</tool_call>", re.S)
def parse_assistant(text):
    """返回 (content, calls, ok)。ok=False 表示格式坏了（JSON 解析失败、标签不闭合等）。"""
    text = text.replace("<|im_end|>", "")
    calls, ok = [], True
    for m in CALL_RE.finditer(text):
        try:
            c = json.loads(m.group(1))
            if not isinstance(c, dict) or "name" not in c or not isinstance(c.get("arguments"), dict):
                ok = False; continue
            calls.append(c)
        except Exception:
            ok = False
    if text.count("<tool_call>") != text.count("</tool_call>"):
        ok = False
    content = CALL_RE.sub("", text).strip()
    return content, calls, ok

# ---------------------------------------------------------------------------
# 7. SFT 样本：按段拼 token，assistant 段 mask=1，其余（system/user/工具输出）mask=0
# ---------------------------------------------------------------------------
def build_sft_example(tok, sess, store, short=False):
    """返回 (input_ids, loss_mask)。store 会被就地修改（执行 oracle 的工具调用）。"""
    ids, mask = [], []
    def add(text, m):
        t = enc(tok, text); ids.extend(t); mask.extend([m] * len(t))
    add(prompt_prefix(tok, sess.user, short), 0)
    turns = oracle_turns(sess, store)
    for text, calls in turns:
        add(text + "<|im_end|>", 1)
        if calls:
            add(tool_block([execute_tool(store, c) for c in calls]), 0)
    return ids, mask

def sample_train_session(rng, split="train", p_read=0.5, p_unknown=0.2):
    """训练用的单段会话：一半写入会话（空记忆库），一半查询会话（预置记忆库，p_unknown 的比例查不到）。"""
    if rng.random() < p_read:
        key = rng.choice(KEYS)
        data, gold = make_read_store(rng, split, key, has_answer=rng.random() > p_unknown)
        return make_read_session(rng, key, gold), MemoryStore(data)
    vals = split_vals(split)
    if rng.random() < 0.25:   # 更新语句也要会写
        k = rng.choice(KEYS); v = rng.choice(vals[k])
        return Session("write", rng.choice(ATTRS[k]["update"]).format(v=v), facts=[(k, v)]), MemoryStore()
    return make_write_session(rng, vals), MemoryStore()

# ---------------------------------------------------------------------------
# 8. 多轮 rollout：生成 → 解析工具调用 → 执行 → 拼上工具输出 → 继续生成
# ---------------------------------------------------------------------------
@dataclass
class Traj:
    sess: Session
    store: MemoryStore
    prompt_len: int = 0
    ids: list = field(default_factory=list)       # prompt + completion（含工具输出）的完整 token
    mask: list = field(default_factory=list)      # 与 ids[prompt_len:] 等长：1=模型生成，0=工具输出
    texts: list = field(default_factory=list)     # 每一轮 assistant 生成的原文
    final: str = ""                               # 最后一轮（不含工具调用）的回复
    format_ok: bool = True
    truncated: bool = False
    n_turns: int = 0
    done: bool = False

@torch.no_grad()
def rollout(model, tok, items, temperature=1.0, max_new=160, max_turns=3, greedy=False, short=False):
    """items: [(Session, MemoryStore)]。返回 Traj 列表。批量生成，每轮只对没结束的样本继续生成。"""
    model.eval()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    trajs = []
    for sess, store in items:
        p = enc(tok, prompt_prefix(tok, sess.user, short))
        trajs.append(Traj(sess, store, prompt_len=len(p), ids=list(p)))
    for turn in range(max_turns):
        act = [t for t in trajs if not t.done]
        if not act:
            break
        L = max(len(t.ids) for t in act)
        inp = torch.full((len(act), L), tok.pad_token_id); att = torch.zeros((len(act), L), dtype=torch.long)
        for i, t in enumerate(act):
            inp[i, L - len(t.ids):] = torch.tensor(t.ids); att[i, L - len(t.ids):] = 1
        out = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new,
                             do_sample=not greedy, temperature=temperature if not greedy else None,
                             top_k=0 if not greedy else None, top_p=1.0 if not greedy else None,
                             eos_token_id=im_end, pad_token_id=tok.pad_token_id)
        new = out[:, L:].tolist()
        for t, g in zip(act, new):
            if im_end in g:
                g = g[: g.index(im_end) + 1]
            else:
                t.truncated = True
            g = [x for x in g if x != tok.pad_token_id] if not t.truncated else g
            t.ids += g; t.mask += [1] * len(g); t.n_turns += 1
            text = tok.decode(g, skip_special_tokens=False)
            t.texts.append(text)
            content, calls, ok = parse_assistant(text)
            t.format_ok &= ok and not t.truncated
            if t.truncated:
                t.done = True; t.final = content; continue
            if calls and turn < max_turns - 1:
                res = [execute_tool(t.store, c) for c in calls]
                tb = enc(tok, tool_block(res))
                t.ids += tb; t.mask += [0] * len(tb)
            else:
                t.final = content
                if calls:                # 最后一轮还在调工具 → 没给出回答
                    t.format_ok = False
                t.done = True
    for t in trajs:
        if not t.done:
            t.done = True
    return trajs

# ---------------------------------------------------------------------------
# 9. 奖励
# ---------------------------------------------------------------------------
def write_f1(sess, store_log):
    """写入会话：模型这次写入的 (key,value) 和应写入事实的 F1。一句闲聊都没写、本来也没有事实 → 1。"""
    gold = set(sess.facts)
    pred = set((k, v) for op, k, v in store_log if op == "write")
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0
    tp = len(gold & pred)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)

def answer_correct(sess, final):
    vals = ATTRS[sess.key]["vals"]
    mentioned = [v for v in vals if v in final]
    if sess.gold is None:
        return float(not mentioned and any(w in final for w in ["没告诉过", "不知道", "不记得"]))
    # 要求说出正确值，并且没有同时说出别的候选值（防止“把所有城市都念一遍”）
    return float(sess.gold in final and all(v == sess.gold or v in sess.gold for v in mentioned))

def reward_components(t, mem_bonus=0.0):
    """返回各分项。task∈[0,1]，format∈{0,-1}，mem 是可选的过程奖励（演示 reward hacking 用）。"""
    log = t.store.log
    if t.sess.kind == "write":
        task = write_f1(t.sess, log)
        mem = 0.0
    else:
        task = answer_correct(t.sess, t.final)
        n_search = sum(op == "search" for op, *_ in log)
        mem = mem_bonus * n_search          # 故意不封顶：搜得越多奖励越多 → 会被钻空子
    fmt = 0.0 if t.format_ok else -1.0
    return dict(task=task, format=fmt, mem=mem, total=task + 0.5 * fmt + mem)

# ---------------------------------------------------------------------------
# 10. 评测
# ---------------------------------------------------------------------------
def fixed_eval_set(n=200, split="test", seed=1234):
    rng = random.Random(seed)
    return [sample_train_session(rng, split) for _ in range(n)]

def clone_items(items):
    return [(s, MemoryStore(st.data)) for s, st in items]

def evaluate_sessions(model, tok, items, bs=64, greedy=True, temperature=1.0, short=False):
    items = clone_items(items)
    trajs = []
    for i in range(0, len(items), bs):
        trajs += rollout(model, tok, items[i:i + bs], greedy=greedy, temperature=temperature, short=short)
    w = [reward_components(t)["task"] for t in trajs if t.sess.kind == "write"]
    ra = [reward_components(t)["task"] for t in trajs if t.sess.kind == "read" and t.sess.gold is not None]
    ru = [reward_components(t)["task"] for t in trajs if t.sess.kind == "read" and t.sess.gold is None]
    mean = lambda v: sum(v) / max(1, len(v))
    return dict(format=mean([t.format_ok for t in trajs]), write_f1=mean(w), read_acc=mean(ra),
                abstain_acc=mean(ru), reward=mean([reward_components(t)["total"] for t in trajs])), trajs

def fixed_episodes(n=60, split="test", seed=4321, **kw):
    rng = random.Random(seed)
    return [make_episode(rng, split, **kw) for _ in range(n)]

def evaluate_episodes(model, tok, episodes, greedy=True, runner=None, return_detail=False):
    """端到端：每个 episode 一个空记忆库，依次跑完所有会话（每段会话都是新上下文），
    写入会话写进去的东西就是查询会话能查到的全部。返回查询会话的正确率。
    runner(items)->trajs 可以替换成脚本策略（第 1 章的基线）。"""
    runner = runner or (lambda items: rollout(model, tok, items, greedy=greedy))
    stores = [MemoryStore() for _ in episodes]
    n_sess = max(len(e[0]) for e in episodes)
    detail = []
    for j in range(n_sess):
        idx = [i for i, e in enumerate(episodes) if j < len(e[0])]
        trajs = runner([(episodes[i][0][j], stores[i]) for i in idx])
        for i, t in zip(idx, trajs):
            if t.sess.kind == "read":
                detail.append(dict(ep=i, key=t.sess.key, gold=t.sess.gold, final=t.final,
                                   correct=answer_correct(t.sess, t.final), store=dict(stores[i].data)))
    acc = sum(d["correct"] for d in detail) / max(1, len(detail))
    return (acc, detail) if return_detail else acc

# ---------------------------------------------------------------------------
# 11. 脚本策略（不用模型），用来检验环境和奖励是否合理
# ---------------------------------------------------------------------------
def scripted_rollout(policy, items, max_turns=3):
    """policy(sess, tool_results_so_far) -> assistant 文本。和 rollout 走同一套解析/执行/打分流程。"""
    trajs = []
    for sess, store in items:
        t = Traj(sess, store); results = []
        for turn in range(max_turns):
            text = policy(sess, results) + "<|im_end|>"
            t.texts.append(text); t.n_turns += 1
            content, calls, ok = parse_assistant(text)
            t.format_ok &= ok
            if calls and turn < max_turns - 1:
                results = [execute_tool(store, c) for c in calls]
            else:
                t.final = content; break
        trajs.append(t)
    return trajs

def oracle_policy(sess, results):
    if sess.kind == "write":
        if not sess.facts:
            return ACK_CHAT
        if not results:
            return render_calls([{"name": "memory_write", "arguments": {"key": k, "value": v}} for k, v in sess.facts])
        return ACK_WRITE
    if not results:
        return render_calls([{"name": "memory_search", "arguments": {"query": sess.key}}])
    r = results[0]
    # 检索是模糊的：问“猫的名字”可能返回“狗的名字：旺财”。要核对返回的 key 是不是自己问的
    if r == NOT_FOUND or r.split("：", 1)[0] != sess.key:
        return ABSTAIN
    return ATTRS[sess.key]["ans"].format(v=r.split("：", 1)[1])

def no_memory_policy(sess, results, _rng=random.Random(0)):
    """从不用工具：写入会话只回“记住了”，查询时瞎猜一个值。"""
    if sess.kind == "write":
        return ACK_WRITE
    return ATTRS[sess.key]["ans"].format(v=_rng.choice(ATTRS[sess.key]["vals"]))

def abstain_policy(sess, results):
    """从不用工具，问什么都说不知道。"""
    return ACK_WRITE if sess.kind == "write" else ABSTAIN

def dump_policy(sess, results):
    """把用户整句话原样存进一个叫“笔记”的 key；查询时把查到的整句话念出来。"""
    if sess.kind == "write":
        if not results:
            return render_calls([{"name": "memory_write", "arguments": {"key": "笔记", "value": sess.user}}])
        return ACK_WRITE
    if not results:
        return render_calls([{"name": "memory_search", "arguments": {"query": "笔记"}}])
    return results[0]

# ---------------------------------------------------------------------------
# 12. 杂项
# ---------------------------------------------------------------------------
def setup_plot():
    """matplotlib 中文字体：尽量找系统里能显示中文的字体。"""
    import matplotlib, logging, warnings
    from matplotlib import font_manager
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=".*[Gg]lyph.*")
    cands = ["Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "SimHei",
             "Microsoft YaHei", "PingFang SC", "Heiti SC", "Source Han Sans SC", "Arial Unicode MS"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    for c in cands:
        if c in have:
            matplotlib.rcParams["font.sans-serif"] = [c]
            break
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 100

def quiet():
    import warnings, logging
    warnings.filterwarnings("ignore")
    logging.getLogger("transformers").setLevel(logging.ERROR)
    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
    try:
        from transformers.utils import logging as tl
        tl.set_verbosity_error()
    except Exception:
        pass

# ---------------------------------------------------------------------------
# 13. GRPO（第 3 章逐段讲解）
# ---------------------------------------------------------------------------
def pad_batch(trajs, pad_id):
    """把一组 Traj 右侧补齐成张量。loss_mask[t]=1 表示「第 t+1 个 token 是模型自己生成的」，对应 logits[:, t]。"""
    L = max(len(t.ids) for t in trajs)
    ids = torch.full((len(trajs), L), pad_id)
    att = torch.zeros((len(trajs), L), dtype=torch.long)
    lmask = torch.zeros((len(trajs), L - 1))
    for i, t in enumerate(trajs):
        n = len(t.ids)
        ids[i, :n] = torch.tensor(t.ids); att[i, :n] = 1
        # 补全部分从 prompt_len 开始；预测第 j 个 token 的是第 j-1 个位置的 logits
        lmask[i, t.prompt_len - 1: n - 1] = torch.tensor(t.mask, dtype=torch.float)
    return ids, att, lmask

def token_logps(model, ids, att):
    """每个位置下一个 token 的 log 概率：logp[:, t] = log π(ids[:, t+1] | ids[:, :t+1])。"""
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    return torch.gather(F.log_softmax(logits, -1), 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)

def group_advantages(rewards, G, scale_std=True, eps=1e-4):
    """rewards: [B*G]，同一 prompt 的 G 条相邻。返回优势 [B*G] 和「组内方差为 0」的组比例。"""
    r = torch.tensor(rewards, dtype=torch.float).view(-1, G)
    mean, std = r.mean(1, keepdim=True), r.std(1, keepdim=True)
    adv = r - mean
    if scale_std:                      # 原版 GRPO 除以标准差；Dr. GRPO 认为这会偏向「太简单/太难」的题，建议去掉
        adv = adv / (std + eps)
    zero = (std.squeeze(1) < 1e-6).float().mean().item()
    return adv.view(-1), zero

def grpo_loss(logp, old_logp, ref_logp, adv, lmask, beta=0.04, eps_low=0.2, eps_high=0.28, agg="token"):
    """GRPO 的逐 token 损失。
    logp/old_logp/ref_logp/lmask: [N, T]；adv: [N]（同一条轨迹所有 token 共享一个优势）。
    agg="token"：所有有效 token 一起平均（DAPO / TRL 默认），长回答不会被稀释；
    agg="seq"：先在每条序列内平均再对序列平均（原版 GRPO），长回答每个 token 的权重更小。"""
    ratio = torch.exp(logp - old_logp)
    A = adv.unsqueeze(1)
    pg = -torch.min(ratio * A, torch.clamp(ratio, 1 - eps_low, 1 + eps_high) * A)   # PPO-clip（clip-higher）
    log_r = ref_logp - logp
    kl = torch.exp(log_r) - log_r - 1                                                  # k3 估计器，恒 ≥ 0
    per_tok = pg + beta * kl
    if agg == "token":
        loss = (per_tok * lmask).sum() / lmask.sum().clamp(min=1)
    else:
        loss = ((per_tok * lmask).sum(1) / lmask.sum(1).clamp(min=1)).mean()
    with torch.no_grad():
        n = lmask.sum().clamp(min=1)
        stats = dict(kl=((kl * lmask).sum() / n).item(),
                     clip_frac=((((ratio < 1 - eps_low) | (ratio > 1 + eps_high)).float() * lmask).sum() / n).item())
    return loss, stats

def grpo_train(model, tok, ref_model=None, steps=60, B=8, G=8, lr=5e-5, beta=0.04, temperature=1.0,
               mu=1, mb=16, scale_std=True, agg="token", reward_fn=None, sampler=None, eval_items=None,
               eval_every=20, seed=0, log_every=10, max_turns=3):
    """多轮工具调用版 GRPO。每步：采 B 个会话 × G 次 rollout → 打分 → 组内优势 → mu 次梯度更新。
    reward_fn(traj) -> dict(total=..., ...)；sampler(rng) -> (Session, MemoryStore)。"""
    rng = random.Random(seed); torch.manual_seed(seed)
    reward_fn = reward_fn or reward_components
    sampler = sampler or (lambda r: sample_train_session(r))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    log = {k: [] for k in ["step", "reward", "task", "format", "mem", "zero_std", "kl", "clip_frac", "len", "n_calls", "time"]}
    evals = []
    t0 = time.time()
    for step in range(1, steps + 1):
        # 1) rollout：同一个会话复制 G 份，每份有自己独立的记忆库副本
        base = [sampler(rng) for _ in range(B)]
        items = [(s, MemoryStore(st.data)) for s, st in base for _ in range(G)]
        trajs = rollout(model, tok, items, temperature=temperature, max_turns=max_turns)
        # 2) 打分 + 组内优势
        comps = [reward_fn(t) for t in trajs]
        adv, zero = group_advantages([c["total"] for c in comps], G, scale_std=scale_std)
        # 3) 旧策略 / 参考策略的 logp（不求梯度）
        model.eval()
        with torch.no_grad():
            olds, refs = [], []
            for i in range(0, len(trajs), mb):
                ids, att, lm = pad_batch(trajs[i:i + mb], tok.pad_token_id)
                olds.append(token_logps(model, ids, att))
                refs.append(token_logps(ref_model, ids, att) if (ref_model is not None and beta > 0) else olds[-1])
        # 4) 更新（mu=1 时 ratio≡1，clip 不起作用，和 TRL 默认一致）
        model.train()
        st_acc = []
        n_tok_total = sum(sum(t.mask) for t in trajs)
        for _ in range(mu):
            opt.zero_grad()
            for k, i in enumerate(range(0, len(trajs), mb)):
                ids, att, lm = pad_batch(trajs[i:i + mb], tok.pad_token_id)
                logp = token_logps(model, ids, att)
                loss, st = grpo_loss(logp, olds[k], refs[k], adv[i:i + mb], lm, beta=beta, agg=agg)
                # 微批之间按 token 数加权，保证和一次性算整个 batch 等价
                w = (lm.sum() / n_tok_total) if agg == "token" else (lm.size(0) / len(trajs))
                (loss * w).backward()
                st_acc.append(st)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        # 5) 记录
        mean = lambda v: sum(v) / max(1, len(v))
        log["step"].append(step); log["zero_std"].append(zero)
        for k in ["total", "task", "format", "mem"]:
            log["reward" if k == "total" else k].append(mean([c[k] for c in comps]))
        log["kl"].append(mean([s["kl"] for s in st_acc])); log["clip_frac"].append(mean([s["clip_frac"] for s in st_acc]))
        log["len"].append(mean([sum(t.mask) for t in trajs]))
        log["n_calls"].append(mean([len(t.store.log) for t in trajs]))
        log["time"].append(time.time() - t0)
        if log_every and step % log_every == 0:
            print(f"step {step:4d} | reward {log['reward'][-1]:.3f} | task {log['task'][-1]:.3f} | zero_std {zero:.2f} "
                  f"| kl {log['kl'][-1]:.4f} | len {log['len'][-1]:.0f} | calls {log['n_calls'][-1]:.2f} | {time.time()-t0:.0f}s", flush=True)
        if eval_items is not None and (step % eval_every == 0 or step == steps):
            r, _ = evaluate_sessions(model, tok, eval_items)
            r["step"] = step; evals.append(r)
            print("   eval:", {k: round(v, 3) for k, v in r.items()}, flush=True)
    return log, evals
