"""
hw_utils.py —— 手撕代码教程的小工具（只依赖 torch / matplotlib）

  setup_plot()            matplotlib 显示中文
  check(name, got, ref)   和参考实现逐元素对比，不一致就 assert 失败
  exercise(name, test)    运行练习的测试：没写完、写错、写对分别给出提示，不会让整本 notebook 报错
"""
import torch


def setup_plot():
    """matplotlib 中文字体：找系统里能显示中文的字体，找不到也不影响运行（只是标题显示成方块）。"""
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


def check(name, got, ref, atol=1e-5, rtol=1e-4):
    """got 和 ref 形状必须一样、数值在误差范围内一致；否则抛 AssertionError。"""
    got, ref = torch.as_tensor(got).detach(), torch.as_tensor(ref).detach()
    assert got.shape == ref.shape, f"{name}: 形状不一致 {tuple(got.shape)} vs {tuple(ref.shape)}"
    if got.is_floating_point() or ref.is_floating_point():
        g, r = got.double(), ref.double()
        fin = torch.isfinite(g) & torch.isfinite(r)          # ±inf（比如被掩码的 logits）不参与误差计算
        err = (g - r)[fin].abs().max().item() if fin.any() else 0.0
        ok = torch.allclose(g, r, atol=atol, rtol=rtol)      # allclose 要求 inf 的位置和符号完全一致
    else:
        ok = torch.equal(got, ref)
        err = 0.0 if ok else float("nan")
    assert ok, f"✘ {name}: 最大误差 {err:.3e}"
    print(f"✔ {name:44s} 最大误差 {err:.2e}")


def exercise(name, test):
    """练习格子专用：test() 里调用你写的函数并做断言。"""
    try:
        test()
    except NotImplementedError:
        print(f"○ 练习「{name}」还没写：把函数里的 raise NotImplementedError 换成你的实现，再运行这一格。")
    except AssertionError as e:
        print(f"✘ 练习「{name}」没通过：{e}")
    else:
        print(f"✔ 练习「{name}」通过！")
