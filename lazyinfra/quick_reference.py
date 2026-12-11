"""Build lookup data from the book's already rendered, illustrated sections."""
from hashlib import sha256
from html import escape
import re
from urllib.parse import unquote

from .markdown import DIAGRAMS, INTERACTIVE_DIAGRAMS, plain


DOMAIN_TOPICS = {
    "model": ["训练基础", "显存与优化器", "模型结构", "注意力", "数值精度", "DeepSeek 谱系",
              "Qwen 谱系", "多模态与其他模型", "训练范式", "强化学习"],
    "distributed": ["并行策略", "长上下文", "MoE", "集合通信", "互联拓扑", "集群布局"],
    "gpu": ["算子与反向", "CUDA 算子", "算子验证", "GPU 架构", "国产加速器", "性能分析"],
    "engineering": ["推理系统", "模型适配", "Agent 与运行时", "训练接入", "RL 联调",
                    "实验与案例", "故障诊断"],
}
TOPICS = {
    "1.1": "训练基础", "1.2": "训练基础", "1.3": "显存与优化器",
    "2.1": "模型结构", "2.2": "注意力", "2.3": "算子与反向", "4.1": "注意力",
    "5.2.1": "DeepSeek 谱系", "5.2.2": "Qwen 谱系",
    "6.1": "集合通信", "6.2": "互联拓扑", "6.3": "集合通信",
    "8.2": "长上下文", "10.3": "集群布局", "11.4": "国产加速器",
    "12.3": "CUDA 算子", "12.4": "算子验证",
    "R.1": "并行策略", "R.2": "集合通信", "R.3": "算子与反向",
    "R.4": "互联拓扑", "R.5": "故障诊断", "R.6": "模型适配",
}
CHAPTER_TOPICS = {
    "3": "MoE", "4": "长上下文", "5": "多模态与其他模型", "7": "并行策略",
    "8": "并行策略", "9": "MoE", "10": "集群布局", "11": "GPU 架构", "12": "算子与反向",
    "13": "注意力", "14": "数值精度", "15": "推理系统", "16": "推理系统",
    "17": "训练范式", "18": "训练范式", "19": "强化学习", "20": "Agent 与运行时",
    "21": "性能分析", "22": "性能分析", "23": "模型适配",
    "24": "训练接入", "25": "RL 联调", "A": "实验与案例",
}

MODEL_GROUPS = [
    ("DeepSeek", "深度求索", ["DeepSeek-V1", "DeepSeekMoE"], "5.2.1", ["V1 与"]),
    ("DeepSeek", "深度求索", ["DeepSeek-V2"], "5.2.1", ["V2："]),
    ("DeepSeek", "深度求索", ["DeepSeek-V3"], "5.2.1", ["V3："]),
    ("DeepSeek", "深度求索", ["DeepSeek-V3.2"], "5.2.1", ["V3.2："]),
    ("DeepSeek", "深度求索", ["DeepSeek-V4"], "5.2.1", ["V4："]),
    ("DeepSeek", "深度求索", ["DeepSeek-V4.1"], "5.2.1", ["V4.1："]),
    ("DeepSeek", "深度求索", ["DeepSeek-R1"], "5.2.1", ["问：DeepSeek-R1"]),
    ("Qwen", "千问 通义千问", ["Qwen2", "Qwen2.5"], "5.2.2", ["Qwen2.5 与 Qwen3"]),
    ("Qwen", "千问 通义千问", ["Qwen3"], "5.2.2", ["Qwen2.5 与 Qwen3", "Qwen3 的", "稀疏 MoE"]),
    ("Qwen", "千问 通义千问", ["Qwen3-Next"], "5.2.2", ["Qwen3-Next"]),
    ("Qwen", "千问 通义千问", ["Qwen2-VL", "Qwen2.5-VL"], "5.2.2", ["Qwen2-VL"]),
    ("Qwen", "千问 通义千问", ["Qwen3-VL-32B"], "5.2.2", ["问：Qwen3-VL-32B"]),
    ("Qwen", "千问 通义千问", ["Qwen3.8-Flash-Next"], "5.2.2", ["Flash-Next：", "XLM 的三种 CP", "问：适配的 Qwen3.8", "问：三仓的 Qwen3.8"]),
    ("Llama", "Meta", ["Llama Dense"], "2.1", [""]),
    ("GLM", "智谱 Z.ai", ["GLM 初代"], "5.2.3", ["初代 GLM"]),
    ("GLM", "智谱 Z.ai", ["GLM-5.3", "GLM-5.3-Flash"], "5.2.3", ["GLM-5.3"]),
    ("MiniMax", "稀宇", ["Lightning Attention", "MSA"], "5.2.4", ["MiniMax："]),
    ("Kimi", "月之暗面 Moonshot", ["Kimi-K2", "Kimi Linear"], "5.2.5", ["Kimi："]),
    ("SenseNova", "商汤 日日新 SenseTime", ["SenseNova-U1-8B-MoT"], "5.2.6", ["U1：", "问：U1-8B", "问：duplicate"]),
]

def purpose(title, section):
    for pattern, label in [
        ("排障|失败|诊断|错误|偏差|定位|OOM", "故障定位"),
        ("核验|验收|验证|检查|对照|smoke", "正确性验证"),
        ("反向|梯度|损失|loss|PPO|DPO|GRPO", "梯度推导"),
        ("显存|保存|释放|重算|卸载|寿命", "内存优化"),
        ("字节|容量|预算|估算|计算量|账本|外推", "资源估算"),
        ("吞吐|MFU|HFU|计时|测量|基准|trace|时间线", "性能度量"),
        ("重叠|融合|热点|优化|并发|流水|吞吐", "性能调优"),
        ("调度|负载|路由|气泡", "调度策略"),
        ("拓扑|通信|AllGather|ReduceScatter|AllReduce|AllToAll|Ring", "通信分析"),
        ("恢复|重试|故障", "故障恢复"),
        ("适配|接入|轨迹|运行|发布|权重|配置", "系统设计"),
    ]:
        if re.search(pattern, title, re.I):
            return label
    return "系统设计" if section.startswith(("17.", "18.", "20.", "23.", "24.", "25.", "A.")) else "计算原理"


def item_id(key, prefix="k"):
    return prefix + sha256(key.encode()).hexdigest()[:12]


def glossary(root, source_links, points):
    text = (root / "content" / "glossary.md").read_text(encoding="utf-8")
    points_by_url = {point["url"]: point for point in points}
    for entry in re.split(r"^## ", text, flags=re.M)[1:]:
        name, aliases, reference, summary = entry.strip().split("\n\n", 3)
        markdown_url = re.fullmatch(r"\[阅读正文\]\(\.\./chapters/([^()]+)\)", reference)[1]
        target = points_by_url[source_links[markdown_url]]
        aliases = aliases.removeprefix("> ")
        target["aliases"] = " | ".join(filter(None, [target["aliases"], name, aliases]))
        yield {"id": item_id(name, "g"), "name": name, "aliases": aliases,
               "target": target["id"], "summary": summary}


def operator_reference(root, render):
    text = (root / "content" / "operator-reference.md").read_text(encoding="utf-8")
    pattern = re.compile(r"^## \[([^\n]+)\]\(#([a-z]+)\)$", re.M)
    headings = list(pattern.finditer(text))
    title, _, convention = text[:headings[0].start()].strip().partition("\n\n")
    links = []
    panels = []
    row_pattern = re.compile(r'<tr>\s*<td><a href="#(op-[a-z0-9-]+)" title="([^"]*)">(.*?)</a></td>')
    for i, match in enumerate(headings):
        label, group = match.groups()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        legend, _, body = text[match.end():end].strip().partition("\n\n")
        panel_title = f"op-title-{group}"
        body = render(body).replace('<div class="table-wrap" tabindex="0">', '').replace('</table></div>', '</table>')
        body = body.replace('<table>', f'<table class="op-table" aria-labelledby="{panel_title}">')
        body, rows = row_pattern.subn(r'<tr id="\1" data-aliases="\2" tabindex="-1"><th scope="row">\3</th>', body)
        if not rows or rows != body.count('<tr') - 1:
            raise ValueError(f"Missing operator row anchors: {label}")
        body = re.sub(r"<thead>(.*?)</thead>", lambda m: m[0].replace('<th>', '<th scope="col">'), body, flags=re.S)
        body = re.sub(r'<td><strong>(.*?)</strong>', r'<td><span class="op-gradient">\1</span>', body)
        body = re.sub(r'<td>(.*?)</td>', r'<td><span>\1</span></td>', body)
        body = body.replace('<p><strong>算例</strong>', '<p class="op-example"><strong>算例</strong>')
        links.append(f'<a href="#quick/flops/{group}" data-op-group="{group}">{escape(label)}</a>')
        panels.append(f'<section class="op-section" data-op-panel="{group}" aria-labelledby="{panel_title}" hidden>'
                      f'<h3 id="{panel_title}">{escape(label)}</h3>{render(legend).replace("<p>", '<p class="op-legend">', 1)}'
                      f'{body}</section>')
    links.append('<a href="#quick/flops/all" data-op-group="all">全部</a>')
    return (f'<section id="op-reference" aria-labelledby="op-title" hidden>'
            f'<h2 id="op-title">{escape(title.removeprefix("# "))}</h2>'
            f'{render(convention).replace("<p>", '<p class="op-convention">', 1)}'
            f'<nav class="op-groups" aria-label="按算子类别查看">{"".join(links)}</nav>'
            f'{"".join(panels)}</section>')


def reference_data(root, catalog, bodies, markdown):
    points = []
    for url, title, chapter, raw, section in catalog.index:
        fragment = unquote(url.split("#", 1)[1])
        topic_anchor = "topic-" + section.lower().replace(".", "-")
        body = bodies[section, "" if fragment == topic_anchor else title]
        # These widgets are initialized by the full reader; expose their working source.
        for widget in DIAGRAMS.finditer(raw):
            if widget[1] in INTERACTIVE_DIAGRAMS:
                body = body.replace(markdown.diagram(*widget.groups()),
                    f'<p><a data-reader-link href="{escape(url)}">打开交互图：{escape(widget[2])}</a></p>')
        text = plain(body)
        first_p = re.search(r"<p>(.*?)</p>", body, re.S)
        summary = (plain(first_p[1]) if first_p else "") or text
        summary = summary[:200] + ("…" if len(summary) > 200 else "")
        # Local figure references stay in the detail. Links outside it go to the chapter.
        local_ids = set(re.findall(r'\bid="([^"]+)"', body))
        def local_link(m):
            target = unquote(m[1])
            return m[0] if target in local_ids else f'href="{url.split("#")[0]}#{m[1]}"'
        body = re.sub(r'href="#([^"]+)"', local_link, body)
        points.append({
            "id": item_id(url), "url": url,
            "name": re.sub(r"^问[：:]\s*", "", title), "title": title,
            "topic": TOPICS.get(section) or CHAPTER_TOPICS[section.split(".")[0]], "task": purpose(title, section),
            "aliases": "", "summary": summary, "html": body, "searchText": text,
            "section": section, "fragment": fragment, "chapter": chapter,
        })
    # Add immediate children without duplicating their full prose under every parent.
    children = {p["id"]: [] for p in points}
    for child in points:
        parents = [p for p in points if p["section"] == child["section"]
                   and child["fragment"].startswith(p["fragment"] + "-")]
        if parents:
            parent = max(parents, key=lambda p: len(p["fragment"]))
            children[parent["id"]].append(child)
    for point in points:
        descendants = children[point["id"]]
        if descendants:
            links = "".join(f'<li><a data-related="{p["id"]}" href="#quick/all/{p["id"]}">{escape(p["name"])}</a></li>' for p in descendants)
            point["html"] += f'<div class="term-secondary"><strong>继续查阅</strong><ul>{links}</ul></div>'
            if not point["summary"]:
                point["summary"] = "包含：" + "、".join(p["name"] for p in descendants)
        if not point["summary"] or not point["html"].strip():
            raise ValueError(f'Empty quick detail: {point["url"]}')
    terms = list(glossary(root, catalog.source_links, points))
    point_urls = {p["url"] for p in points}
    redirects = {item_id(old): item_id(new) for old, new in catalog.old_urls.items()
                 if old != new and new in point_urls}
    models = []
    for series, aliases, names, section, prefixes in MODEL_GROUPS:
        roots = [p for p in points if p["section"] == section
                 and any(p["title"].startswith(prefix) for prefix in prefixes)]
        included = [p for p in points if p["section"] == section and any(
            p is ancestor or p["fragment"].startswith(ancestor["fragment"] + "-") for ancestor in roots)]
        if not included:
            raise ValueError(f"Empty model group: {names}")
        models.append({"series": series, "aliases": aliases, "models": names,
                       "ids": [p["id"] for p in included]})
    return {"points": points, "terms": terms, "models": models, "domains": DOMAIN_TOPICS, "redirects": redirects}
