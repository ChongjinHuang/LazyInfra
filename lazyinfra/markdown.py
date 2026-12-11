"""Render Markdown, diagrams and plain-text snippets for the site."""
from html import escape
from html.parser import HTMLParser
import json
import re

from mistune import BlockState

from .catalog import site_links


DIAGRAMS = re.compile(r"^:::(flow|bars|schedule|pipeline|ring|scale|curve|fold) ([^\n]+)\n(.*?)^:::$", re.M | re.S)
INTERACTIVE_DIAGRAMS = {"pipeline", "ring", "scale", "curve"}

INLINE_DIAGRAM = re.compile(
    r'<p>(<a href="([\w-]+)\.svg"><img src="\2\.svg" alt="([^"]*)"\s*/?></a>)</p>'
)
CAPTIONED_FIGURE = re.compile(
    r'<p>(<a href="([^"]+)"><img src="\2" alt="[^"]*"\s*/?></a>)</p>\n'
    r'<p>(<strong>[^<]*图\s*[^<]*</strong>.*?)</p>'
)


def inline_diagram(match):
    image, name, caption = match.groups()
    return (f'<figure class="inline-diagram" id="diagram-{name}">{image}'
            f'<figcaption>{caption}</figcaption></figure>')


def captioned_figure(match):
    image, _, caption = match.groups()
    return f'<figure class="inline-diagram">{image}<figcaption>{caption}</figcaption></figure>'


class PlainText(HTMLParser):
    """Search visible text, excluding the duplicate TeX in MathML annotations."""
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"annotation", "script", "style"}:
            self.skip += 1
        if tag in {"p", "li", "th", "td", "figcaption", "h3", "h4", "br"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"annotation", "script", "style"}:
            self.skip -= 1
        if tag in {"p", "li", "th", "td", "figcaption"}:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def plain(html):
    parser = PlainText()
    parser.feed(html)
    return re.sub(r"\s+", " ", "".join(parser.parts)).strip()


class MarkdownRenderer:
    def __init__(self, parser, source_links):
        self.parser = parser
        self.source_links = source_links

    def diagram_label(self, text):
        # Diagram captions and cells contain inline math but never block Markdown.
        state = BlockState()
        return self.parser.renderer(self.parser.inline(text, state.env), state)

    def diagram(self, kind, title, raw):
        caption = f"<figcaption>{self.diagram_label(title)}</figcaption>"
        raw_title = title
        title = escape(title)
        if kind == "fold":
            return (f'<details class="step-notes"><summary>{self.diagram_label(raw_title)}</summary>'
                    f'{self.prose(raw.strip())}</details>')
        if kind == "flow":
            cells = []
            for step in raw.strip().split(" > "):
                name, _, description = step.partition("｜")
                detail = f"<small>{self.diagram_label(description)}</small>" if description else ""
                cells.append(f"<li><strong>{self.diagram_label(name)}</strong>{detail}</li>")
            return (f'<details class="step-notes"><summary>{self.diagram_label(raw_title)}</summary>'
                    f'<ol>{"".join(cells)}</ol></details>')
        elif kind == "bars":
            rows = [line.rsplit("|", 1) for line in raw.strip().splitlines()]
            values = "".join(f'<tr><th scope="row">{self.diagram_label(label)}</th><td>{escape(value)}</td></tr>' for label, value in rows)
            return (f'<div class="table-wrap"><table><caption>{self.diagram_label(raw_title)}</caption>'
                    f'<tbody>{values}</tbody></table></div>')
        elif kind == "schedule":
            rows = [line.split("|", 1) for line in raw.strip().splitlines()]
            count = len(rows[0][1].split())
            if any(len(values.split()) != count for _, values in rows):
                raise ValueError(f"Unequal row lengths in {title}")
            if rows[0][0] in {"阶段", "逻辑时段", "设备时钟", "位置", "观测点", "层号"}:
                axis, labels = rows.pop(0)
                ticks = labels.split()
            else:
                axis, ticks = "时段", [str(i + 1) for i in range(count)]
            header = '<tr>' + ''.join(f'<th scope="col">{escape(label)}</th>'
                                      for label in [axis, *ticks]) + '</tr>'
            matrix = []
            for name, sequence in rows:
                blocks = "".join(
                    f'<td class="stage-{escape(block[0])}">{self.diagram_label(block)}</td>' for block in sequence.split()
                )
                matrix.append(f'<tr><th scope="row">{self.diagram_label(name)}</th>{blocks}</tr>')
            body = (f'<div class="table-wrap" tabindex="0"><table class="schedule"><thead>{header}</thead>'
                    f'<tbody>{"".join(matrix)}</tbody></table></div>')
        elif kind == "pipeline":
            body = """<div class="pipeline-demo">
<div class="pipeline-controls">
<label>调度 <select name="policy"><option value="fill">Fill/drain</option><option value="interleave">1F1B</option></select></label>
<label>Stage 数 <select name="stages"><option>2</option><option>3</option><option>4</option><option>8</option></select></label>
<label>Microbatch 数 <select name="batches"><option>1</option><option>2</option><option selected>4</option><option>8</option><option>16</option></select></label>
</div><p>每次前向 F 和反向 B 各占一格，通信耗时设为零。空格表示该 stage 在等待依赖。</p>
<div class="table-wrap" tabindex="0"><table class="schedule"></table></div>
<output aria-live="polite"></output></div>"""
        elif kind == "curve":
            data = []
            rows = []
            for line in raw.strip().splitlines():
                label, points = line.split("|", 1)
                coordinates = [tuple(map(float, point.split(","))) for point in points.split()]
                data.append([label, coordinates])
                rows.extend(f'<tr><th scope="row">{escape(label)}</th><td>{x:g}</td><td>{y:g}</td></tr>'
                            for x, y in coordinates)
            encoded = escape(json.dumps(data, ensure_ascii=False), quote=True)
            legend = "".join(f'<li>{escape(label)}</li>' for label, _ in data)
            body = (f'<canvas class="curve" role="img" aria-label="{title}" data-series="{encoded}" '
                    'width="800" height="340"></canvas>'
                    f'<ul class="chart-legend">{legend}</ul>'
                    '<details><summary>查看取点数据</summary><table class="curve-data">'
                    '<thead><tr><th>系列</th><th>x</th><th>y</th></tr></thead>'
                    f'<tbody>{"".join(rows)}</tbody></table></details>')
        elif kind == "ring":
            body = '''<div class="ring-demo">
<div class="ring-bar"><label for="ring-step">轮次</label>
<input id="ring-step" type="range" min="0" max="6" value="0">
<output id="ring-phase" for="ring-step">初始分块</output></div>
<div class="ring-grid" id="ring-grid" aria-label="各 rank 上的数据块"></div>
<div id="ring-transfers" aria-live="polite"></div><small>块 B0–B3。绿色是有效的完整归约结果，其余为 local 或 partial；发送读取该轮开始时的值。</small></div>'''
        elif kind == "scale":
            body = '''<div class="scale"><label for="nodes">目标节点数</label>
<input id="nodes" type="range" min="48" max="64" step="4" value="48">
<output id="scale-value" for="nodes">48 节点 · 384 卡</output>
<small>每节点 8 卡</small></div>
<div class="scale"><label for="estimate-layout">出口流量来源</label>
<select id="estimate-layout"><option value="manual">手动输入</option>
<option value="1" selected>四环共享出口 · 每环一条出节点边</option>
<option value="2">四环共享出口 · 每环两条出节点边</option></select></div>
<p id="estimate-layout-detail">按实际进程组、算法和环次序计算切面消息量。</p>
<div class="estimate-fields">
<label>切面消息 (MB)<input id="estimate-bytes" type="number" min="0" step="any" value="192.937984" required></label>
<label>带宽下界 (GB/s)<input id="estimate-low" type="number" min="0.1" step="any" value="20" required></label>
<label>带宽上界 (GB/s)<input id="estimate-high" type="number" min="0.1" step="any" value="40" required></label>
<label>慢路径流量系数<input id="estimate-skew" type="number" min="1" step="any" value="1" required></label>
<label>计算窗口 (ms)<input id="estimate-work" type="number" min="0" step="any" value="8" required></label>
</div>
<output id="estimate-result" aria-live="polite">带宽项 4.82–9.65 ms；理想暴露 0.00–1.65 ms</output>
<p><small>带宽以十进制 GB/s 计，计算窗口只计独立工作。估算不含启动、排队与并发争用。</small></p>'''
        return f'<figure class="flow diagram-{kind}">{caption}{body}</figure>'

    def prose(self, markdown):
        html = INLINE_DIAGRAM.sub(inline_diagram, site_links(self.parser(markdown), self.source_links))
        html = CAPTIONED_FIGURE.sub(captioned_figure, html)
        html = re.sub(r"<p>&lt;small&gt;(.*?)&lt;/small&gt;</p>", r"<p><small>\1</small></p>", html)
        # Allow only empty, named bookmark spans; other raw HTML remains escaped.
        html = re.sub(
            r'<p>&lt;span id=&quot;([a-z][\w-]*)&quot;&gt;&lt;/span&gt;</p>',
            r'<span id="\1"></span>', html,
        )
        return html.replace("<table>", '<div class="table-wrap" tabindex="0"><table>').replace(
            "</table>\n", "</table></div>\n"
        )

    def render(self, markdown):
        output = []
        cursor = 0
        for match in DIAGRAMS.finditer(markdown):
            output.append(self.prose(markdown[cursor:match.start()]))
            output.append(self.diagram(*match.groups()))
            cursor = match.end()
        output.append(self.prose(markdown[cursor:]))
        return "".join(output)
