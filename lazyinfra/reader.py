"""Render the catalog, chapter pages and question index."""
from html import escape
import re
from urllib.parse import quote

from .catalog import SECTIONS, is_question, subhead_start, subsections


def toc_subtree(entries):
    if not entries:
        return ""
    rows = ["<ul>"]
    current = False
    nested = False
    for level, link in entries:
        if level == 4 and current:
            if not nested:
                rows.append("<ul>")
                nested = True
            rows.append(f"<li>{link}</li>")
            continue
        if nested:
            rows.append("</ul>")
            nested = False
        if current:
            rows.append("</li>")
        rows.append(f"<li>{link}")
        current = True
    if nested:
        rows.append("</ul>")
    rows.append("</li></ul>")
    return "".join(rows)


class Reader:
    def __init__(self, catalog, illustrations, markdown, output):
        self.catalog = catalog
        self.illustrations = illustrations
        self.markdown = markdown
        self.output = output
        self.quick_bodies = {}
        self.part_links = {part.id: self.contents_links(part.chapters) for part in catalog.parts}

    def contents_links(self, chapters, active=None):
        rows = ['<ul class="chapter-list">']
        for chapter in chapters:
            slug = chapter.slug
            current = ' aria-current="page"' if slug == active else ""
            rows.append(f'<li><a class="chapter-link" href="{slug}.html"{current}>'
                        f'{escape(self.catalog.titles[slug])}</a><ul class="section-list">')
            for number, title, anchor, _ in self.catalog.sections[slug]:
                trees = []
                for kind, headings in self.catalog.headings[anchor].items():
                    if not headings:
                        continue
                    entries = [(level, f'<a href="{slug}.html#{quote(target)}">{escape(label)}</a>')
                               for level, label, target in headings]
                    tree = toc_subtree(entries)
                    if kind == "faq":
                        tree = f'<details class="toc-faq"><summary>常见问题（{len(entries)}）</summary>{tree}</details>'
                    trees.append(tree)
                outline = (f'<details class="topic-outline"><summary>知识点目录</summary>'
                           f'{"".join(trees)}</details>') if trees else ""
                cases = []
                for case in chapter.cases:
                    case_number, _, case_anchor, _ = self.catalog.sections[case][0]
                    if case_number.rpartition(".")[0] == number:
                        case_current = ' aria-current="page"' if case == active else ""
                        cases.append(f'<li><a href="{case}.html#{case_anchor}"{case_current}>'
                                     f'{escape(self.catalog.titles[case])}</a></li>')
                family_links = f'<ul class="family-list">{"".join(cases)}</ul>' if cases else ""
                rows.append(f'<li><a href="{slug}.html#{anchor}">'
                            f'<span>§{number}</span> {escape(title)}</a>{outline}{family_links}</li>')
            rows.append('</ul></li>')
        rows.append('</ul>')
        return "".join(rows)

    def navigation(self, active):
        rows = ['<ul class="book-parts">']
        active_part, _ = self.catalog.locations.get(active, (None, None))
        for part in self.catalog.parts:
            opened = " open" if part is active_part else ""
            links = self.contents_links(part.chapters, active) if opened else self.part_links[part.id]
            rows.append(f'<li><details{opened}><summary>{escape(part.short_title)}</summary>'
                        f'{links}</details></li>')
        rows.append('</ul><ul class="book-tools"><li><a href="quick.html#quick">知识速查</a></li><li><a href="faq.html">关键知识问答</a></li></ul>')
        return "".join(rows)

    def shell(self, title, content, active=None):
        return self.output.render("reader", title=escape(title), content=content, nav=self.navigation(active))

    def topic_contents(self, body, anchor, section):
        lead = self.illustrations.render(section, "", body[:subhead_start(body)], self.markdown.render)
        quick_bodies = {"": lead}
        reading = [lead]
        questions = []
        question_toc = []
        toc = []
        details_open = False
        for level, label, target, subsection, in_question in subsections(body, anchor):
            if level == 3 and details_open:
                reading.append("</details>")
                details_open = False
            fold_marker = "<!-- fold -->\n"
            folded = level == 3 and subsection.lstrip("\n").startswith(fold_marker)
            if folded:
                subsection = subsection.lstrip("\n").removeprefix(fold_marker)
            content = self.illustrations.render(section, label, subsection, self.markdown.render)
            quick_bodies[label] = content
            if section == "16.3" and label == "P:D 容量规划":
                content += self.output.render("pd-capacity")
            if level == 3 and in_question:
                question_toc.append((3, f'<a href="#{quote(target)}">{escape(label)}</a>'))
                questions.append([f'<summary><h3 id="{escape(target)}">{escape(label)}</h3></summary>',
                                  content])
                continue
            heading = f'<h{level} id="{escape(target)}">{escape(label)}</h{level}>'
            if in_question:
                question_toc.append((level, f'<a href="#{quote(target)}">{escape(label)}</a>'))
                questions[-1].append(heading + content)
            else:
                entry = (level, f'<a href="#{quote(target)}">{escape(label)}</a>')
                toc.append(entry)
                if level == 3 and (folded or section.startswith("R.")):
                    details_class = "reading-aside" if folded else "worked-example"
                    reading.append(f'<details class="{details_class}"><summary>{heading}</summary>{content}')
                    details_open = True
                else:
                    reading.append(heading + content)
        if details_open:
            reading.append("</details>")
        if questions:
            reading.append('<div class="topic-questions" aria-label="本节问答">')
            for summary, *answer in questions:
                reading.append(f'<details class="topic-question">{summary}'
                               f'<div class="topic-answer">{"".join(answer)}</div></details>')
            reading.append('</div>')
        rendered = "".join(reading)
        # The quick reader reuses the same prose, figures and published figure numbers.
        include_inline = section.startswith("2.") or section == "5.2.1"
        figure_classes = "book-plate|inline-diagram" if include_inline else "book-plate"
        anchors = re.findall(rf'<figure class="(?:{figure_classes})" id="([^"]+)">', rendered)
        labels = {key: f"图 {section}–{i}" for i, key in enumerate(anchors, 1)}

        def number_figures(html):
            if include_inline:
                html = re.sub(
                    r'(<figure class="inline-diagram" id="([^"]+)">.*?<figcaption>)',
                    lambda match: f'{match[1]}<b>{labels[match[2]]}</b>　',
                    html, flags=re.S,
                )
            return re.sub(r"@@PLATE:([^@]+)@@", lambda match: labels[match[1]], html)

        for label, content in quick_bodies.items():
            self.quick_bodies[section, label] = number_figures(content)
        return number_figures(rendered), toc + question_toc

    def article(self, slug):
        raw = self.catalog.sources[slug]
        page_title = self.catalog.titles[slug]
        toc = []
        sections = []
        for number, label, anchor, body in self.catalog.sections[slug]:
            rendered, children = self.topic_contents(body, anchor, number)
            toc.append(f'<li><a href="#{anchor}"><span>§{number}</span> {escape(label)}</a>'
                       f'{toc_subtree(children)}</li>')
            sections.append(f'<section class="topic" id="{anchor}"><h2><span>§{number}</span> '
                            f'{escape(label)}</h2>{rendered}</section>')
        intro = self.markdown.render(raw[raw.index("\n") + 1:SECTIONS.search(raw).start()])
        adjacent = []
        breadcrumb = '<a href="contents.html">全书目录</a>'
        part, chapter = self.catalog.locations[slug]
        breadcrumb += f' · <a href="contents.html#part-{part.id}">{escape(part.title)}</a>'
        if slug != chapter.slug:
            breadcrumb += f' · <a href="{chapter.slug}.html">{escape(self.catalog.titles[chapter.slug])}</a>'
        index = self.catalog.reading_order.index(slug)
        for direction, position in [("上一篇", index - 1), ("下一篇", index + 1)]:
            if 0 <= position < len(self.catalog.reading_order):
                dest = self.catalog.reading_order[position]
                adjacent.append(f'<a href="{dest}.html"><small>{direction}</small>{escape(self.catalog.titles[dest])}</a>')
        pager = f'<nav class="pager" aria-label="相邻章节">{"".join(adjacent)}</nav>'
        body = (
            f'<article class="reader"><header class="article-head">{breadcrumb}'
            f'<h1>{escape(page_title)}</h1>{intro}</header>'
            '<details class="local-outline"><summary>本页目录</summary><nav aria-label="本页目录">'
            f'<ul>{"".join(toc)}</ul>'
            f'</nav></details>{"".join(sections)}{pager}</article>'
        )
        return self.shell(page_title, body, slug)

    def contents(self):
        parts = []
        for part in self.catalog.parts:
            parts.append(f'<section class="book-home-part" id="part-{part.id}"><h2>{escape(part.title)}</h2>'
                         f'{self.markdown.render(part.intro)}{self.part_links[part.id]}</section>')
        body = (
            '\n<div class="book-home">\n'
            f'<header class="catalog-head"><h1>{escape(self.catalog.title)}</h1>{self.markdown.render(self.catalog.intro)}\n'
            f'<a class="begin" href="{self.catalog.reading_order[0]}.html">从第 1 章读起</a></header>\n'
            f'<section class="contents-page" aria-label="课程结构">{"".join(parts)}</section>\n'
            '</div>'
        )
        return self.shell("全书目录 · Infra宝典", body)

    def faq(self):
        groups = {self.catalog.titles[slug]: [] for slug in self.catalog.reading_order}
        for url, title, group, _, _ in self.catalog.index:
            if is_question(title):
                groups[group].append((url, title[2:].strip()))
        toc = []
        sections = []
        for slug in self.catalog.reading_order:
            group = self.catalog.titles[slug]
            entries = groups[group]
            if not entries:
                continue
            anchor = f"faq-{slug}"
            toc.append(f'<a href="#{anchor}">{escape(group)}</a>')
            links = "".join(f'<li><a href="{escape(url)}">{escape(title)}</a></li>'
                            for url, title in entries)
            sections.append(f'<section class="topic faq-section" id="{anchor}">'
                            f'<h2>{escape(group)}</h2><ul class="faq-list">{links}</ul></section>')
        body = (
            '<article class="reader"><header class="article-head"><a href="contents.html">全书目录</a>'
            '<h1>关键知识问答</h1>'
            '<blockquote>遇到训练现象时，按专题找到相应问题。打开问题可查看推导、适用条件和排查示例。</blockquote>'
            '</header><nav class="local-toc" aria-label="问答主题">'
            f'{"".join(toc)}</nav>{"".join(sections)}</article>'
        )
        return self.shell("关键知识问答 · Infra宝典", body, "faq")
