"""Build a standalone bilingual reader for these two manuscript exports (Python 3.9+)."""
import argparse
import base64
from html import escape
from pathlib import Path
import re
import struct


HERE = Path(__file__).resolve().parent


def math(text):
    """Typeset the small TeX subset in this paper, including its three numbered equations."""
    text = re.sub(r'\\(?:begin|end)\{aligned\}|&|\\!', '', text)
    text = re.sub(r'\\[,; ]', '\u2009', text)
    text = re.sub(r'\\sqrt\{(\w)\}', '√' + r'\1', text)
    text = re.sub(r'\^\{\\mathsf\s*\{?T\}?\}', 'ᵀ', text)
    text = text.replace(r'\arg\max', 'arg max').replace(r'\max', 'max')
    for cmd, symbol in [(r'\to', '→'), (r'\in', '∈'), (r'\sum', '∑'), (r'\top', '⊤')]:
        text = text.replace(cmd, symbol)
    text = escape(text.strip()).replace('-', '−')
    text = re.sub(r'(?<![a-zA-Z])([A-Za-z])(?![a-zA-Z])', r'<i>\1</i>', text)
    text = re.sub(r'_\{([^}]+)\}|_(<i>.*?</i>|\d+)', lambda m: '<sub>' + (m[1] or m[2]) + '</sub>', text)
    return '<span class="math">' + text + '</span>'


def inline(text):
    out = []
    for i, part in enumerate(re.split(r'(\$[^$\n]+\$|\*\*.+?\*\*|\*[^*\n]+\*|\[[^\]\n]+\]\(https?://[^\s]+\)|https?://\S+)', text)):
        if not i % 2:
            out.append(escape(part))
        elif part.startswith('$'):
            out.append(math(part[1:-1]))
        elif part.startswith('*'):
            tag = 'b' if part.startswith('**') else 'em'
            out.append('<%s>%s</%s>' % (tag, escape(part.strip('*')), tag))
        else:
            if part.startswith('['):
                label, url = part[1:-1].split('](', 1)
                end = ''
            else:
                label = url = part.rstrip('.,')
                end = part[len(url):]
            out.append(f'<a href="{escape(url)}" target="_blank" rel="noopener">{escape(label)}</a>{end}')
    return ''.join(out)


def table(src):
    rows = [r.strip().strip('|').split('|') for r in src.splitlines()]
    def row(items, tag):
        return '<tr>' + ''.join(f'<{tag}>{inline(c.strip())}</{tag}>' for c in items) + '</tr>'
    head = row(rows[0], 'th')
    body = ''.join(row(items, 'td') for items in rows[2:])
    return f'<div class="scroll" tabindex="0"><table><thead>{head}</thead><tbody>{body}</tbody></table></div>'


def sections(path):
    parts = re.split(r'(?m)^(#{1,3})[ \t]+(.+?)\s*$', path.read_text('utf-8-sig').strip())
    figures = tables = 0
    for depth, title, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        items = []
        for block in re.split(r'\n\s*\n', body.strip()):
            if not block:
                continue
            image = re.fullmatch(r'!\[(.*?)\]\((.+?)\)', block)
            if image:
                figures += 1
                alt, name = image.groups()
                png = (path.parent / name).read_bytes()
                width, height = struct.unpack('>II', png[16:24])
                data = base64.b64encode(png).decode('ascii')
                items.append((f'fig-{figures}', f'<button type="button" class="zoom"><img alt="{escape(alt)}" width="{width}" height="{height}" loading="lazy" src="data:image/png;base64,{data}"></button>'))
            elif block.startswith('|'):
                tables += 1
                items.append((f'tab-{tables}', table(block)))
            elif block.startswith('$$'):
                number = re.search(r'\\tag\{(\d+)\}', block)[1]
                expr = re.sub(r'\\tag\{\d+\}', '', block.strip('$'))
                lines = '<br>'.join(math(t) for t in expr.split('\\\\'))
                items.append((f'eq-{number}', f'<div class="formula"><div>{lines}</div>({number})</div>'))
            elif re.match(r'^\*\*(?:表|图|Figure|Table)\s*\d', block):
                kind, data = items.pop()
                items.append((kind, f'<figure>{data}<figcaption>{inline(block)}</figcaption></figure>'))
            else:
                items.append(('p', '<p>' + inline(block) + '</p>'))
        yield len(depth), title, items


def pair(left, right):
    """Anchor floats and equations by ID. Only pair paragraphs when their counts agree."""
    def groups(blocks):
        text, anchors = [[]], {}
        for key, html in blocks:
            if key == 'p':
                text[-1].append(html)
            else:
                anchors[key] = html
                text.append([])
        return text, anchors

    zh, za = groups(left)
    en, ea = groups(right)
    if list(za) != list(ea):
        yield 'group', ''.join(v for _, v in left), ''.join(v for _, v in right)
        return
    for a, b, key in zip(zh, en, [*za, None]):
        if len(a) == len(b):
            for z, e in zip(a, b):
                yield 'p', z, e
        elif a or b:
            yield 'group', ''.join(a), ''.join(b)
        if key:
            yield key, za[key], ea[key]


def row(kind, left, right):
    anchor = f' id="{kind}"' if '-' in kind else ''
    return (f'<div class="row {kind.split("-")[0]}"{anchor}><div lang="zh-CN">{left}</div>'
            f'<div lang="en">{right}</div></div>')


def build(zh_path, en_path, target):
    zh, en = list(sections(zh_path)), list(sections(en_path))
    if not zh or [z[0] for z in zh] != [e[0] for e in en]:
        raise ValueError('Check that both manuscripts have matching heading levels and order.')
    nav, body = [], []
    for i, ((depth, zt, left), (_, et, right)) in enumerate(zip(zh, en)):
        sid = 's' + str(i)
        text = '首页' if i == 0 else zt
        nav.append(f'<option value="{sid}">{"　" if depth == 3 else ""}{escape(text)}</option>')
        cls = 'refs' if zt == '参考文献' else f'level{depth}'
        body.append(f'<section class="{cls}" id="{sid}">')
        body.append(row('heading', f'<h{depth}>{inline(zt)}</h{depth}>', f'<h{depth}>{inline(et)}</h{depth}>'))
        body.extend(row(*values) for values in pair(left, right))
        body.append('</section>')
    output = TEMPLATE.replace('@@TITLE@@', escape(zh[0][1])).replace('@@MENU@@', ''.join(nav)).replace('@@BODY@@', '\n'.join(body))
    target.write_text(output, encoding='utf-8')
    print(f'{target} / {len(nav)} headings / {output.count("<img ")} images / {output.count("<table>")} tables')


TEMPLATE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>@@TITLE@@ · 中英对照</title>
<style>
*{box-sizing:border-box}
:root{--muted:#586879;--teal:#036958;--edge:#d8e0e6;--gap:clamp(20px,4vw,76px);--pad:clamp(16px,4vw,64px)}
body{margin:0;background:#fcfcfb;color:#182b3b;font:17px/1.8 Georgia,"PingFang SC","Microsoft YaHei",serif}
header,select,option,button,h1,h2,h3,table,figcaption{font-family:Arial,"Microsoft YaHei","PingFang SC",sans-serif}
header{position:sticky;top:0;z-index:2;background:#f5f8f9;border-bottom:1px solid var(--edge);font-size:14px;font-weight:600}
nav,main{margin:auto;max-width:1600px;padding:0 var(--pad)}
nav{height:58px;display:grid;grid-template-columns:1fr 1fr;gap:var(--gap);align-items:center}
nav>div{display:flex;justify-content:space-between;align-items:center;gap:8px;min-width:0}
select{background:white;color:#1c344a;border:1px solid #aebcc8;border-radius:5px;padding:6px;font-size:14px;max-width:75%}
a{color:#115a8a;text-underline-offset:3px}
main{padding-bottom:10vh}
section,.row{scroll-margin-top:65px}
.row{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:var(--gap);padding:14px 0;position:relative;align-items:start}
.row+.row:not(.heading){border-top:1px solid #e3e8ec}
.heading+.row{border-top:none!important}
.row>div{min-width:0;overflow-wrap:anywhere}
[lang="en"]{line-height:1.63}
.row:before{content:"";width:1px;background:var(--edge);position:absolute;inset:0 50%}
.heading{padding-top:38px;padding-bottom:4px}
h1,h2,h3,p,figure{margin:0}
p+p{margin-top:1em}
h1,h2,h3{line-height:1.36;text-wrap:balance}
h1{font-size:clamp(24px,2.3vw,38px);letter-spacing:-.02em}
h2{font-size:clamp(21px,1.65vw,27px);color:var(--teal)}
h3{font-size:19px}
.level1 p{color:var(--muted);font-size:15px}
.level2,.refs{margin-top:15px;border-top:2px solid #9eb2c0}
.level2 .heading,.refs .heading{padding-top:22px}
.refs p{font-size:15px;line-height:1.52}
.math{font-family:"Cambria Math","Times New Roman",serif;font-size:1.06em}
sub{font-size:.75em;vertical-align:-.22em;line-height:0}
.formula{display:flex;align-items:center;justify-content:space-between;gap:10px;line-height:1.84}
.formula>div{flex:1;text-align:center}
.zoom{display:block;border:1px solid var(--edge);padding:12px;background:#fff;cursor:zoom-in;width:100%}
img{display:block;width:100%;height:auto;max-width:525px;margin:auto}
#fig-5 img{max-width:none}
figcaption{padding-top:12px;font-size:14px;line-height:1.65;color:#415264}
figcaption b{color:var(--teal)}
.scroll{max-width:100%;overflow-x:auto}
table{border-collapse:collapse;font-size:14px;line-height:1.45;width:100%;font-variant-numeric:tabular-nums;border-block:1.5px solid #354e64}
th,td{text-align:right;padding:8px 6px;white-space:nowrap}
th{background:#eff4f5;border-bottom:1px solid #a5b5bf;white-space:normal;overflow-wrap:normal}
td:first-child,th:first-child{text-align:left}
tr:nth-child(even){background:#f1f5f7}
dialog{padding:0;border:none;width:min(96vw,1480px);max-width:96vw;max-height:96vh;background:#fff}
dialog::backdrop{background:#142337bc}
dialog button{display:block;margin:9px 10px 0 auto;cursor:pointer;border:0;background:white;color:#224661;padding:6px}
dialog img{max-width:none;min-width:min(780px,130vw);padding:0 14px 14px;cursor:zoom-out}
@media(max-width:840px){
 body{font-size:16px}
 nav{display:flex;justify-content:space-between}
 nav>div{min-width:0}
 nav>div:last-child span,nav>div:first-child span:first-child{display:none}
 select{min-width:0;max-width:100%}
 .row{display:block}
 .row:before{display:none}
 .row>div+div{margin-top:12px}
 .row>div:empty{display:none}
 .heading [lang=en]{margin-top:4px}
 .row:not(.heading)>[lang=en]{border-left:3px solid #adc8c1;padding-left:12px}
}
@media print{
 header,dialog{display:none}
 body{font-size:10pt}
 main{padding:0}
 .row{display:grid;break-inside:avoid}
 .heading{break-after:avoid}
 table,figcaption{font-size:8pt}
 td,th{white-space:normal;padding:3px}
}
</style></head><body>
<header><nav><div><span>中文</span><span>ICAPS 2027　中英对照</span></div><div><span>English</span>
<select id="menu" aria-label="跳至章节">@@MENU@@</select></div></nav></header>
<main>@@BODY@@</main>
<dialog><button type="button">关闭　×</button></dialog>
<script>
const menu=document.querySelector('select'), sections=[...document.querySelectorAll('section')];
menu.onchange=()=>{location.hash=menu.value;document.getElementById(menu.value).scrollIntoView()};
function track(){let n=0;for(const s of sections){if(s.getBoundingClientRect().top>85)break;n++}menu.selectedIndex=Math.max(0,n-1)}
addEventListener('scroll',track,{passive:true});track();
const dialog=document.querySelector('dialog'), preview=new Image();dialog.append(preview);
for(const btn of document.querySelectorAll('.zoom'))btn.onclick=()=>{
 preview.src=btn.firstChild.src;preview.alt=btn.firstChild.alt;dialog.showModal();dialog.scrollTo(0,0)
};
dialog.onclick=()=>dialog.close();
</script></body></html>"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zh', type=Path, default=HERE.parent / 'icaps_zh_2027' / '中文稿.md')
    parser.add_argument('--en', type=Path, default=HERE / 'English.md')
    parser.add_argument('--output', type=Path, default=HERE / 'compare.html')
    opts = parser.parse_args()
    build(opts.zh, opts.en, opts.output)
