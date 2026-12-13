"""Render this manuscript as a regular Markdown copy for reading and revision.
Write to an explicitly requested file, refusing to overwrite an existing copy.
Use after a complete XeLaTeX/BibTeX build.
"""
import re
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
def load(n):
    return (HERE/n).read_text('utf-8')
aux=load('main.aux')
labels=dict(re.findall(r'\\newlabel\{([\w:]+)\}\{\{(\d+)\}',aux))
bbl=load('main.bbl')
bibfile=load('references.bib')
addresses={}
for item in re.split(r'(?m)^@\w+\{',bibfile)[1:]:
    key=item.split(',')[0]
    urls=re.findall(r'\burl\s*=\s*\{([^}]+)',item)
    if urls: addresses[key]=urls[0]
    else:
        doi=re.findall(r'\bdoi\s*=\s*\{([^}]+)',item)
        if doi:addresses[key]='https://doi.org/'+doi[0]
citations={}
refs=[]
def simplify(s):
    s=re.sub(r'\\natexlab\{([a-z])\}',r'\1',s)
    s=re.sub(r'\\(url|emph)\{([^{}]+)\}',r'\2',s)
    return ' '.join(s.replace(r'\emph','').replace(r'\newblock',' ').replace('{','').replace('}','').replace('~',' ').replace(r'\&','&').replace('--','–').split())
for item in bbl.split(r'\bibitem[')[1:]:
    a,v=item.split(']{',1)
    key,rec=v.split('}',1)
    c=simplify(a)
    author,year=c.split('(',1)
    year=year.split(')')[0]
    citations[key]=author,year
    desc=simplify(rec.split(r'\end{thebibliography}')[0])
    if key in addresses and addresses[key] not in desc:
        desc+=' [Source]('+addresses[key]+')'
    refs.append(desc)
def cite(m):
    kind,keys=m.groups()
    pairs=[citations[key] for key in keys.split(',')]
    if kind=='t':return pairs[0][0]+' ('+pairs[0][1]+')'
    return '('+'; '.join(name+' '+year for name,year in pairs)+')'
def line(s):
    s=re.sub(r'\\cite([pt])\{([^}]+)\}',cite,s)
    s=re.sub(r'\\eqref\{([^}]+)\}',lambda m:'('+labels[m[1]]+')',s)
    s=re.sub(r'\\ref\{([^}]+)\}',lambda m:labels[m[1]],s)
    return s.replace('~',' ').replace('--','–').replace(r'\%','%').replace(r'\&','&')
def table(block,key):
    body=block.split(r'\begin{tabular*}',1)[1].split(r'\end{tabular*}',1)[0]
    rows=[]
    for t in body.splitlines():
        if not t.endswith(r'\\') or r'\multicolumn' in t: continue
        row=[line(c.strip()).replace('!AMP!','&') for c in t[:-2].replace(r'\&','!AMP!').split('&')]
        rows.append(row)
    if key=='tab:real':
        rows[0]=['Filter','Eligible lists','Sequential switches','Tree switches','Sequential correct','Tree correct','Tree minus sequential and 95% interval (points)']
    assert all(len(r)==len(rows[0]) for r in rows)
    rows.insert(1,[':---']+['---:']*(len(rows[0])-1))
    return '\n'.join('| '+' | '.join(row)+' |' for row in rows)
blocks={}
def get(m):
    b=m[0]
    name=re.search(r'\\label\{([^}]+)\}',b)[1]
    cap=re.search(r'\\caption\{(.*)\}',b)[1]
    typ='Figure' if name.startswith('fig:') else 'Table'
    n=labels[name]
    if typ=='Figure':
        path=re.search(r'\{(figures/.*?).pdf\}',b)[1]+'.png'
        assert (HERE/path).is_file()
        content='!['+typ+' '+n+' '+line(cap).split('. ')[0]+']('+path+')'
    else:content=table(b,name)
    blocks[name]=content+'\n\n**'+typ+' '+n+'** '+line(cap)
    return ''
src=load('main.tex')
title=re.search(r'\\title\{(.*?)\}',src)[1]
src=re.sub(r'\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}',get,src,flags=re.S)
def eq(m):
    content=m[1].strip().split(r'\label')[0].strip()
    key=re.search(r'\\label\{([^}]+)\}',m[1])[1]
    return '\n$$\n'+content+'\\tag{'+labels[key]+'}\n$$\n'
src=re.sub(r'\\begin\{equation\}(.*?)\\end\{equation\}',eq,src,flags=re.S)
src=src.split(r'\begin{abstract}')[1].split(r'\bibliography{')[0].replace(r'\end{abstract}','')
out=['# '+title,'Anonymous submission','## Abstract']
num=sub=0
used=set()
for s in src.splitlines():
    if not s.strip(): continue
    if s.startswith(r'\section{'):
        num+=1
        sub=0
        out.append('## '+str(num)+' '+s[9:-1])
    elif s.startswith(r'\subsection{'):
        sub+=1
        out.append('### '+str(num)+'.'+str(sub)+' '+s[12:-1])
    elif s.startswith('$$\n') or s.strip()=='$$':
        out.append(s)
    else:
        out.append(line(s))
        for key in re.findall(r'\\ref\{([^}]+)\}',s):
            if key not in used:
                out.append(blocks[key])
                used.add(key)
assert used==set(blocks),(set(blocks)-used)
out.extend(['## References',*refs])
doc='\n\n'.join(out)+'\n'
doc=re.sub(r'\$\$\n\n(.*?)\n\n\$\$',lambda m:'$$\n'+m[1].replace('\n\n','\n')+'\n$$',doc,flags=re.S)
assert not re.search(r'\\(ref|citep|citet|caption|end\{table|label|includegraphics)',doc)
assert len(refs)==27 and len(blocks)==12
p=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'English_new.md'
with p.open('x',encoding='utf-8',newline='\n') as f:f.write(doc)
print(p,len(doc))
