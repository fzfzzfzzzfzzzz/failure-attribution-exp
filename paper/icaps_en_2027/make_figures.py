"""Draw original publication figures as vector PDFs and 300-dpi Markdown previews.
Run with Python, ReportLab, PyMuPDF and Arial or Liberation Sans. No network or training required.
Default data are frozen display values. Pass --refresh in the project to update
the intervals and score margins from the experiment archives.
"""
import csv
import os
import math
import sys
from pathlib import Path
import fitz
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor as hx
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"figures"
OUT.mkdir(exist_ok=True)
DATA=ROOT.parents[1]/"results"
# Use embedded TrueType fonts in the figures, including minus signs and labels.
def register_fonts():
    directories = [
        (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", "arial.ttf", "arialbd.ttf"),
        (Path("/Library/Fonts"), "Arial.ttf", "Arial Bold.ttf"),
        (Path("/System/Library/Fonts/Supplemental"), "Arial.ttf", "Arial Bold.ttf"),
        (Path("/usr/share/fonts/truetype/liberation2"), "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
        (Path("/usr/share/fonts/truetype/liberation"), "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
    ]
    for directory, regular, bold in directories:
        if all((directory / f).is_file() for f in (regular, bold)):
            for name, file in (("s", regular), ("b", bold)):
                pm.registerFont(TTFont(name, str(directory / file)))
            return
    raise RuntimeError("Install Arial or Liberation Sans before regenerating the figures.")

register_fonts()

ink='#172938'; gray='#415669'; grid='#B2C1CB'; light='#EFF3F5'; white='#FFFFFF'
blue='#25578B'; ice='#E9F1F9'; teal='#006E64'; mint='#E1F3EF'; red='#A63E20'; sand='#FBEDE5'
W=238.5
def begin(name,w,h):
    global c,H,target
    target=OUT/(name+'.pdf')
    H=h
    c=canvas.Canvas(str(target),pagesize=(w,h),invariant=1,initialFontName="s")
    c.setTitle(name)
    c.setAuthor('Anonymous')
    c.setLineCap(1)
    c.setLineJoin(1)
def done():
    c.showPage()
    c.save()
    with fitz.open(target) as f:
        assert all(f.extract_font(font[0])[-1] for font in f[0].get_fonts())
        assert not f[0].get_images()
        f[0].get_pixmap(dpi=300).save(str(target.with_suffix('.png')))
def text(x,y,s,z=8.5,color=ink,font='s',a='l',limit=None):
    s=str(s)
    w=pm.stringWidth(s,font,z)
    if limit and w>limit+.15: raise ValueError((s,round(w,2),limit))
    c.setFillColor(hx(color)); c.setFont(font,z)
    x-={'l':0,'m':.5,'r':1}[a]*w
    assert x>=-.1 and x+w<=c._pagesize[0]+.1,(s,x,w,c._pagesize)
    c.drawString(x,H-y-z*.34,s)
def box(x,y,w,h,fill=white,edge=None,r=2,lw=.65):
    c.setLineWidth(lw); c.setFillColor(hx(fill))
    if edge: c.setStrokeColor(hx(edge))
    c.roundRect(x,H-y-h,w,h,r,stroke=int(bool(edge)),fill=1)
def line(x,y,u,v,col=grid,lw=.65,dash=False):
    c.setStrokeColor(hx(col));c.setLineWidth(lw)
    if dash:c.setDash([2,2])
    c.line(x,H-y,u,H-v)
    if dash:c.setDash()
def poly(pts,co):
    p=c.beginPath()
    p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    p.close()
    c.setFillColor(hx(co));c.drawPath(p,fill=1,stroke=0)
def arrow(x,y,u,v,col=gray,lw=.85,head=3.5):
    ang=math.atan2(v-y,u-x);dx=math.cos(ang);dy=math.sin(ang)
    line(x,y,u-.7*head*dx,v-.7*head*dy,col,lw)
    poly([(u,v),(u-head*dx-.52*head*dy,v-head*dy+.52*head*dx),(u-head*dx+.52*head*dy,v-head*dy-.52*head*dx)],col)
def dot(x,y,r,co):
    c.setFillColor(hx(co));c.circle(x,H-y,r,fill=1,stroke=0)
def mid(x,y,s,z=8.5,col=ink,f='s',mx=None):
    text(x,y,s,z,col,f,'m',mx)
def right(x,y,s,z=8.5,col=ink,f='s',mx=None):
    text(x,y,s,z,col,f,'r',mx)
def diamond(x,y,r,co):
    poly([(x-r,y),(x,y-r),(x+r,y),(x,y+r)],co)

def case():
    begin('01_geometry',W,171)
    text(1,6,'Selected steps from the same trace',9.2,ink,'b')
    right(W-1,6,'AG-0048',9,gray,'b')
    line(8,22,8,67,grid,1.1)
    entries=[(1,'The handoff assumes a regular hexagon (side 10).'),
             (4,'The agent tries to read side lengths from the image.'),
             (5,'The terminal reports that the tool is missing.'),
             (7,'That assumption gives an area of 259.81.')]
    for k,(n,desc) in enumerate(entries):
        y=22+15*k
        dot(8,y,6.3,teal if n==7 else gray)
        mid(8,y,n,9,white,'b')
        text(20,y,desc,9,teal if n==7 else ink,'b' if n==7 else 's',limit=217)
    line(1,78,W-1,78,ink,.85)
    text(1,87,'Stage',9,gray,'b')
    mid(122,87,'Available steps',9,gray,'b')
    right(W-1,87,'Top choice',9,gray,'b')
    for row,(name,ids,pick) in enumerate([('Full list',range(1,11),7),('Restrict',[1,4,7],7),('Rescore',[1,4,7],4)]):
        y=104+19*row
        text(1,y,'ABC'[row],9.2,blue,'b')
        text(12,y,name,9,ink,'s',limit=42)
        co=teal if pick==7 else red
        for i in range(1,11):
            x=58+14*(i-1)
            if i not in ids:
                line(x-3.5,y,x+3.5,y,grid,1.1)
            else:
                bg=co if i==pick else (mint if i==7 else light)
                box(x-6.3,y-7,12.6,14,bg,teal if i==7 else None,1.5)
                mid(x,y,i,9,white if i==pick else ink,'b' if i==pick else 's')
        arrow(195,y,208,y,gray)
        mid(221,y,pick,11,co,'b')
    line(1,154,W-1,154,grid)
    text(1,164,'Step 7 is annotated.',9,teal,'b')
    right(W-1,164,'Dashes mark excluded steps.',9,gray)
    done()

def read(f):
    with (DATA/f).open(encoding='utf-8-sig') as inp:
        return list(csv.DictReader(inp))
def effects():
    fs=[('Hybrid',10.45,2.27,18.60,-1.49,-4.55,1.46),('Binary',-3.73,-10.69,3.10,2.24,0,5.15),
        ('MASPrism',6.72,-2.86,16.15,1.49,0,3.79),('TRIAGE',-2.24,-8.89,4.51,.75,-2.99,4.58),
        ('Dependency',-.75,-3.57,1.53,2.99,-2.9,8.96)]
    if '--refresh' in sys.argv:
        rows=sum([read(f+'/analysis/summary.csv') for f in ['hybrid_pruning_20261211','pruning_abcd_20261213/A','external_pruning_20261211']],[])
        for row,arm in zip(fs,['hybrid','binary','masprism_top3','triage','dependency']):
            r=next(k for k in rows if k['stratum']=='all' and k['arm']==arm)
            assert [round(float(r[f'{i}_delta_{j}']),2) for i in ['ab','bc'] for j in ['pp','ci_low','ci_high']]==list(row[1:])
    begin('02_effects',W,142)
    dot(6,6,3.1,blue)
    text(13,6,'Restrict (B − A)',9,blue,'b')
    diamond(126,6,3.8,red)
    text(134,6,'Rescore (C − B)',9,red,'b')
    x=lambda val: 58+(val+12)*5.4
    for val in (-10,-5,0,5,10,15,20):
        u=x(val)
        line(u,16,u,114,ink if val==0 else grid,.9 if val==0 else .5,val!=0)
        mid(u,122,str(val).replace('-','−'),9,gray)
    for i,row in enumerate(fs):
        y=27+i*19
        text(1,y,row[0],9,ink,'b',limit=58)
        for t,co in enumerate((blue,red)):
            v,lo,hi=row[1+3*t:4+3*t]
            a=y+4.0*(2*t-1)
            line(x(lo),a,x(hi),a,co,1.15)
            for e in [lo,hi]:
                line(x(e),a-2.1,x(e),a+2.1,co,.85)
            (diamond if t else dot)(x(v),a,3.25 if t else 2.75,co)
    mid(W/2,136,'Change in accuracy (percentage points)',9,ink)
    done()

def station():
    z=[.0461,.1513,.0624,-.1203]
    if '--refresh' in sys.argv:
        r=next(r for r in read('pruning_abcd_20261213/B/counterexamples.csv') if r['qid'].endswith('0043') and r['drop_b']=='s0007')
        assert [round(float(r[s]),4) for s in r if s.endswith('minus_new_winner')]==z
    begin('03_station',W,105)
    zero=136
    text(1,6,'Removed',9,gray,'b')
    right(zero-6,6,'Step 14 leads',9,red,'b')
    text(zero+7,6,'Step 13 leads',9,teal,'b')
    for k in range(4):
        y=23+k*16.5
        text(1,y,['None','Step 4','Step 7','Both'][k],9)
        d=z[k]
        v=zero+d*368
        co=teal if d>0 else red
        box(min(zero,v),y-4.7,abs(v-zero),9.4,co,None,0)
        (right if d<0 else text)(v+4*(1 if d>0 else -1),y,f'{d:+.4f}'.replace('-','−'),9,co,'b')
    line(zero,14,zero,80,ink,.9)
    mid(zero,85,'0',9,gray)
    mid(W/2,98,'Score gap (step 13 minus step 14)',9,ink)
    done()

def position():
    begin('04_context',W,96)
    text(1,6,'Option order',9,gray,'b')
    mid(146,6,'KEV-9B',9,blue,'b')
    mid(210,6,'KEV-27B',9,blue,'b')
    for row,(order,m,n) in enumerate([('ZXY',13.1,6.0),('XZY',11.9,2.4),('XYZ',0,0)]):
        y=23+21*row
        for j,s in enumerate(order):
            cx=13+j*36
            if j:
                arrow(cx-24,y,cx-13,y,gray,.75,3.1)
            box(cx-11,y-8,22,16,sand if s=='Z' else ice,red if s=='Z' else blue)
            mid(cx,y,s,9,red if s=='Z' else blue,'b')
        for x,v in ((146,m),(210,n)):
            box(x-26,y+5,52,3,light,None,0)
            if v:
                box(x-26,y+5,52*v/15,3,blue,None,0)
            mid(x,y-3,f'{v:.1f}%',9.3,ink,'b')
    line(0.7,79,W-.7,79,grid)
    mid(W/2,89,'Only Z changes. Bars show X–Y rank reversals.',9,gray)
    done()

def structure():
    begin('05_tree',504,187)
    text(1,6,'(a)  Sequential',9.6,ink,'b')
    text(91,6,'Later options can read earlier options. Each option takes 25 tokens in this example.',9,gray)
    nodes=[(1,91,'Shared prefix'),(109,54,'Option 1'),(181,54,'Option 4'),(253,54,'Option 7'),(326,79,'Decision token'),(424,79,'Pointer head')]
    for i,(x,d,txt) in enumerate(nodes):
        bg,fg=((light,gray) if i==0 else (ice,blue) if i<4 else (mint,teal) if i==4 else (ink,white))
        box(x,17,d,19,bg,fg if i!=5 else None,2.5)
        mid(x+d/2,26.5,txt,9,fg,'b',d-3)
        if i:
            arrow(nodes[i-1][0]+nodes[i-1][1],26.5,x-2,26.5,gray)
    for x,s in [(46.5,'Length P'),(136,'Start at P'),(208,'P + 25'),(280,'P + 50'),(365.5,'P + 75'),(463.5,'Score each option')]:
        mid(x,44,s,9,gray)
    line(1,54,503,54,grid)
    text(1,65,'(b)  Tree',9.6,ink,'b')
    text(91,65,'Each option sees the shared prefix and its own tokens. The decision token reads all branches.',9,gray)
    box(1,101,78,39,light,gray,2.5)
    mid(40,109.5,'Shared prefix',9,gray,'b')
    mid(40,120.5,'Task, full trace,',9,gray)
    mid(40,131.5,'instructions',9,gray)
    line(79,120.5,88,120.5,gray)
    line(88,92,88,149,gray)
    for y,lab in [(92,1),(120.5,4),(149,7)]:
        arrow(88,y,99,y)
        box(100,y-10,70,20,ice,blue)
        mid(135,y,'Option '+str(lab)+'  (P)',9,blue,'b',68)
        line(170,y,181,y,blue)
        dot(181,y,1.6,blue)
    line(181,92,181,179,blue,.8)
    line(181,120.5,189,120.5,blue,.8)
    line(189,99,189,142,gray,.8)
    for y,n,s1,s2 in [(99,'8 full attention layers','Read the prefix and all','branches together.'),
                      (142,'24 Gated DeltaNet layers','Read each branch state,','then average the outputs.')]:
        arrow(189,y,198,y)
        box(199,y-18.5,132,37,light,grid)
        mid(265,y-10.5,n,9,ink,'b',128)
        mid(265,y+.25,s1,9,gray)
        mid(265,y+10.5,s2,9,gray)
        line(331,y,340,y,gray)
    line(340,99,340,142,gray)
    arrow(340,120.5,349,120.5,gray)
    box(350,101,61,39,mint,teal)
    mid(380.5,109.5,'Decision',9,teal,'b')
    mid(380.5,120.5,'token',9,teal,'b')
    mid(380.5,131.5,'P + 25',9,teal)
    arrow(411,120.5,423,120.5,teal)
    box(424,101,79,39,ink,None)
    mid(463.5,113.5,'Pointer head',9,white,'b')
    mid(463.5,127.5,'Score each option',9,white)
    line(181,179,463.5,179,blue,.9)
    arrow(463.5,179,463.5,141,blue)
    box(218,171,209,15,white,None)
    mid(322.5,179,'Final token representation of each option',9,blue,'b',205)
    mid(86,179,'All three options start at position P.',9,gray)
    done()

if __name__=='__main__':
    for fig in (case,effects,station,position,structure):
        fig()

