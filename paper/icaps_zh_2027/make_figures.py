"""Draw original publication figures as vector PDFs and 300-dpi Markdown previews.
Run with Python, reportlab and PyMuPDF on Windows. No network or training required.
Default data are frozen display values. Pass --refresh in the project to update
the intervals and score margins from the experiment archives.
"""
import csv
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
for nm,fn in [('s','msyh.ttc'),('b','msyhbd.ttc'),('n','arial.ttf'),('nb','arialbd.ttf')]:
    pm.registerFont(TTFont(nm,'C:/Windows/Fonts/'+fn,subfontIndex=0))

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
    begin('01_geometry',W,204)
    text(1,7,'同一份完整对话',9.5,ink,'b')
    right(W-1,7,'AG-0048',9,gray,'nb')
    line(9,27,9,81,grid,1.1)
    entries=[(1,'交接时假设图形为边长 10 的正六边形'),
             (4,'尝试用文字识别工具读取图中的边长'),
             (5,'终端报告找不到工具，没有读出边长'),
             (7,'沿用未经核实的假设，算出面积约 259.81')]
    for k,(n,desc) in enumerate(entries):
        y=26+18*k
        dot(9,y,6.6,teal if n==7 else gray);mid(9,y,n,8.5,white,'nb')
        text(22,y,desc,8.8,teal if n==7 else ink,'b' if n==7 else 's',limit=215)
    line(1,94,W-1,94,ink,.85)
    text(1,105,'判断方式',8.5,gray,'b')
    mid(124,105,'还可以选的步骤',8.5,gray,'b')
    right(W-1,105,'首选',8.5,gray,'b')
    for row,(nam,ids,pick) in enumerate([('全部打分',range(1,11),7),('沿用旧分',[1,4,7],7),('重新打分',[1,4,7],4)]):
        y=123+22*row
        text(1,y,'ABC'[row],9.3,blue,'nb')
        text(12,y,nam,8.5,ink,'s',limit=42)
        co=teal if pick==7 else red
        for i in range(1,11):
            x=59+14.5*(i-1)
            if i not in ids:line(x-3.5,y,x+3.5,y,grid,1.1)
            else:
                bg=co if i==pick else (mint if i==7 else light)
                box(x-6.4,y-7,12.8,14,bg,teal if i==7 else None,1.5)
                mid(x,y,i,8.3,white if i==pick else ink,'nb' if i==pick else 'n')
        arrow(205,y,216,y,gray)
        mid(228,y,pick,11,co,'nb')
    line(1,181,W-1,181,grid)
    text(1,194,'第 7 步为标注答案',8.2,teal,'b')
    right(W-1,194,'短横线表示该步已不能选',8.2,gray)
    done()

def read(f):
    with (DATA/f).open(encoding='utf-8-sig') as inp:
        return list(csv.DictReader(inp))
def effects():
    fs=[('Hybrid',10.45,2.27,18.60,-1.49,-4.55,1.46),('二分',-3.73,-10.69,3.10,2.24,0,5.15),
        ('MASPrism',6.72,-2.86,16.15,1.49,0,3.79),('TRIAGE',-2.24,-8.89,4.51,.75,-2.99,4.58),
        ('依赖追查',-.75,-3.57,1.53,2.99,-2.9,8.96)]
    if '--refresh' in sys.argv:
        rows=sum([read(f+'/analysis/summary.csv') for f in ['hybrid_pruning_20261211','pruning_abcd_20261213/A','external_pruning_20261211']],[])
        for row,arm in zip(fs,['hybrid','binary','masprism_top3','triage','dependency']):
            r=next(k for k in rows if k['stratum']=='all' and k['arm']==arm)
            assert [round(float(r[f'{i}_delta_{j}']),2) for i in ['ab','bc'] for j in ['pp','ci_low','ci_high']]==list(row[1:])
    begin('02_effects',W,164)
    dot(5,7,3.1,blue);text(12,7,'缩小范围  B − A',8.5,blue,'b')
    diamond(125,7,3.8,red);text(133,7,'重新打分  C − B',8.5,red,'b')
    x=lambda val: 53+(val+12)*5.02
    for val in (-10,-5,0,5,10,15,20):
        u=x(val);line(u,19,u,134,ink if val==0 else grid,.9 if val==0 else .45,val!=0)
        mid(u,143,str(val).replace('-','−'),8.3,gray,'n')
    for i,row in enumerate(fs):
        y=31+i*22.8
        text(1,y,row[0],8.4,ink,'b' if i in [1,4] else 'nb',limit=49)
        for t,co in enumerate((blue,red)):
            v,lo,hi=row[1+3*t:4+3*t]
            a=y+4.3*(2*t-1)
            line(x(lo),a,x(hi),a,co,1.15)
            for e in [lo,hi]:line(x(e),a-2.1,x(e),a+2.1,co,.85)
            (diamond if t else dot)(x(v),a,3.25 if t else 2.75,co)
    mid(W/2,158,'答对率的变化（百分点）',8.5,ink)
    done()

def station():
    z=[.0461,.1513,.0624,-.1203]
    if '--refresh' in sys.argv:
        r=next(r for r in read('pruning_abcd_20261213/B/counterexamples.csv') if r['qid'].endswith('0043') and r['drop_b']=='s0007')
        assert [round(float(r[s]),4) for s in r if s.endswith('minus_new_winner')]==z
    begin('03_station',W,126)
    zero=136
    text(1,7,'移出的选项',8.3,gray,'b')
    right(zero-6,7,'第 14 步领先',8.1,red,'b')
    text(zero+7,7,'第 13 步领先',8.1,teal,'b')
    for k in range(4):
        y=28+k*21
        text(1,y,['无','仅第 4 步','仅第 7 步','第 4、7 步'][k],8.5)
        d=z[k];v=zero+d*396;co=teal if d>0 else red
        box(min(zero,v),y-4.8,abs(v-zero),9.6,co,None,0)
        (right if d<0 else text)(v+4*(1 if d>0 else -1),y,f'{d:+.4f}'.replace('-','−'),8.5,co,'nb')
    line(zero,17,zero,100,ink,.9)
    mid(zero,106,'0',8.1,gray,'n')
    mid(W/2,120,'第 13 步得分减去第 14 步得分',8.4,ink)
    done()

def position():
    begin('04_context',W,115)
    text(1,7,'第三项放在哪里',8.4,gray,'b')
    mid(152,7,'9B',9,blue,'nb')
    mid(211,7,'27B',9,blue,'nb')
    for row,(order,m,n) in enumerate([('XAB',13.1,6.0),('AXB',11.9,2.4),('ABX',0,0)]):
        y=29+25*row
        for j,s in enumerate(order):
            cx=13+j*33
            if j:arrow(cx-20,y,cx-13,y,gray,.65,2.8)
            box(cx-11,y-8.5,22,17,sand if s=='X' else ice,red if s=='X' else blue)
            mid(cx,y,{'X':'丙','A':'甲','B':'乙'}[s],9,red if s=='X' else blue,'b')
        for x,v in ((152,m),(211,n)):
            box(x-25,y+5,50,3,light,None,0)
            if v:box(x-25,y+5,50*v/15,3,blue,None,0)
            mid(x,y-3,f'{v:.1f}%',9.2,ink,'nb')
    line(0.7,94,W-.7,94,grid)
    mid(W/2,106,'甲、乙的位置不动，只替换丙的文字',8.5,gray)
    done()

def structure():
    w=504
    begin('05_tree',w,221)
    text(1,7,'(a)   顺序读取',9.6,ink,'b')
    text(99,7,'候选依次接在完整记录后面，后面的候选可以读到前面的候选。',8.7,gray)
    nodes=[(1,83,'任务、对话与指令'),(107,56,'选项 1'),(187,56,'选项 4'),(267,56,'选项 7'),(347,64,'决策标记'),(435,68,'逐项打分')]
    for i,(x,d,txt) in enumerate(nodes):
        bg,fg=((light,gray) if i==0 else (ice,blue) if i<4 else (mint,teal) if i==4 else (ink,white))
        box(x,20,d,22,bg,fg if i!=5 else None,2.5)
        mid(x+d/2,31,txt,8.6,fg,'b',d-3)
        if i: arrow(x-22,31,x-2,31,gray)
    for x,s in [(42,'共享前缀'),(135,'起点 P'),(215,'P + 25'),(295,'P + 50'),(379,'P + 75'),(469,'取最高分')]:
        mid(x,52,s,8.4,gray)
    line(1,64,503,64,grid)
    text(1,77,'(b)   树形读取',9.6,ink,'b')
    text(99,77,'每个选项都从位置 P 开始。分支彼此不可见，只在生成共同的决策表示时汇合。',8.7,gray)
    box(1,123,74,41,light,gray,2.5)
    mid(38,136,'完整对话',9,gray,'b')
    mid(38,151,'任务与指令',8.5,gray)
    line(75,143.5,85,143.5,gray)
    line(85,110,85,177,gray)
    for y,lab in [(110,1),(143.5,4),(177,7)]:
        arrow(85,y,99,y)
        box(100,y-11,70,22,ice,blue)
        mid(135,y,'选项 '+str(lab)+'  (P)',8.3,blue,'b',68)
        line(170,y,185,y,blue)
        dot(185,y,1.8,blue)
    line(185,110,185,207,blue,.8)
    line(185,143.5,193,143.5,blue,.8)
    line(193,119,193,168,gray,.8)
    for y,n,s1,s2 in [(119,'8 层全注意力','共同读取前缀和所有分支',''),(168,'24 层 Gated DeltaNet','分别读取各分支状态','再平均本层读出的结果')]:
        arrow(193,y,204,y)
        box(205,y-20,127,40,light,grid)
        mid(268.5,y-(10 if s2 else 6),n,8.7,ink,'b')
        mid(268.5,y+(1 if s2 else 7),s1,8.4,gray)
        if s2:mid(268.5,y+12,s2,8.4,gray)
        line(332,y,342,y,gray)
    line(342,119,342,168,gray)
    arrow(342,143.5,354,143.5,gray)
    box(355,122,59,43,mint,teal)
    mid(384.5,135,'决策表示',8.7,teal,'b')
    mid(384.5,151,'P + 25',8.7,teal,'nb')
    arrow(414,143.5,433,143.5,teal)
    box(434,122,69,43,ink,None)
    mid(468.5,135,'原指针头',8.9,white,'b')
    mid(468.5,151,'逐项打分',8.6,white)
    line(185,207,468.5,207,blue,.9)
    arrow(468.5,207,468.5,166,blue)
    box(243,198,168,18,white,None)
    mid(327,207,'每个选项末尾的表示分别送入打分头',8.5,blue,'b')
    mid(86,207,'每条分支均保留同一份完整对话',8.3,gray)
    done()
if __name__=='__main__':
    for fig in (case,effects,station,position,structure):
        fig()

