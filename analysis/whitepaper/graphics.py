"""Vector layouts for the MoRE metrics white paper."""
from evidence import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor,Color
from reportlab.lib.utils import simpleSplit
from pathlib import Path
import math
W,H=636,852
X,R=44,592
w=R-X
for name,f in [('S','segoeui'),('B','segoeuib'),('G','georgia'),('GB','georgiab'),('I','georgiai'),('M','consola')]:
    fm.registerFont(TTFont(name,'C:/Windows/Fonts/'+f+'.ttf'))
doc=out/'MoRE_Metrics_White_Paper.pdf'
c=Canvas(str(doc),pagesize=(W,H),pageCompression=1)
c.setTitle('Routing and recursion | A MoRE metrics white paper')
c.setSubject('WikiText-103, opdiff-v4 and the more6-v1 pilot')
c.setAuthor('MoRE research analysis')
ink='#142D40';dk='#0C2537';txt='#263E4D';dim='#486171';paper='#FAFBF9';white='#FFFFFF';hair='#D6E0E1';mist='#EFF4F4';cool='#E5F3F1';teal='#006B64';rust='#B54720';blue='#365AB0';mint='#83DED0'
pal={'moe':blue,'mor':rust,'more':teal}
page=0
errors=[]
def col(v):return HexColor(v) if isinstance(v,str) else v
def shade(h,t):
    z=col(h)
    return Color(*[1-(1-i)*min(1,max(t,0)) for i in (z.red,z.green,z.blue)])
def box(x,y,width,height,fill):
    c.setFillColor(col(fill));c.rect(x,H-y-height,width,height,fill=1,stroke=0)
def line(x,y,x2,y2,color=hair,th=.6,dash=None):
    c.setLineWidth(th);c.setStrokeColor(col(color))
    if dash:c.setDash(dash)
    c.line(x,H-y,x2,H-y2);c.setDash()
def dot(x,y,r,fill,stroke=None,th=.8):
    c.setFillColor(col(fill));c.setStrokeColor(col(stroke or fill));c.setLineWidth(th)
    c.circle(x,H-y,r,fill=1,stroke=bool(stroke))
def tw(s,f='S',z=10):return fm.stringWidth(str(s),f,z)
def text(x,y,s,z=10,f='S',color=ink,align='l',limit=None):
    s=str(s)
    if limit and tw(s,f,z)>limit:
        new=z*limit/tw(s,f,z)
        if new<z*.84:errors.append(('shrink',page,round(new,2),s[:58]))
        z=new
    if align=='r':x-=tw(s,f,z)
    if align=='c':x-=tw(s,f,z)/2
    if x<0 or x+tw(s,f,z)>W or y>H:errors.append(('outside',page,x,y,s[:44]))
    c.setFont(f,z);c.setFillColor(col(color));c.drawString(x,H-y,s)
def para(y,s,x=X,width=w,z=11.2,ld=15.3,f='S',color=txt,until=None):
    for t in simpleSplit(s,f,z,width):
        text(x,y,t,z,f,color)
        y+=ld
    if until and y-ld>until:errors.append(('para',page,round(y-ld,1),until,s[:48]))
    return y
def tag(y,s,x=X,color=teal):
    text(x,y,s.upper(),9.1,'B',color)
def title(y,s,x=X,limit=w):text(x,y,s,15.6,'GB',ink,limit=limit)
def small(y,s,x=X,width=w,until=None):
    return para(y,s,x,width,9.2,12.2,'S',dim,until)
def header(section,title1,deck,ref):
    global page
    page+=1
    c.bookmarkPage('p'+str(page));c.addOutlineEntry(title1,'p'+str(page),0)
    box(0,0,W,H,paper)
    box(X,30,12,12,teal);box(X+3,33,6,6,paper)
    text(X+20,40,'MoRE    /    METRICS WHITE PAPER',9,'B')
    text(R,40,section.upper(),9,'B',teal,'r')
    line(X,54,R,54,ink,.8)
    text(X,93,title1,26,'G',ink,limit=w)
    para(117,deck,z=11.6,ld=15.4,until=150)
    line(X,808,R,808,ink,.6)
    text(X,826,ref,8.2,'S',dim,limit=485)
    text(R,826,f'{page:02d}    /    15',8.6,'B',ink,'r')
def done():c.showPage()
def key(y,x=X,arms=A):
    for a in arms:
        dot(x+4,y-3,3.9,pal[a])
        text(x+13,y,N[a],9.6,'B',pal[a])
        x+=61
def tb(y,heads,rows,widths=None,h=22,z=10.1,x=X,wide=w,highlight=(),left=(0,)):
    widths=widths or [wide/len(heads)]*len(heads)
    assert abs(sum(widths)-wide)<.01,(sum(widths),wide)
    for j,row in enumerate([heads]+list(rows)):
        assert len(row)==len(heads)
        box(x,y,wide,h,ink if j==0 else cool if j in highlight else white if j%2 else mist)
        xx=x
        for i,(s,ww) in enumerate(zip(row,widths)):
            v=str(s)
            a=next((k for k in A if N[k]==s),None)
            ff='B' if not j or i==0 or j in highlight else 'S'
            clr=white if j==0 else pal[a] if a else ink if i==0 else txt
            text(xx+8 if i in left else xx+ww-8,y+h/2+z*.34,v,z if j else z*.94,ff,clr,'l' if i in left else 'r',ww-15)
            xx+=ww
        y+=h
    line(x,y,x+wide,y)
    return y
def note(y,heading,body,height=85):
    box(X,y,w,height,cool);box(X,y,3,height,teal)
    text(X+15,y+21,heading,11,'B',teal,limit=w-30)
    para(y+39,body,X+15,w-30,10.4,14,'S',ink,y+height-7)
def pair(y,l,r,bottom=790):
    for i,(head,body) in enumerate([l,r]):
        x=X+282*i
        line(x,y,x+266,y,teal,1)
        text(x,y+22,head,12.3,'B',ink,limit=264)
        para(y+42,body,x,262,10.8,14.8,'S',txt,bottom)
def fmt(t,a,k=V,d=3,mul=1,pm=True):
    v=vs(t,a,k)
    if len(v)!=5:return 'N/A'
    return f'{mean(v)*mul:.{d}f}'+(f' ± {sd(v)*mul:.{d}f}' if pm else '')
def mr(t,defs,z=10.2,h=22,y=180,arms=A,first=173):
    return tb(y,['Measure']+[N[a] for a in arms],[[row[0]]+[fmt(t,a,*row[1:]) for a in arms] for row in defs],[first]+[(w-first)/len(arms)]*len(arms),h,z)
def lines(x,y,width,height,series,labels,yticks,caption='',suffix='',marks=True,band=None,refs=None):
    if caption:text(x,y-10,caption,9.8,'B',dim,limit=width)
    left=x+34;right=x+width-12
    xx=lambda i:left+(right-left)*i/(len(labels)-1)
    yy=lambda v:y+height-height*(v-yticks[0])/(yticks[-1]-yticks[0])
    if band:
        a,lab=band;edge=xx(a-.5);box(edge,y,right-edge,height,'#E5EDED')
        text((edge+right)/2,y+14,lab,8.3,'B',dim,'c',right-edge-8)
    for t in yticks:
        line(left,yy(t),right,yy(t))
        text(left-6,yy(t)+3,str(t)+suffix,8.5,'S',dim,'r',30)
    for i,lab in enumerate(labels):
        if lab!='':text(xx(i),y+height+15,lab,8.9,'S',dim,'c')
    for a,val in (refs or {}).items():
        line(left,yy(val),right,yy(val),pal[a],1,[3,2])
    for a,vals in series.items():
        assert len(vals)==len(labels)
        for i,val in enumerate(vals):
            if val>yticks[-1]+.0001 or val<yticks[0]-.0001: errors.append(('scale',page,a,val,caption))
            if i:line(xx(i-1),yy(vals[i-1]),xx(i),yy(val),pal[a],1.9)
            if marks:dot(xx(i),yy(val),3.3,pal[a],paper,.7)
def strip(y,t,lo,hi,ticks,label,k=V):
    title(y,label)
    text(R,y,'Lower is better',9.2,'B',dim,'r')
    x1,x2=X+66,R-131
    xx=lambda v:x1+(x2-x1)*(v-lo)/(hi-lo)
    for b in ticks:
        line(xx(b),y+16,xx(b),y+114)
        text(xx(b),y+129,str(b),8.5,'S',dim,'c')
    for j,a in enumerate(A):
        cy=y+32+j*33
        text(X,cy+4,N[a],11,'B',pal[a])
        line(x1,cy,x2,cy,hair,.6)
        vals=vs(t,a,k)
        for i,v in enumerate(vals):
            dot(xx(v),cy+(i-2)*2.9,3.4,shade(pal[a],.5),pal[a],.7)
        px=xx(mean(vals));line(px,cy-10,px,cy+10,ink,1.8)
        text(R,cy+4,fmt(t,a,k,6 if t==PIL else 4),10.8,'B',ink,'r',124)
def bars(x,y,width,labels,values,mx,display,colors=None,h=27):
    colors=colors or [pal[a] for a in A]
    for j,v in enumerate(values):
        top=y+j*h
        text(x,top+10,labels[j],10.1,'B',colors[j],limit=78)
        ln=width-166
        box(x+80,top,ln,12,mist)
        box(x+80,top,ln*v/mx,12,colors[j])
        text(x+width,top+10,display(v),10.2,'B',ink,'r',82)
def by(t,a,k):return [M(t,a,i) for i in k]
def pct(v):return f'{100*v:.1f}%'
def matrix(t,a,x,y,width):
    q=[r for r in cnt if r['task']==t and r['architecture']==a]
    n=len(q[0]['counts']);assert len(q)==5
    cw=(width-63)/n;ch=23
    text(x,y,N[a],11.3,'B',pal[a])
    text(x+width,y,'Matched expert slot',8.6,'S',dim,'r')
    for col0 in range(n):text(x+63+(col0+.5)*cw,y+17,col0+1,8.8,'B',dim,'c')
    for j in range(n):
        ty=y+23+ch*j
        text(x,ty+15,labels[t][j],8.8,'B',dim,limit=59)
        for k in range(n):
            v=mean(r['counts'][j][r['assignment'][k]]/sum(r['counts'][j]) for r in q)
            xx=x+63+k*cw;strength=min(v/.65,1)**.72
            box(xx,ty,cw-1,ch-1,shade(pal[a],.045+.955*strength))
            text(xx+cw*.5,ty+14.1,round(100*v),8.7,'B' if k==j else 'S',white if strength>.65 else ink,'c')
    return y+23+n*ch
labels={L:['Function','Noun','Verb','Modifier','Punct.','Num./sub.'],O:['Bitwise','Shift / min','Add / sub','Multiply','Div / mod','Sort / med','F / GCD']}
def matchtable(t,y):
    rows=[]
    for i,label in enumerate(labels[t]):
        row=[label]
        for a in ['moe','more']:
            items=[v for v in pr if v['task']==t and v['architecture']==N[a] and v['mapping']=='per_family_matched' and v['family'].startswith(('L' if t==L else 'E')+str(i+1)+'_')]
            assert len(items)==5
            row.extend([f'{mean(r[k] for r in items):.3f}' for k in ('precision','recall','f1')])
        rows.append(row)
    return tb(y,['Family','MoE P','MoE R','MoE F1','MoRE P','MoRE R','MoRE F1'],rows,[110]+[73]*6,20,9.7)
def kstat(a,k,kind='acc'):
    src='val' if k<=4 else 'ood_interp' if k==5 else 'ood_extrap'
    pref=(src+'/accuracy_by_op/' if kind=='acc' else ('recursion' if k<=4 else src)+'/avg_depth_by_op/')
    return M(O,a,pref+'F'+str(k))
