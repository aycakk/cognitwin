# -*- coding: utf-8 -*-
"""CogniTwin capstone DEFENSE deck v3 — jury-oriented.
Same visual style. Adds: Why Generic AI Not Enough, Why Governance Matters,
Why Multiple Workspaces, Scientific & Engineering Contributions, Demonstration Strategy.
Rebalances Agile (3→2). Every content slide states the jury question it eliminates.
Numbers anchored to DEFENSE_EVIDENCE_PACK; limitations kept; no inflated claims."""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

INK="0F1B3D"; NAVY="1E2761"; ACCENT="22D3EE"; TEAL="0E7490"; AMBER="F59E0B"
WHITE="FFFFFF"; PANEL="F1F5F9"; PANEL2="E8EDF5"; MUTED="64748B"; TEXT="1E293B"
RED="EF4444"; GREEN="10B981"; ICE="CADCFC"; CODE="0B1220"
BLUE="2563EB"; AGREEN="15803D"; PURPLE="7C3AED"; ORANGE="EA580C"
HF="Georgia"; BF="Calibri"; MF="Consolas"
EMU=914400; SW,SH=13.333,7.5

prs=Presentation(); prs.slide_width=Emu(int(SW*EMU)); prs.slide_height=Emu(int(SH*EMU))
BLANK=prs.slide_layouts[6]
def rgb(h): return RGBColor.from_string(h)
def slide(bg=WHITE):
    s=prs.slides.add_slide(BLANK); s.background.fill.solid(); s.background.fill.fore_color.rgb=rgb(bg); return s
def box(s,x,y,w,h,fill=None,line=None,lw=1.0,shape=MSO_SHAPE.RECTANGLE,shadow=False):
    sp=s.shapes.add_shape(shape,Inches(x),Inches(y),Inches(w),Inches(h))
    if fill is None: sp.fill.background()
    else: sp.fill.solid(); sp.fill.fore_color.rgb=rgb(fill)
    if line is None: sp.line.fill.background()
    else: sp.line.color.rgb=rgb(line); sp.line.width=Pt(lw)
    sp.shadow.inherit=False
    if shadow:
        el=sp._element.spPr; ef=el.makeelement(qn('a:effectLst'),{}); el.append(ef)
        sh=ef.makeelement(qn('a:outerShdw'),{'blurRad':'90000','dist':'38100','dir':'5400000','rotWithShape':'0'}); ef.append(sh)
        clr=sh.makeelement(qn('a:srgbClr'),{'val':'1E293B'}); sh.append(clr)
        a=clr.makeelement(qn('a:alpha'),{'val':'20000'}); clr.append(a)
    return sp
def txt(s,x,y,w,h,runs,size=14,color=TEXT,bold=False,italic=False,font=BF,
        align=PP_ALIGN.LEFT,anchor=MSO_ANCHOR.TOP,spacing=None,line_spacing=None,wrap=True):
    tb=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=tb.text_frame
    tf.word_wrap=wrap; tf.vertical_anchor=anchor
    tf.margin_left=0; tf.margin_right=0; tf.margin_top=0; tf.margin_bottom=0
    if isinstance(runs,str): runs=[(runs,{})]
    first=True
    for line in runs:
        text,opts=line
        p=tf.paragraphs[0] if first else tf.add_paragraph(); first=False
        p.alignment=opts.get("align",align)
        if line_spacing: p.line_spacing=line_spacing
        if opts.get("space_after") is not None: p.space_after=Pt(opts["space_after"])
        if opts.get("space_before") is not None: p.space_before=Pt(opts["space_before"])
        segs=opts.get("segs") or [(text,{})]
        for st,seg in segs:
            r=p.add_run(); r.text=st; f=r.font
            f.name=seg.get("font",opts.get("font",font)); f.size=Pt(seg.get("size",opts.get("size",size)))
            f.bold=seg.get("bold",opts.get("bold",bold)); f.italic=seg.get("italic",opts.get("italic",italic))
            f.color.rgb=rgb(seg.get("color",opts.get("color",color)))
            if spacing is not None:
                rPr=r._r.get_or_add_rPr(); rPr.set('spc',str(int(spacing*100)))
    return tb
def footer(s,n,dark=False):
    c=ICE if dark else MUTED
    txt(s,0.55,7.12,9,0.3,"CogniTwin — Ontology-Governed Personal Expert Agent Platform",size=8.5,color=c)
    txt(s,11.4,7.12,1.4,0.3,[(f"{n:02d}",{})],size=8.5,color=c,align=PP_ALIGN.RIGHT)
    box(s,12.78,7.18,0.07,0.07,fill=ACCENT,shape=MSO_SHAPE.OVAL)
def kicker(s,label):
    txt(s,0.55,0.5,12,0.3,[(label,{})],size=11,color=TEAL,bold=True,spacing=2)
def title(s,t,size=30,w=12.2):
    txt(s,0.55,0.82,w,1.0,[(t,{})],size=size,color=NAVY,bold=True,font=HF)
def jq(s,q):  # jury question this slide eliminates (muted one-liner above footer)
    txt(s,0.55,6.66,12.25,0.32,[("",{"segs":[("✓  Yanıtlanan jüri sorusu:  ",{"color":TEAL,"bold":True,"italic":True}),("“"+q+"”",{"color":MUTED,"italic":True})]})],size=9.5)
def chip(s,x,y,w,h,label,fill=PANEL,color=TEXT,size=11,bold=True,mono=False,line=None,align=PP_ALIGN.CENTER):
    box(s,x,y,w,h,fill=fill,line=line,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,x+0.08,y,w-0.16,h,[(label,{})],size=size,color=color,bold=bold,font=(MF if mono else BF),align=align,anchor=MSO_ANCHOR.MIDDLE)
def code_chip(s,x,y,w,paths,h=0.42,label="CODE"):
    box(s,x,y,w,h,fill=CODE,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    box(s,x,y,0.66,h,fill=TEAL,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,x,y,0.66,h,[(label,{})],size=8,color=WHITE,bold=True,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
    txt(s,x+0.76,y,w-0.86,h,[(paths,{})],size=9.5,color=ICE,font=MF,anchor=MSO_ANCHOR.MIDDLE)
def stat(s,x,y,w,value,label,vcolor=NAVY,h=1.35,fill=PANEL):
    box(s,x,y,w,h,fill=fill,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    txt(s,x,y+0.16,w,0.66,[(value,{})],size=32,color=vcolor,bold=True,font=HF,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
    txt(s,x+0.12,y+0.86,w-0.24,0.42,[(label,{})],size=10,color=MUTED,bold=True,align=PP_ALIGN.CENTER)
def arrow(s,x,y,w,h,fill=ACCENT,shape=MSO_SHAPE.RIGHT_ARROW):
    box(s,x,y,w,h,fill=fill,shape=shape)
def card(s,x,y,w,h,head,lines,headcolor=NAVY,fill=WHITE,accent=ACCENT,bodysize=11.5):
    box(s,x,y,w,h,fill=fill,line=PANEL2,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    box(s,x,y,0.09,h,fill=accent)
    txt(s,x+0.28,y+0.18,w-0.45,0.4,[(head,{})],size=14.5,color=headcolor,bold=True,font=HF)
    runs=[(ln,{"space_after":4}) for ln in lines]
    txt(s,x+0.28,y+0.66,w-0.5,h-0.8,runs,size=bodysize,color=TEXT,line_spacing=1.05)
def bullets(s,x,y,w,h,items,size=14,color=TEXT,gap=7,lh=1.06):
    runs=[]
    for it in items:
        t,sub=(it if isinstance(it,tuple) else (it,False))
        runs.append((t,{"space_after":gap,"segs":[("▸  ",{"color":ACCENT,"bold":True}),(t,{"color":(MUTED if sub else color)})]}))
    txt(s,x,y,w,h,runs,size=size,line_spacing=lh)
PNUM=[0]
def page(): PNUM[0]+=1; return PNUM[0]
def divider(no,name,sub):
    s=slide(INK); box(s,0,0,SW,SH,fill=INK)
    box(s,SW-4.6,-1.2,5.6,5.6,fill="16265A",shape=MSO_SHAPE.OVAL)
    box(s,SW-3.0,2.6,4.2,4.2,fill="1B2E68",shape=MSO_SHAPE.OVAL)
    txt(s,0.9,2.0,3,2,[(f"{no}",{})],size=120,color="2B3F7A",bold=True,font=HF)
    txt(s,3.2,2.65,9,0.4,[(f"PART {no}",{})],size=14,color=ACCENT,bold=True,spacing=3)
    txt(s,3.2,3.1,9.6,1.1,[(name,{})],size=34,color=WHITE,bold=True,font=HF)
    box(s,3.25,4.05,3.0,0.02,fill=TEAL)
    txt(s,3.22,4.22,8.9,0.8,[(sub,{})],size=13.5,color=ICE,italic=True)
    return s
def pipeline_col(s,x,y,w,color,header,steps,sh=0.46,gap=0.12):
    box(s,x,y,w,0.5,fill=color,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,x,y,w,0.5,[(header,{})],size=12.5,color=WHITE,bold=True,font=HF,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
    for i,st in enumerate(steps):
        by=y+0.62+i*(sh+gap)
        box(s,x,by,w,sh,fill=PANEL,line=color,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        txt(s,x+0.12,by,w-0.24,sh,[(st,{})],size=9.8,color=TEXT,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
        if i<len(steps)-1:
            txt(s,x,by+sh-0.02,w,0.14,[("↓",{})],size=10,color=color,bold=True,align=PP_ALIGN.CENTER)

# small comparison table helper
def cmp_table(s,x,y,rows,cws,rh=0.6,hl_last=True,hlcolor=TEAL,hlfill_o="E6F7EE",hlfill_e="D7F2E2",size=10.6):
    for ri,row in enumerate(rows):
        cx=x
        for ci,cell in enumerate(row):
            last=(ci==len(row)-1) and hl_last
            if ri==0: f=NAVY; col=WHITE
            else: f=(((hlfill_o if last else WHITE)) if ri%2 else ((hlfill_e if last else PANEL))); col=(hlcolor if last else TEXT)
            box(s,cx,y+ri*rh,cws[ci],rh,fill=f,line="D6DEEA",lw=0.75)
            txt(s,cx+0.14,y+ri*rh,cws[ci]-0.24,rh,[(cell,{})],size=(11 if ri==0 else size),color=col,bold=(ri==0 or ci==0 or last),anchor=MSO_ANCHOR.MIDDLE)
            cx+=cws[ci]

ASSETS=os.path.join(os.path.dirname(os.path.abspath(__file__)),"assets")
PORTAL=os.path.join(ASSETS,"portal.png"); COCKPIT=os.path.join(ASSETS,"cockpit.png")
def shot(s,path,x,y,w,h,frame="334155"):
    if os.path.exists(path):
        s.shapes.add_picture(path,Inches(x),Inches(y),Inches(w),Inches(h))
        box(s,x,y,w,h,fill=None,line=frame,lw=1.25)
    else:
        box(s,x,y,w,h,fill="0B1220",line=frame,lw=1.25,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        txt(s,x,y+h/2-0.45,w,0.9,[("[ EKRAN GÖRÜNTÜSÜ ]",{"align":PP_ALIGN.CENTER}),
            ("assets/"+os.path.basename(path)+" kaydedilince buraya gelecek",{"align":PP_ALIGN.CENTER,"size":10,"color":MUTED})],
            size=13,color=ICE,bold=True,anchor=MSO_ANCHOR.MIDDLE)

# ================= 1. COVER =================
s=slide(INK); box(s,0,0,SW,SH,fill=INK)
for d,c in [(7.0,"16265A"),(5.4,"1B2E68"),(3.8,"22376F")]:
    box(s,SW-d/2-0.2,-d/2+1.0,d,d,fill=c,shape=MSO_SHAPE.OVAL)
txt(s,0.9,1.55,11,0.4,[("CAPSTONE PROJECT  ·  DEFENSE PRESENTATION",{})],size=13,color=ACCENT,bold=True,spacing=3)
txt(s,0.9,2.15,11.4,1.9,[("CogniTwin",{})],size=66,color=WHITE,bold=True,font=HF)
txt(s,0.92,3.45,11.4,1.0,
    [("Ontology-Governed Personal Expert Agent Platform",{"color":ICE,"size":22}),
     ("Development of a System for Building Personal Expert Agents",{"color":MUTED,"size":13,"italic":True,"space_before":4})],font=HF)
box(s,0.95,5.05,5.4,0.022,fill=TEAL)
txt(s,0.9,5.3,8,1.2,
    [("Ayça Kayacalı 2100005319   ·   Melih Sarp 2100005410   ·   İlayda Karahan 2100004517",{"size":13,"color":WHITE,"space_after":5}),
     ("Advisor: Dr. Yusuf Altunel  —  Computer Engineering",{"size":12,"color":ICE}),
     ("İstanbul Kültür University  ·  2026 Spring",{"size":12,"color":MUTED,"space_before":2})])
chip(s,9.7,5.45,2.85,0.95,"",fill="16265A")
txt(s,9.85,5.55,2.6,0.8,[("LOCAL · OFFLINE-FIRST",{"color":ACCENT,"size":11,"bold":True,"align":PP_ALIGN.CENTER}),
    ("Ollama · ChromaDB · rdflib · FastAPI",{"color":ICE,"size":9.5,"align":PP_ALIGN.CENTER,"space_before":3})])

# ================= 1b. INTRO — LIVE PORTAL =================
s=slide(); kicker(s,"GİRİŞ · LIVE PORTAL")
title(s,"CogniTwin Platform — Tek Giriş, Dört Workspace",size=26)
shot(s,PORTAL,1.97,1.5,9.4,4.97)
jq(s,"Bu gerçek, çalışan bir ürün mü? — Evet: tek portaldan dört self-contained workspace açılır.")
footer(s,page())

# ================= 2. AGENDA =================
s=slide(); kicker(s,"AGENDA"); title(s,"Savunma Akışı — Platform Hikâyesi")
secs=[("01","Motivation & Vision","Neden CogniTwin · generic AI neden yetersiz · platform değeri"),
      ("02","Platform Architecture","Data-flow · ontology · memory · provider-agnostic LLM"),
      ("03","Validation & Governance","Neden governance · 14-gate array · policy + audit"),
      ("04","Workspaces","Student · HR · Buyer · Agile (paylaşılan çekirdek)"),
      ("05","Evidence & Contributions","Ölçülen kanıt · demo · bilimsel/mühendislik katkı · sonuç")]
y=1.95
for i,(n,h,d) in enumerate(secs):
    yy=y+i*0.98
    box(s,0.55,yy,0.9,0.82,fill=NAVY,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,0.55,yy,0.9,0.82,[(n,{})],size=20,color=ACCENT,bold=True,font=HF,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
    box(s,1.55,yy,11.25,0.82,fill=PANEL,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,1.85,yy+0.1,7,0.4,[(h,{})],size=15,color=NAVY,bold=True,font=HF)
    txt(s,1.85,yy+0.48,10.6,0.3,[(d,{})],size=11,color=MUTED)
footer(s,page())

# ================= PART 1 : MOTIVATION & VISION =================
divider("01","Motivation & Vision","Neden CogniTwin? Generic AI neden yetersiz ve neden bir platform?")

# P1.1 problem
s=slide(); kicker(s,"PART 1 · PROBLEM"); title(s,"Problem — Professional Work Generic AI'a Sığmaz")
txt(s,0.55,1.78,12.2,0.5,[("Profesyonel iş; geçmiş belgelere, kararlara, domain kurallarına ve bir çıktının güvenilir sayılabilmesi için sağlanması gereken validation kısıtlarına dayanır.",{})],size=13.5,color=MUTED,italic=True)
box(s,0.55,2.45,5.95,3.4,fill="FEF2F2",line="FCA5A5",lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
txt(s,0.85,2.62,5.4,0.4,[("GENERIC AI  (ChatGPT · Claude · Claude Code)",{})],size=11.5,color=RED,bold=True)
bullets(s,0.85,3.15,5.4,2.6,["Domain kurallarını uygulamaz","Bireysel uzman desenini taşımaz","Çıktıyı yapısal bilgiye karşı doğrulamaz","Output'u sessizce kabul eder","Traceable / auditable değildir"],size=12.5,gap=8)
box(s,6.85,2.45,5.95,3.4,fill="ECFDF5",line="6EE7B7",lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
txt(s,7.15,2.62,5.4,0.4,[("CogniTwin EXPERT AGENT",{})],size=11.5,color=GREEN,bold=True)
bullets(s,7.15,3.15,5.4,2.6,["Role-aware domain kuralları & policy","Digital footprint + grounding","Ontology-based validation (gate array)","Gate fail → REDO + block + audit","Gateway'de PII masking"],size=12.5,gap=8)
arrow(s,6.45,3.95,0.55,0.7,fill=NAVY)
jq(s,"Generic AI bu işi zaten yapamıyor mu? Sorun tam olarak ne?")
footer(s,page())

# P1.2 NEW (A) Why Generic AI Is Not Enough
s=slide(); kicker(s,"PART 1 · CORE COMPARISON"); title(s,"Why Generic AI Is Not Enough")
rows=[["Boyut","Generic AI Assistant","CogniTwin"],
      ["Domain grounding","Genel bilgi; domain kuralı yok","ChromaDB footprint + RDF/SPARQL"],
      ["Ontology support","Yok","rdflib RDF + SPARQL fact lookup"],
      ["Validation","Çıktıyı kendi kabul eder","14-module gate array + REDO"],
      ["Auditability","İzlenemez","gate_metrics + redo_audit (185 satır)"],
      ["Role awareness","Herkese aynı yanıt","Workspace-bazlı pipeline & gate policy"]]
cmp_table(s,0.55,1.95,rows,[2.7,4.3,5.2],rh=0.6)
txt(s,0.55,5.7,12.2,0.55,[("",{"segs":[("Tez:  ",{"color":TEAL,"bold":True}),("CogniTwin generic AI'ı değiştirmez — onu domain grounding, validation ve auditability ile sarmalayarak ",{}),("güvenilir, profesyonel bir uzantıya",{"bold":True,"color":NAVY}),(" dönüştürür.",{})]})],size=12)
jq(s,"Bu ChatGPT / generic bir LLM asistanından somut olarak ne ile ayrılıyor?")
footer(s,page())

# P1.3 vision/thesis
s=slide(INK); box(s,0,0,SW,SH,fill=INK); box(s,-1.5,4.4,6,6,fill="16265A",shape=MSO_SHAPE.OVAL)
txt(s,0.9,1.05,11,0.4,[("VISION · MAIN THESIS",{})],size=13,color=ACCENT,bold=True,spacing=3)
txt(s,0.9,1.6,11.5,2.7,[("",{"segs":[("CogniTwin, ",{"color":WHITE}),("memory, validation ve role-aware workflow'ları",{"color":ACCENT}),(" birleşik bir mimaride bir araya getiren, ",{"color":WHITE}),("domain'e özel expert agent'lar için ontology-governed bir platformdur.",{"color":WHITE})]})],
    size=28,color=WHITE,bold=True,font=HF,line_spacing=1.12)
pil=[("Memory","Partitioned ChromaDB + digital footprint"),("Validation","14-module gate array + REDO loop"),("Role-aware","Workspace-bazlı pipeline & gate policy")]
for i,(h,d) in enumerate(pil):
    x=0.9+i*3.95
    box(s,x,4.7,3.7,1.5,fill="16265A",line="2B3F7A",lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,x+0.25,4.87,3.3,0.45,[(h,{})],size=15,color=ACCENT,bold=True,font=HF)
    txt(s,x+0.25,5.35,3.3,0.8,[(d,{})],size=10.5,color=ICE)
txt(s,0.9,6.55,11.5,0.4,[("",{"segs":[("✓  Yanıtlanan jüri sorusu:  ",{"color":ACCENT,"bold":True,"italic":True}),("“Projenin tek cümlelik tezi ve kapsamı nedir?”",{"color":ICE,"italic":True})]})],size=9.5)
footer(s,page(),dark=True)

# P1.4 NEW (C) Why Multiple Workspaces
s=slide(); kicker(s,"PART 1 · PLATFORM VALUE"); title(s,"Why Multiple Workspaces?")
wk=[("Student",BLUE,"akademik soru-cevap"),("HR",PURPLE,"işe alım / ATS"),("Buyer",ORANGE,"satın alma analizi"),("Agile",AGREEN,"Scrum süreç simülasyonu")]
for i,(h,c,d) in enumerate(wk):
    x=0.55+i*3.13
    box(s,x,1.9,2.9,0.95,fill=c,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    txt(s,x+0.18,1.98,2.55,0.45,[(h,{})],size=15,color=WHITE,bold=True,font=HF)
    txt(s,x+0.18,2.42,2.55,0.35,[(d,{})],size=9.5,color="EEF2FF")
txt(s,0.55,3.1,12.2,0.35,[("↓  hepsi aynı platform çekirdeğini paylaşır",{})],size=11,color=MUTED,italic=True,align=PP_ALIGN.CENTER)
shared=[("FastAPI Gateway + PII","C1 masking · OpenAI-uyumlu uç"),("Gate Array + Evaluator + Policy","14 modül, role'e göre"),
        ("ChromaDB Memory","use-case partitioned"),("RDF/SPARQL Ontology","grounding + C9 attribution"),("Provider-Agnostic LLM","Ollama default · 4 sağlayıcı")]
for i,(h,d) in enumerate(shared):
    x=0.55+(i%5)*2.48
    box(s,x,3.6,2.34,1.5,fill=PANEL,line=NAVY,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    box(s,x,3.6,2.34,0.07,fill=NAVY)
    txt(s,x+0.16,3.78,2.05,0.7,[(h,{})],size=11,color=NAVY,bold=True,font=HF)
    txt(s,x+0.16,4.5,2.05,0.5,[(d,{})],size=9,color=MUTED)
box(s,0.55,5.35,12.25,0.95,fill="ECFDF5",line=GREEN,lw=1.1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.85,5.35,11.7,0.95,[("",{"segs":[("Platform değeri:  ",{"color":GREEN,"bold":True}),("Tek bir governance + memory + ontology çekirdeği dört farklı domain'i taşıyor. Bu, ",{}),("role-aware mimarinin genelleştirilebilirliğinin",{"bold":True,"color":NAVY}),(" kanıtı — dört ayrı uygulama değil, bir platform.",{})]})],size=12,anchor=MSO_ANCHOR.MIDDLE)
jq(s,"Neden tek domain değil de 4 workspace? Bu bir platform mı yoksa 4 ayrı uygulama mı?")
footer(s,page())

# P1.5 5-stage operating model
s=slide(); kicker(s,"PART 1 · OPERATING MODEL"); title(s,"Çekirdek Model — 5-Stage Pipeline")
st=[("1","Task Received","Browser / REST API / Upload"),("2","Context Assembly","footprint + ontology + memory"),
    ("3","LLM Execution","provider-agnostic generation"),("4","Validation","gate array + REDO loop"),("5","Learning / Feedback","audit + footprint update")]
bw=2.28; y=2.55
for i,(n,h,d) in enumerate(st):
    x=0.55+i*(bw+0.18)
    box(s,x,y,bw,2.0,fill=PANEL,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    box(s,x+0.18,y+0.2,0.55,0.55,fill=NAVY,shape=MSO_SHAPE.OVAL)
    txt(s,x+0.18,y+0.2,0.55,0.55,[(n,{})],size=16,color=ACCENT,bold=True,font=HF,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
    txt(s,x+0.18,y+0.9,bw-0.32,0.6,[(h,{})],size=12.5,color=NAVY,bold=True,font=HF)
    txt(s,x+0.18,y+1.5,bw-0.32,0.45,[(d,{})],size=9.5,color=MUTED)
    if i<4: arrow(s,x+bw+0.005,y+0.78,0.17,0.45,fill=ACCENT)
txt(s,0.55,5.0,12.2,0.9,[("",{"segs":[("Mühendislik değeri:  ",{"color":TEAL,"bold":True}),("örtük tek-geçişli prompt davranışını traceable, auditable bir pipeline'a dönüştürür.",{"color":TEXT})]})],size=14)
jq(s,"Sistem bir isteği uçtan uca nasıl işliyor?")
footer(s,page())

# ================= PART 2 : PLATFORM ARCHITECTURE =================
divider("02","Platform Architecture","Paylaşılan çekirdek: gateway → routing → ontology → memory → LLM layer.")

# data flow
s=slide(); kicker(s,"PART 2 · DATA FLOW"); title(s,"Task Processing — Four-Workspace Routing",size=27)
sp=[("Task Received","Browser / REST API / Upload"),("PII Masking","C1_PRIVACY Gate"),("Workspace Routing","intent → workspace")]
for i,(h,d) in enumerate(sp):
    x=2.0+i*3.15
    box(s,x,1.6,2.85,0.62,fill=(NAVY if i<2 else AMBER),shape=(MSO_SHAPE.DIAMOND if i==2 else MSO_SHAPE.ROUNDED_RECTANGLE),shadow=True)
    cc=WHITE if i<2 else "3B2A00"
    txt(s,x,1.62,2.85,0.6,[(h,{"segs":[(h,{"size":11,"bold":True,"color":cc}),(" — "+d,{"size":8,"color":(ICE if i<2 else "5B4400")})]})],align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
    if i<2: arrow(s,x+2.86,1.74,0.27,0.34,fill=NAVY)
cols=[(BLUE,"STUDENT",["Vector Memory Retrieval","Ontology Context Assembly","StudentAgent LLM","Gate Array Validation"]),
      (AGREEN,"AGILE",["Sprint Context Assembly","ComposerOrchestrator","DevTeam BA→Arch→Dev→Tester","C3_AGILE (advisory)"]),
      (PURPLE,"HR",["CV Text Extraction","ATS Heuristic Scoring","HRAgent Response Gen","Supervisor Governance"]),
      (ORANGE,"BUYER",["Category / Season Detect","Buyer Footprint Memory","Buyer LLM / Fallback","Structure Validation"])]
cw=2.95
for i,(c,h,steps) in enumerate(cols):
    x=0.55+i*(cw+0.13); pipeline_col(s,x,2.5,cw,c,h,steps,sh=0.48,gap=0.09)
box(s,0.55,6.08,12.25,0.46,fill=PANEL,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.85,6.08,11.6,0.46,[("→ Output Assembly & Sanitization → Response / Dashboard + ChromaDB Footprint Update   ·   n8n webhook (HR, fire-and-forget)",{})],size=10,anchor=MSO_ANCHOR.MIDDLE)
jq(s,"Bileşenler birbirine nasıl bağlı? Bu gerçekten entegre bir sistem mi?")
footer(s,page())

# ontology
s=slide(); kicker(s,"PART 2 · ONTOLOGY LAYER"); title(s,"Ontology Layer — RDF + SPARQL Grounding")
nodes=[("Digital Footprint","doküman · karar · geçmiş",NAVY),("RDF Ontology","rdflib · domain kavramları",TEAL),
       ("SPARQL Fact Lookup","yapısal olgu sorgusu","155E75"),("Context Injection","prompt'a grounded olgu",ACCENT)]
y=2.3; bw=2.75
for i,(h,d,c) in enumerate(nodes):
    x=0.55+i*(bw+0.33)
    box(s,x,y,bw,1.7,fill=c,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    txt(s,x+0.2,y+0.28,bw-0.4,0.85,[(h,{})],size=14,color=(NAVY if c==ACCENT else WHITE),bold=True,font=HF,anchor=MSO_ANCHOR.MIDDLE)
    txt(s,x+0.2,y+1.05,bw-0.4,0.55,[(d,{})],size=9.5,color=("1E293B" if c==ACCENT else "E2E8F0"))
    if i<3: arrow(s,x+bw+0.02,y+0.55,0.28,0.55,fill=AMBER)
box(s,0.55,4.5,12.25,1.0,fill="FFFBEB",line=AMBER,lw=1.2,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.85,4.62,11.6,0.78,[("",{"segs":[("Honest scope:  ",{"color":"B45309","bold":True}),("Bu katman ",{}),("OWL reasoning / theorem proving değildir.",{"bold":True,"color":"B45309"}),(" rdflib ile RDF + basic SPARQL fact lookup yapılır; full SHACL validation iddia edilmez.",{})]})],size=12.5,anchor=MSO_ANCHOR.MIDDLE)
code_chip(s,0.55,5.7,12.25,"rdflib · SPARQL · C9 ontology attribution gate · generated_projects/.../ontology_trace/sprint_001.json")
jq(s,"Ontoloji gerçekten kullanılıyor mu, yoksa süs mü? Ne kadarını iddia ediyorsunuz?")
footer(s,page())

# memory
s=slide(); kicker(s,"PART 2 · MEMORY & PERSONALIZATION"); title(s,"Partitioned Memory + Footprint + PII")
mem=[("academic",BLUE),("developer",NAVY),("agile",AGREEN),("student persona",BLUE),("PO persona",NAVY),("buyer footprint",ORANGE)]
for i,(h,c) in enumerate(mem):
    r=i//3; cc=i%3; x=0.55+cc*2.62; y=1.95+r*0.92
    box(s,x,y,2.45,0.8,fill=PANEL,line=c,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,x+0.15,y,2.2,0.8,[(h,{})],size=12,color=c,bold=True,font=MF,anchor=MSO_ANCHOR.MIDDLE)
txt(s,0.55,3.82,7.6,0.4,[("ChromaDB collections (use-case partitioned)",{})],size=11,color=MUTED,bold=True)
card(s,8.5,1.95,4.3,1.72,"Digital Footprint",["Retrieval-based grounding","Multi-turn conversation memory","(per-session, turn + char cap)"],accent=TEAL,bodysize=11)
card(s,8.5,3.8,4.3,1.6,"PII Masking · C1",["Gateway'de maskelenir","Agent ham PII görmez"],accent=AMBER,headcolor="B45309",bodysize=11)
box(s,0.55,4.4,7.6,1.0,fill="FFFBEB",line=AMBER,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.8,4.4,7.1,1.0,[("",{"segs":[("Honest sınır:  ",{"color":"B45309","bold":True}),("retrieval-grounding temelli kişiselleştirme; footprint ötesinde full model training yok.",{})]})],size=11.5,anchor=MSO_ANCHOR.MIDDLE)
code_chip(s,0.55,5.7,12.25,"src/services/api/conversation_store.py · ChromaDB collections · src/gates/c1_pii_masking.py")
jq(s,"Kişiselleştirme ve bellek nasıl çalışıyor? Kişisel veri (PII) güvenli mi?")
footer(s,page())

# provider-agnostic
s=slide(); kicker(s,"PART 2 · MODEL LAYER"); title(s,"Provider-Agnostic LLM Layer")
provs=[("Ollama","default · local · zero-cost · offline",GREEN,True),("Anthropic","claude-opus-4-8 · adaptive thinking",NAVY,False),
       ("OpenAI","GPT family",TEAL,False),("Gemini","Google models",TEAL,False)]
for i,(h,d,c,star) in enumerate(provs):
    x=0.55+i*3.13
    box(s,x,2.1,2.9,1.9,fill=("ECFDF5" if star else PANEL),line=(GREEN if star else PANEL2),lw=(1.4 if star else 1),shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    txt(s,x+0.25,2.3,2.4,0.5,[(h,{})],size=16,color=c,bold=True,font=HF)
    if star: chip(s,x+0.25,2.82,1.45,0.32,"DEFAULT",fill=GREEN,color=WHITE,size=8.5)
    txt(s,x+0.25,(3.3 if star else 2.88),2.45,1.0,[(d,{})],size=10.5,color=MUTED)
box(s,0.55,4.35,12.25,0.85,fill=CODE,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.8,4.35,12,0.85,[("",{"segs":[("LLM_PROVIDER ∈ {ollama | anthropic | openai | gemini}",{"color":ACCENT}),("  —  tek environment değişkeniyle geçiş; providers yalnızca seçildiğinde import edilir",{"color":ICE})]})],size=12,font=MF,anchor=MSO_ANCHOR.MIDDLE)
code_chip(s,0.55,5.5,12.25,"src/core/llm_provider.py · _PROVIDERS dispatch   ·   src/pipeline/shared.py · AGILE_LLM_PROVIDER (independent)")
jq(s,"Tek bir modele mi bağlısınız? Maliyet ve veri gizliliği ne olacak?")
footer(s,page())

# ================= PART 3 : VALIDATION & GOVERNANCE =================
divider("03","Validation & Governance","LLM çıktısı olasılıksaldır — governance onu güvenilir kılar.")

# NEW (B) Why Governance Matters
s=slide(); kicker(s,"PART 3 · WHY GOVERNANCE"); title(s,"Why Governance Matters")
txt(s,0.55,1.75,12.2,0.5,[("",{"segs":[("Sorun:  ",{"color":RED,"bold":True}),("LLM çıktısı olasılıksaldır — asılsız (hallucination), domain'e aykırı, PII sızdıran ya da uygunsuz olabilir. Generic asistan bunu kendi kabul eder.",{"color":TEXT})]})],size=13)
fl=[("LLM Output","ham, doğrulanmamış",MUTED),("Validation","gate array: pass/fail + confidence",NAVY),("REDO","revision hint ile ≤2",AMBER),("Audit","gate_metrics + redo_audit",GREEN)]
y=2.5; bw=2.92
for i,(h,d,c) in enumerate(fl):
    x=0.55+i*(bw+0.18)
    box(s,x,y,bw,1.2,fill=c,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    txt(s,x+0.14,y+0.2,bw-0.28,0.45,[(h,{})],size=13.5,color=WHITE,bold=True,font=HF,align=PP_ALIGN.CENTER)
    txt(s,x+0.14,y+0.72,bw-0.28,0.4,[(d,{})],size=9.5,color="F1F5F9",align=PP_ALIGN.CENTER)
    if i<3: arrow(s,x+bw+0.005,y+0.4,0.16,0.4,fill=NAVY)
why=[("Safety","PII masking · hallucination · role permission"),("Accountability","her karar JSONL'e audit'lenir, geri izlenebilir"),("Trust","zayıf çıktı block → human review'a bırakılır")]
for i,(h,d) in enumerate(why):
    x=0.55+i*4.13
    box(s,x,4.15,3.85,1.15,fill=PANEL,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    box(s,x,4.15,3.85,0.07,fill=TEAL)
    txt(s,x+0.22,4.3,3.5,0.4,[(h,{})],size=13,color=NAVY,bold=True,font=HF)
    txt(s,x+0.22,4.72,3.5,0.55,[(d,{})],size=10,color=MUTED)
box(s,0.55,5.55,12.25,0.78,fill="ECFDF5",line=GREEN,lw=1.1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.85,5.55,11.7,0.78,[("",{"segs":[("Kanıt:  ",{"color":GREEN,"bold":True}),("demonstrated sprint'te T-002 ve T-003 gate'lerce bloklandı — sistem zayıf çıktıyı sessizce kabul etmedi. Governance ‘çalışıyor mu?’ sorusunun somut yanıtı.",{})]})],size=11.5,anchor=MSO_ANCHOR.MIDDLE)
jq(s,"LLM zaten cevap üretiyor; neden bu kadar gate/validation katmanı gerekli?")
footer(s,page())

# gate array
s=slide(); kicker(s,"PART 3 · GOVERNANCE CORE"); title(s,"14-Module Gate Array — Ne İş Yapar?")
gates=[("C1","PII masking"),("C2","grounding"),("C2_DEV","dev grounding"),("C3","ontology / agile compliance"),
       ("C4","hallucination check"),("C5","role permission"),("C6","anti-sycophancy"),("C7","blindspot detection"),
       ("C8","acceptance criteria"),("C9","ontology attribution"),("C_STAB","output stability"),("A1","REDO audit loop"),
       ("evaluator","runs all gates"),("policy","role → gate map")]
colsN=4; cw=3.0; chh=0.8
for i,(g,d) in enumerate(gates):
    r=i//colsN; c=i%colsN; x=0.55+c*(cw+0.1); y=1.85+r*(chh+0.12)
    spc=g in ("evaluator","policy")
    box(s,x,y,cw,chh,fill=(NAVY if spc else PANEL),shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    txt(s,x+0.16,y+0.1,cw-0.3,0.32,[(g,{})],size=12.5,color=(ACCENT if spc else NAVY),bold=True,font=MF)
    txt(s,x+0.16,y+0.42,cw-0.3,0.32,[(d,{})],size=10,color=(ICE if spc else MUTED))
box(s,9.75,4.69,3.05,1.42,fill="ECFDF5",shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
txt(s,9.75,4.84,3.05,0.66,[("78",{})],size=32,color=GREEN,bold=True,font=HF,align=PP_ALIGN.CENTER)
txt(s,9.85,5.55,2.85,0.45,[("gate testi PASS · governance core tested",{})],size=10,color=MUTED,bold=True,align=PP_ALIGN.CENTER)
jq(s,"Gate'ler gerçek logic mi yoksa sadece etiket mi? Ne iş yapıyorlar, test edildi mi?")
footer(s,page())

# policy + redo
s=slide(); kicker(s,"PART 3 · ROUTING + ENFORCEMENT"); title(s,"Per-Role Gate Policy + REDO / Audit")
rows=[["Role / Agent","Applied Gate Policy"],["StudentAgent","9-gate stack (C1–C9, C_STAB, A1)"],
      ["DevelopmentTeamAgent","C2_DEV grounding + C8 acceptance criteria"],["ComposerOrchestrator","C3_AGILE advisory (no LLM)"],
      ["HR / Buyer (default)","C4 + A1   (C1 at gateway)"]]
ty=1.85; rh=0.58; cws=[4.4,6.0]
for ri,row in enumerate(rows):
    cx=0.55
    for ci,cell in enumerate(row):
        f=(NAVY if ri==0 else (PANEL if ri%2 else WHITE)); col=(WHITE if ri==0 else TEXT)
        box(s,cx,ty+ri*rh,cws[ci],rh,fill=f,line="D6DEEA",lw=0.75)
        txt(s,cx+0.16,ty+ri*rh,cws[ci]-0.28,rh,[(cell,{})],size=(12 if ri==0 else 11.5),color=col,bold=(ri==0 or ci==0),font=(MF if (ci==0 and ri>0) else BF),anchor=MSO_ANCHOR.MIDDLE)
        cx+=cws[ci]
fl=[("Draft","agent output","155E75"),("evaluate_all_gates","pass/fail + confidence + hint","B45309"),("REDO (≤2)","revision hint ile","F59E0B"),("Emit + Audit","gate_metrics.jsonl",GREEN)]
y=4.7; bw=2.92
for i,(h,d,c) in enumerate(fl):
    x=0.55+i*(bw+0.18)
    box(s,x,y,bw,0.92,fill=c,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    txt(s,x+0.12,y+0.14,bw-0.24,0.38,[(h,{})],size=11.5,color=WHITE,bold=True,font=MF,align=PP_ALIGN.CENTER)
    txt(s,x+0.12,y+0.5,bw-0.24,0.34,[(d,{})],size=8.8,color="F8FAFC",align=PP_ALIGN.CENTER)
    if i<3: arrow(s,x+bw+0.005,y+0.27,0.16,0.38,fill=NAVY)
txt(s,0.55,5.85,12.2,0.5,[("",{"segs":[("Confidence score:  ",{"color":TEAL,"bold":True}),("öğrenilmiş model değil — gate-başına deterministik heuristic (0.0–1.0).",{})]})],size=11.5)
jq(s,"Her ajan tüm gate'leri mi çalıştırıyor? Confidence skoru bir ML modeli mi?")
footer(s,page())

# ================= PART 4 : WORKSPACES =================
divider("04","Workspaces","Aynı çekirdek üzerinde dört domain — Student · HR · Buyer · Agile.")

# student
s=slide(); kicker(s,"PART 4 · STUDENT WORKSPACE"); title(s,"Student — 4-Stage Grounded Pipeline")
stp=[("retrieve","footprint & ontology"),("synthesize","grounded answer"),("verify","9 gate + C9 + C_STAB"),("emit","answer + metrics")]
y=1.9; bw=2.7
for i,(h,d) in enumerate(stp):
    x=0.55+i*(bw+0.24)
    box(s,x,y,bw,1.2,fill=BLUE,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    txt(s,x+0.2,y+0.2,bw-0.4,0.45,[(h,{})],size=14,color=WHITE,bold=True,font=MF,align=PP_ALIGN.CENTER)
    txt(s,x+0.2,y+0.7,bw-0.4,0.4,[(d,{})],size=10,color="E2E8F0",align=PP_ALIGN.CENTER)
    if i<3: arrow(s,x+bw+0.01,y+0.38,0.22,0.45,fill=AMBER)
chip(s,3.0,3.3,7.3,0.5,"⟲  REDO loop (≤2) · multi-turn memory · hybrid intent (regex → opt. LLM)",fill="FFFBEB",color="B45309",size=11.5,line=AMBER)
stat(s,0.55,4.05,2.85,"24","golden cases",vcolor=BLUE,h=1.2)
stat(s,3.6,4.05,2.85,"%87,5","intent accuracy",vcolor=GREEN,h=1.2)
stat(s,6.65,4.05,2.85,"PASS","≥ %70 threshold",vcolor=GREEN,h=1.2)
stat(s,9.7,4.05,3.1,"14","Student tests PASS",vcolor=NAVY,h=1.2)
txt(s,0.55,5.4,12.2,0.5,[("",{"segs":[("Honest:  ",{"color":"B45309","bold":True}),("ölçekli eval değil — golden seed set'li instrumented harness (24 vaka). %87,5 regex baseline; LLM intent default OFF.",{})]})],size=11)
code_chip(s,0.55,5.95,12.25,"src/pipeline/student_runner.py · tests/eval/run_eval.py · student_golden.jsonl")
jq(s,"Student yanıtları gerçekten grounded mı, ölçülü bir doğruluğu var mı?")
footer(s,page())

# HR
s=slide(); kicker(s,"PART 4 · HR WORKSPACE"); title(s,"HR — Scope-Guarded Recruitment Pipeline")
fl=[("CV Text Extraction",""),("ATS Heuristic Scoring","deterministic"),("HRAgent Response",""),("Supervisor Governance","C4 + A1 · audit")]
y=1.9; bw=2.85
for i,(h,d) in enumerate(fl):
    x=0.55+i*(bw+0.18)
    box(s,x,y,bw,1.15,fill=PURPLE,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    txt(s,x+0.14,y+0.16,bw-0.28,0.6,[(h,{})],size=11.5,color=WHITE,bold=True,font=HF,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
    if d: txt(s,x+0.14,y+0.74,bw-0.28,0.33,[(d,{})],size=9,color="EDE9FE",align=PP_ALIGN.CENTER)
    if i<3: arrow(s,x+bw-0.01,y+0.38,0.16,0.4,fill=NAVY)
card(s,0.55,3.35,6.0,2.0,"Bias-Safe Analytics",["Confidence: low 0–4 · med 5–20 · high 21+","Korunan özniteliklerden çıkarım YOK","Demografik tahmin yapılmaz"],accent=PURPLE,bodysize=11.5)
stat(s,6.85,3.35,2.85,"42","HR tests PASS",vcolor=GREEN,h=2.0)
chip(s,9.85,3.35,2.95,2.0,"redo_audit.jsonl\n185 satır · 99.591 B\nher action loglanır",fill=PANEL,color=NAVY,size=12)
box(s,0.55,5.55,12.25,0.62,fill="FEF2F2",line="FCA5A5",lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.8,5.55,11.7,0.62,[("",{"segs":[("Honest:  ",{"color":RED,"bold":True}),("operasyonel intent yalnızca somut CV verisi varsa tetiklenir. n8n webhook-ready'dir; repo'da n8n sunucusu yok.",{})]})],size=11,anchor=MSO_ANCHOR.MIDDLE)
jq(s,"HR ajanı önyargı (bias) ve kişisel veri açısından güvenli mi?")
footer(s,page())

# Buyer
s=slide(); kicker(s,"PART 4 · BUYER WORKSPACE"); title(s,"Buyer — Deterministic Core, Gated LLM")
card(s,0.55,1.9,6.0,2.5,"Deterministic Core (always)",["Season · category · budget detection","ChromaDB footprint retrieval","Hallucination-free template output","Category / Season / Quantity / Risk"],accent=ORANGE,bodysize=11.5)
card(s,6.85,1.9,5.95,2.5,"Optional LLM (default OFF)",["BUYER_LLM_ENABLED=true ile açılır","45s timeout koruması","Malformed output → template fallback","Token economy: 29 token / request"],accent=NAVY,bodysize=11.5)
stat(s,0.55,4.6,2.85,"9 / 10","Buyer tests PASS",vcolor=GREEN,h=1.05)
box(s,3.6,4.6,9.2,1.05,fill="FFFBEB",line=AMBER,lw=1.1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,3.85,4.6,8.8,1.05,[("",{"segs":[("Proaktif honest:  ",{"color":"B45309","bold":True}),("1 test (LLM-mock assertion) bu ortamda fail — ürün hatası değil. Deterministic + fallback + budget-block + alias testleri PASS.",{})]})],size=11,anchor=MSO_ANCHOR.MIDDLE)
code_chip(s,0.55,5.85,12.25,"src/pipeline/buyer_runner.py · src/pipeline/buyer/token_economy.py · data/buyer/budget_state.json")
jq(s,"Buyer ajanı halüsinasyon üretir mi? Opsiyonel LLM riskli değil mi?")
footer(s,page())

# Agile sim (merged concept + DoD evidence)
s=slide(); kicker(s,"PART 4 · AGILE WORKSPACE"); title(s,"Agile — Bir Scrum Takımını Simüle Eder")
box(s,0.55,1.85,3.4,2.55,fill=AGREEN,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
txt(s,0.75,2.05,3.0,0.5,[("ComposerOrchestrator",{})],size=13.5,color=WHITE,bold=True,font=HF)
txt(s,0.75,2.55,3.0,1.8,[("Sprint-level meta-agent",{"color":"DCFCE7","size":10.5,"space_after":6}),
    ("• Deterministik, LLM çağırmaz",{"color":"DCFCE7","size":10,"space_after":5}),
    ("• analyze() → goal type",{"color":"DCFCE7","size":10,"space_after":5}),
    ("• reroute() → gate fail'de",{"color":"DCFCE7","size":10,"space_after":5}),
    ("• fast · auditable · safe",{"color":"DCFCE7","size":10})])
arrow(s,4.0,2.95,0.32,0.45,fill=NAVY)
team=[("BusinessAnalyst","gereksinim → user story"),("Architect","teknik tasarım"),("SoftwareDeveloper","kod üretimi"),("Tester","gate eval + REDO")]
tx=4.5; tw=8.3
box(s,tx,1.85,tw,2.55,fill=WHITE,line=AGREEN,lw=1.3,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
txt(s,tx+0.25,2.0,tw-0.5,0.4,[("DevelopmentTeamAgent — 4-rollü iç pipeline",{})],size=12.5,color=AGREEN,bold=True,font=HF)
for i,(h,d) in enumerate(team):
    by=2.5+i*0.45
    box(s,tx+0.3,by,7.5,0.38,fill=PANEL,line=AGREEN,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,tx+0.45,by,3.2,0.38,[(h,{})],size=10.5,color=NAVY,bold=True,font=MF,anchor=MSO_ANCHOR.MIDDLE)
    txt(s,tx+3.7,by,3.9,0.38,[(d,{})],size=9.5,color=MUTED,anchor=MSO_ANCHOR.MIDDLE)
txt(s,0.55,4.55,12.2,0.4,[("",{"segs":[("“3 ayrı ajan” değil:  ",{"color":AGREEN,"bold":True}),("deterministik orchestrator + tek workspace içinde BA→Architect→Developer→Tester takımı.",{})]})],size=11.5)
box(s,0.55,5.1,12.25,1.2,fill="ECFDF5",line=GREEN,lw=1.1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.85,5.22,11.6,0.4,[("Definition of Done kanıtı — demonstrated sprint (to-do list):",{})],size=11.5,color=GREEN,bold=True)
txt(s,0.85,5.62,11.7,0.6,[("",{"segs":[("T-001 Done",{"bold":True,"color":GREEN}),("  ·  ",{"color":MUTED}),("T-002 Blocked",{"bold":True,"color":RED}),("  ·  ",{"color":MUTED}),("T-003 Blocked",{"bold":True,"color":RED}),("  — grounding + acceptance criteria fail. Sistem zayıf çıktıyı kabul etmedi, state'i human review'a bıraktı.  ",{"color":TEXT}),("60 Scrum tests PASS.",{"bold":True,"color":NAVY})]})],size=10.8,anchor=MSO_ANCHOR.MIDDLE)
jq(s,"Agile 3 ajan mı? Gerçekten kod mu üretiyor ve governance işliyor mu?")
footer(s,page())

# Agile — LIVE evidence (Scrum Cockpit screenshot)
s=slide(); kicker(s,"PART 4 · AGILE WORKSPACE · LIVE"); title(s,"Agile — Canlı Kanıt: Scrum Cockpit",size=27)
shot(s,COCKPIT,0.55,1.55,8.13,4.47)
ann=[("3 done · 1 blocked",AMBER,"Sprint board canlı durumu"),
     ("AC validation failed",RED,"T-002: 1/3 acceptance criteria not addressed"),
     ("waiting_sprint_review",NAVY,"sprint state human review için korunur"),
     ("70% confidence",GREEN,"partial increment · gate'ler çalıştı")]
for i,(h,c,d) in enumerate(ann):
    y=1.55+i*1.13
    box(s,9.05,y,3.78,1.0,fill=PANEL,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    box(s,9.05,y,0.09,1.0,fill=c)
    txt(s,9.3,y+0.13,3.45,0.4,[(h,{})],size=12.5,color=c,bold=True,font=MF)
    txt(s,9.3,y+0.52,3.45,0.42,[(d,{})],size=9.5,color=MUTED)
box(s,0.55,6.12,12.25,0.5,fill="ECFDF5",line=GREEN,lw=1.1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.8,6.12,11.7,0.5,[("",{"segs":[("Kanıt:  ",{"color":GREEN,"bold":True}),("Definition of Done karşılanmadığı için task bloklandı — sistem zayıf çıktıyı kabul etmedi, sprint state'i human review'a bıraktı.",{})]})],size=11,anchor=MSO_ANCHOR.MIDDLE)
jq(s,"Governance teoride mi? — Hayır: gerçek cockpit'te task BLOCKED, 70% confidence, waiting_sprint_review.")
footer(s,page())

# Agile vs Claude Code
s=slide(); kicker(s,"PART 4 · AGILE vs CODING AGENTS"); title(s,"Agile Workspace ≠ Claude Code")
rows=[["","Claude Code / Coding Agent","CogniTwin Agile Workspace"],
      ["Amaç","Prompt → kod yazmak","Scrum sürecini yönetmek + kod üretmek"],
      ["Süreç","Süreçsiz, serbest","Time-boxed sprint · roller · ceremonies"],
      ["Aktörler","Tek otonom agent","Orchestrator + BA→Arch→Dev→Tester takımı"],
      ["Kabul","Kendi çıktısını kabul eder","Definition of Done gate'lerle zorlanır"],
      ["Hata davranışı","Sessizce devam eder","Zayıf task BLOCK → human review"],
      ["İzlenebilirlik","Sınırlı","Backlog · sprint state · retrospective"]]
cmp_table(s,0.55,1.8,rows,[1.9,4.7,5.6],rh=0.58)
txt(s,0.55,6.0,12.2,0.5,[("",{"segs":[("Özet:  ",{"color":AGREEN,"bold":True}),("Claude Code bir kod üretici; CogniTwin Agile governed bir Scrum süreci — kod üretir ama her artifact'i Definition of Done'a karşı denetler.",{})]})],size=11.5)
jq(s,"Bu Claude Code / Copilot gibi coding agent'lardan gerçekten farklı mı?")
footer(s,page())

# ================= PART 5 : EVIDENCE & CONTRIBUTIONS =================
divider("05","Evidence & Contributions","Ölçülen kanıt, demo stratejisi, bilimsel/mühendislik katkı ve sonuç.")

# results
s=slide(); kicker(s,"PART 5 · MEASURED EVIDENCE"); title(s,"Doğrulanmış Test Kanıtı — 2026-06-11")
data=[("78","Gate tests","PASS",GREEN),("14","Student multi-turn + eval","PASS",GREEN),("42","HR tests","PASS",GREEN),
      ("60","Scrum tests","PASS",GREEN),("9/10","Buyer tests","1 mock fail",AMBER),("%87,5","Eval intent (24 case)","PASS ≥%70",GREEN)]
colsN=3; cw=3.95; chh=1.5
for i,(v,l,t,c) in enumerate(data):
    r=i//colsN; cc=i%colsN; x=0.55+cc*(cw+0.18); y=1.9+r*(chh+0.22)
    box(s,x,y,cw,chh,fill=WHITE,line=PANEL2,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
    box(s,x,y,0.09,chh,fill=c)
    txt(s,x+0.3,y+0.16,cw-0.5,0.7,[(v,{})],size=30,color=NAVY,bold=True,font=HF)
    txt(s,x+0.32,y+0.86,cw-0.5,0.4,[(l,{})],size=11.5,color=TEXT,bold=True)
    chip(s,x+0.3,y+1.16,1.8,0.3,t,fill=("ECFDF5" if c==GREEN else "FFFBEB"),color=(GREEN if c==GREEN else "B45309"),size=8.5)
txt(s,0.55,5.05,12.2,0.5,[("",{"segs":[("Runtime artifacts:  ",{"color":TEAL,"bold":True}),("7 real project · gate_metrics.jsonl · redo_audit.jsonl (185 satır) · cockpit.html (5.588 satır, FastAPI'ye bağlı).",{})]})],size=11.5)
jq(s,"Bu sayılar gerçek mi, tahmin mi? Nasıl ölçüldü?")
footer(s,page())

# NEW (E) Demonstration Strategy
s=slide(); kicker(s,"PART 5 · DEMONSTRATION STRATEGY"); title(s,"Demonstration Strategy")
demo=[("1","Portal","cockpit.html — lifecycle + gate paneli",NAVY),
      ("2","Student Workspace","grounded yanıt + multi-turn",BLUE),
      ("3","HR Workspace","operasyonel aday eşleştirme",PURPLE),
      ("4","Buyer Workspace","deterministik analiz çıktısı",ORANGE),
      ("5","Agile Workspace","sprint + BA→Arch→Dev→Tester",AGREEN),
      ("6","Generated Artifacts","task_manager_app: kod + sprint",TEAL),
      ("7","Validation Evidence","gate_metrics.jsonl + green tests",GREEN)]
for i,(n,h,d,c) in enumerate(demo):
    r=i//2; cc=i%2; x=0.55+cc*6.2; y=1.9+r*0.86
    if i==6: x=0.55+0.0;
    box(s,x,y,(12.25 if i==6 else 5.95),0.74,fill=PANEL,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    box(s,x,y,0.74,0.74,fill=c,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,x,y,0.74,0.74,[(n,{})],size=18,color=WHITE,bold=True,font=HF,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
    txt(s,x+0.9,y+0.1,(10.8 if i==6 else 4.9),0.34,[(h,{})],size=13,color=NAVY,bold=True,font=HF)
    txt(s,x+0.9,y+0.43,(10.8 if i==6 else 4.9),0.28,[(d,{})],size=10,color=MUTED)
box(s,0.55,5.6,12.25,0.72,fill="FFFBEB",line=AMBER,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.8,5.6,11.7,0.72,[("",{"segs":[("Güvenli demo:  ",{"color":"B45309","bold":True}),("önce pre-generated artifact'lar + yeşil testler gösterilir (deterministik, çökmez); canlı sprint opsiyoneldir ve provider'a bağlıdır.",{})]})],size=11,anchor=MSO_ANCHOR.MIDDLE)
jq(s,"Bunu canlı gösterebilir misiniz? Gerçekten çalışıyor mu?")
footer(s,page())

# limitations
s=slide(); kicker(s,"PART 5 · LIMITATIONS"); title(s,"Dürüst Sınırlar")
lims=[("Artifact writer","Test var, source module eksik — future work"),("Eval scale","24 golden case · 5 metric record — ölçekli değil"),
      ("C3_AGILE","Advisory / non-blocking"),("Ontology","rdflib + SPARQL; full SHACL/OWL reasoning yok"),
      ("n8n automation","Fire-and-forget webhook; repo'da server yok"),("Personalization","Retrieval-grounding; full model training yok"),
      ("Sprint completion","Demoda 2 task gate'lerce blok (gate'ler çalışıyor)"),("Isolation","recruiter-id header heuristic — prototype, prod auth değil")]
colsN=2; cw=6.05; chh=0.98
for i,(h,d) in enumerate(lims):
    r=i//colsN; c=i%colsN; x=0.55+c*(cw+0.15); y=1.85+r*(chh+0.12)
    box(s,x,y,cw,chh,fill=PANEL,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    box(s,x,y,0.09,chh,fill=AMBER)
    txt(s,x+0.28,y+0.13,cw-0.45,0.4,[(h,{})],size=12.5,color=NAVY,bold=True,font=HF)
    txt(s,x+0.28,y+0.53,cw-0.45,0.4,[(d,{})],size=10.5,color=MUTED)
jq(s,"Neyi iddia ETMİYORSUNUZ? Sistemin sınırlarının farkında mısınız?")
footer(s,page())

# NEW (D) Scientific & Engineering Contributions
s=slide(); kicker(s,"PART 5 · CONTRIBUTIONS"); title(s,"Scientific & Engineering Contributions")
box(s,0.55,1.9,6.05,4.4,fill="F5F8FF",line=NAVY,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
box(s,0.55,1.9,6.05,0.5,fill=NAVY,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,0.55,1.9,6.05,0.5,[("RESEARCH CONTRIBUTIONS",{})],size=12.5,color=WHITE,bold=True,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
bullets(s,0.8,2.6,5.55,3.6,[
    "Ontology-governed agent mimarisi: RDF/SPARQL grounding + role policy",
    "Validation-as-first-class: composable gate array + deterministik confidence",
    "Tek mimaride multi-domain, role-aware agent platformu",
    "Agile sürecinin governance ile operasyonelleştirilmesi (DoD = runtime gates)"],size=11.5,gap=9,lh=1.04)
box(s,6.75,1.9,6.05,4.4,fill="F2FBF6",line=AGREEN,lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE,shadow=True)
box(s,6.75,1.9,6.05,0.5,fill=AGREEN,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s,6.75,1.9,6.05,0.5,[("ENGINEERING CONTRIBUTIONS",{})],size=12.5,color=WHITE,bold=True,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
def gb(s,x,y,w,h,items):
    runs=[]
    for t in items: runs.append((t,{"space_after":9,"segs":[("▸  ",{"color":AGREEN,"bold":True}),(t,{})]}))
    txt(s,x,y,w,h,runs,size=11.5,line_spacing=1.04)
gb(s,7.0,2.6,5.55,3.6,[
    "14-module gate subsystem + evaluator + per-role policy (78 test)",
    "Provider-agnostic LLM layer: local-first, tek env var",
    "Partitioned ChromaDB memory + multi-turn + PII gateway",
    "ComposerOrchestrator (deterministic) + BA→Arch→Dev→Tester",
    "Reproducible test/eval harness + JSONL observability"])
jq(s,"Bu bir mühendislik projesi mi, araştırma mı? Özgün katkın ne?")
footer(s,page())

# future work (brief)
s=slide(); kicker(s,"PART 5 · FUTURE WORK"); title(s,"Gelecek Çalışmalar")
road=[("Broader roles","Instructor · Project Manager · Researcher · Accountant · Finance Manager",NAVY),
      ("Scaled evaluation","Golden set'i büyüt; gate metrics'i ölçekte topla",TEAL),
      ("Semantic validation","rdflib/SPARQL'den full SHACL validation'a","155E75"),
      ("Deeper personalization","Retrieval-grounding ötesi; footprint'ten öğrenme",BLUE),
      ("Live integration","n8n webhook → gerçek automation server",AGREEN)]
y=1.9; lh=0.86
for i,(h,d,c) in enumerate(road):
    yy=y+i*(lh+0.1)
    box(s,0.55,yy,0.85,lh,fill=c,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,0.55,yy,0.85,lh,[(f"{i+1}",{})],size=20,color=WHITE,bold=True,font=HF,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE)
    box(s,1.5,yy,11.3,lh,fill=PANEL,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,1.78,yy+0.11,10.8,0.4,[(h,{})],size=14,color=NAVY,bold=True,font=HF)
    txt(s,1.78,yy+0.5,10.8,0.32,[(d,{})],size=11,color=MUTED)
jq(s,"Bu prototipten sonra ne geliyor? Yol haritanız var mı?")
footer(s,page())

# STRONGER CONCLUSION (H)
s=slide(INK); box(s,0,0,SW,SH,fill=INK)
box(s,SW-5.0,-1.6,6.2,6.2,fill="16265A",shape=MSO_SHAPE.OVAL); box(s,SW-3.2,3.4,4.0,4.0,fill="1B2E68",shape=MSO_SHAPE.OVAL)
txt(s,0.7,0.7,11,0.4,[("CONCLUSION",{})],size=13,color=ACCENT,bold=True,spacing=3)
title_dummy=txt(s,0.7,1.12,12,0.6,[("CogniTwin — Dört Soru, Dört Yanıt",{})],size=24,color=WHITE,bold=True,font=HF)
qa=[("Neden farklı?","Ontology-governed: validation, memory ve role-awareness tek mimaride — generic AI değil."),
    ("Ne implemente edildi?","4 workspace · 14-gate subsystem · provider-agnostic layer · ChromaDB memory · RDF/SPARQL grounding · gerçek artifact'lar."),
    ("Ne valide edildi?","78 gate + 60 Scrum + 42 HR + 14 Student test · 24-case eval %87,5 PASS · blocked-task governance kanıtı."),
    ("Ana katkı?","Validation-as-first-class, ontology-governed, multi-domain role-aware expert-agent platformu.")]
for i,(q,a) in enumerate(qa):
    r=i//2; c=i%2; x=0.7+c*6.15; y=2.05+r*1.55
    box(s,x,y,5.85,1.4,fill="16265A",line="2B3F7A",lw=1,shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s,x+0.25,y+0.15,5.4,0.4,[(q,{})],size=13.5,color=ACCENT,bold=True,font=HF)
    txt(s,x+0.25,y+0.58,5.4,0.78,[(a,{})],size=10.5,color=ICE,line_spacing=1.02)
nums=[("4","workspace"),("14","gate module"),("78","gate tests PASS"),("7","real project")]
for i,(v,l) in enumerate(nums):
    x=0.7+i*3.0
    txt(s,x,5.35,2.8,0.5,[("",{"segs":[(v+"  ",{"color":ACCENT,"bold":True,"size":22,"font":HF}),(l,{"color":ICE,"size":11})]})],anchor=MSO_ANCHOR.MIDDLE)
txt(s,0.7,6.15,11,0.6,[("Teşekkürler  ·  Sorular",{})],size=18,color=WHITE,bold=True,font=HF)
footer(s,page(),dark=True)

prs.save("CogniTwin_Savunma.pptx")
print("Saved. Slides:",len(prs.slides._sldIdLst))
