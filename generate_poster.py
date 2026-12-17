"""Reconstructed text-based poster generator; not the original layout source.
Run: python generate_poster.py
Optional original paper figures: figures/fig2.png, fig5.png, fig6.png.
"""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A0, landscape
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle

ROOT = Path(__file__).resolve().parent
W,H = landscape(A0)
c = canvas.Canvas(str(ROOT / "LongNet_Poster_Reconstructed.pdf"), pagesize=(W,H))
navy = HexColor("#17354d")
ink = HexColor("#243746")
margin = 65
gap = 45
cw = (W-2*margin-2*gap)/3
c.setFillColor(navy)
c.rect(0,H-210,W,210,fill=1,stroke=0)
c.setFillColor(HexColor("#ffffff"))
c.setFont("Helvetica-Bold",68)
c.drawCentredString(W/2,H-95,"LongNet: Scaling Transformers to 1,000,000,000 Tokens")
c.setFont("Helvetica",34)
c.drawCentredString(W/2,H-150,"Reddy Harsha Vardhan | Shiv Longani | Universitat Trier")
c.setFont("Helvetica",24)
c.drawCentredString(W/2,H-185,"ML4NLU - Data and Pretraining | Ding et al. (2023)")
body = ParagraphStyle("body",fontName="Helvetica",fontSize=29,leading=37,textColor=ink)
def section(x,y,title,content):
    c.setFillColor(navy)
    c.setFont("Helvetica-Bold",35)
    c.drawString(x,y,title)
    p=Paragraph(content,body)
    _,h=p.wrap(cw, H)
    p.drawOn(c,x,y-22-h)
    return y-22-h-55
def figure(x,y,name,caption):
    p=ROOT/"figures"/name
    if p.exists():
        im=ImageReader(str(p))
        iw,ih=im.getSize()
        scale=min(cw/iw,420/ih)
        c.drawImage(im,x,y-ih*scale,iw*scale,ih*scale,mask="auto")
        y-=ih*scale+15
    else:
        caption="Original figure not bundled. "+caption
    para=Paragraph(caption,body)
    _,h=para.wrap(cw,H)
    para.drawOn(c,x,y-h)
    return y-h-45
x=margin;y=H-285
y=section(x,y,"Claim and research question","Dilated attention makes attention computation approximately linear in sequence length. Distributed forward scaling reaches one billion tokens; language modeling quality is evaluated up to 32K. Can Transformers handle longer sequences without quadratic dense attention cost?")
y=section(x,y,"Hypotheses and assumptions","H1: approximately linear attention computation under geometric dilation. H2: lower long-context perplexity than a compute-matched sparse baseline. These hypotheses are reconstructed for discussion. Comparable backbone, training budget and evaluation are assumed.")
y=section(x,y,"Dilated attention","Split Q, K and V into segments of length w, select every r-th position, compute attention, scatter outputs and combine patterns using softmax-normalizer weights. Different heads use shifted offsets.")
y=figure(x,y,"fig2.png","Ding et al., Figure 2: multi-scale attention patterns.")
y=section(x,y,"Computational complexity","For one pattern: FLOPs = 2Nwd/r^2. Under geometric scaling, attention computation is O(Nd) and the estimated dependency path is O(log N).")
y=section(x,y,"Token coverage","Example (w,r): (4,1), (8,2), (16,4). Each pattern samples four positions per segment. Head j uses offset j mod r.")
x=margin+cw+gap;y=H-285
y=section(x,y,"Experimental setup","The Stack / cl100k_base; MAGNETO + XPOS; 12 layers, 768 hidden, 12 heads; 0.5M tokens per batch; 300K steps. Dense and fixed sparse baselines. Segment lengths 2K-32K; dilation rates 1, 2, 4, 6, 12; sparse block 2048. Sparse attention FLOPs matched; all variants use FlashAttention.")
y=section(x,y,"Finding 1: distributed scaling","Sequence partitioning across GPUs gathers sparse keys and values. Batch size decreases to maintain 1B tokens per batch. Nearly constant forward latency is observed under this distributed setup.")
y=figure(x,y,"fig5.png","Ding et al., Figure 5: forward runtime, mean of 10 runs.")
y=section(x,y,"Finding 2: long-context perplexity","Reported GitHub test set results (paper Table 2). Lower is better.")
rows=[["Training / model","2K","8K","32K"],["2K Dense","4.24","5.07","11.29"],["8K Sparse","4.39","3.35","8.79"],["8K LongNet","4.23","3.24","3.36"],["16K Sparse","4.85","3.73","19.77"],["16K LongNet","4.27","3.26","3.31"],["32K Sparse","5.15","4.00","3.64"],["32K LongNet","4.37","3.33","3.01"]]
t=Table(rows,colWidths=[cw*.46,cw*.18,cw*.18,cw*.18],rowHeights=48)
t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),navy),("TEXTCOLOR",(0,0),(-1,0),HexColor("#ffffff")),("FONTSIZE",(0,0),(-1,-1),26),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ROWBACKGROUNDS",(0,1),(-1,-1),[HexColor("#edf3f7"),HexColor("#ffffff")])]))
_,h=t.wrap(cw,H);t.drawOn(c,x,y-h);y-=h+50
y=section(x,y,"Evaluation","Perplexity = exp(mean negative log-likelihood). At matched 32K training and test length, 3.64 falls to 3.01 (17.3% lower).")
x=margin+2*(cw+gap);y=H-285
y=section(x,y,"Finding 3: compute efficiency","LongNet achieves lower test perplexity with less estimated matrix-multiplication compute than dense attention in the reported scaling experiment.")
y=figure(x,y,"fig6.png","Ding et al., Figure 6: perplexity versus estimated FLOPs.")
y=section(x,y,"Negative results and uncertainty","At 2K test length, 32K-trained LongNet scores 4.37 versus 4.24 for 2K-trained dense attention; training lengths differ. The 16K sparse model reaches 19.77 at 32K. Runtime averages 10 runs; variance and significance tests are not reported. Quality seed counts are unspecified.")
y=section(x,y,"Alternative explanations","Dilation schedule, head offsets and training context may contribute to gains. Runtime depends on hardware and optimized kernels. Billion-token forward scaling does not establish language understanding or training quality at that length.")
y=section(x,y,"Conclusion and outlook","Evidence supports efficient attention scaling and improved code perplexity up to 32K. Future work: retrieval accuracy versus distance, matched-FLOPs dilation ablations, natural-language corpora and replication across seeds.")
y=section(x,y,"References","Ding et al. (2023), arXiv:2307.02486v2; Vaswani et al. (2017); Child et al. (2019); Dao et al. (2022); Kocetkov et al. (2022). Official implementation: github.com/microsoft/torchscale.")
c.setFont("Helvetica",20)
c.drawString(margin,35,"Reconstructed seminar poster layout; reported results are from the cited paper, not independent experiments.")
c.save()
