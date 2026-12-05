import markdown, weasyprint, re
import os; HW=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
md=open(HW+'description_v1.md').read()
L=md.split('\n'); out=[]
for i,l in enumerate(L):
    isl=re.match(r'^(\d+\.|-) ',l); prev=out[-1] if out else ''
    if isl and prev.strip() and not re.match(r'^(\d+\.|-) ',prev) and not prev.startswith('|'):
        out.append('')
    if l.startswith('|') and prev.strip() and not prev.startswith('|'):
        out.append('')
    out.append(l)
md='\n'.join(out)
html=markdown.markdown(md,extensions=['tables','fenced_code'])
css='''@page{size:A4;margin:16mm 14mm;@bottom-center{content:counter(page);font-size:8pt;color:#666}}
body{font-family:"DejaVu Sans",sans-serif;font-size:9pt;line-height:1.38}
h1{font-size:15pt}h2{font-size:12.5pt;margin-top:14pt;border-bottom:1px solid #ccc}h3{font-size:10.5pt}
table{border-collapse:collapse;margin:6pt 0;font-size:8pt;width:100%}th,td{border:1px solid #bbb;padding:2.5pt 4pt;vertical-align:top}th{background:#f0f0f0}thead{display:table-header-group}tr{break-inside:avoid;page-break-inside:avoid}table{break-inside:avoid;page-break-inside:avoid}
code{font-family:"DejaVu Sans Mono",monospace;font-size:7.8pt;background:#f5f5f5}
img{width:45%;display:inline-block;margin:0.5% 1%}'''
doc='<html><head><meta charset="utf-8"><style>'+css+'</style></head><body>'+html+'</body></html>'
weasyprint.HTML(string=doc,base_url=HW).write_pdf(HW+'description_v1.pdf')
