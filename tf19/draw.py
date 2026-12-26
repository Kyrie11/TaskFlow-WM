"""Vector output with the standard library only."""
from html import escape
def bars(path,caption,lines):
    lines=list(lines)
    rows=[f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{115+34*len(lines)}">',
          '<rect width="100%" height="100%" fill="white"/>',
          '<g font-family="sans-serif" fill="#15334d">',
          f'<text x="24" y="36" font-size="21">{escape(caption)}</text>',
          '<text x="24" y="66" font-size="14">Observed transverse crossings   |   Top 1 (dark) and Top 8 (teal)   |   hits / positives   |   tolerance 3 m</text>']
    for i,(name,one,eight,n) in enumerate(lines):
        y=88+34*i
        rows.append(f'<text x="24" y="{y+15}">{escape(name)}</text>')
        for v,color in [(n,'#eef2f6'),(eight,'#22b8a2'),(one,'#19446a')]:
            rows.append(f'<rect x="300" y="{y}" width="{420*v/max(n,1):.2f}" height="18" fill="{color}"/>')
        rows.append(f'<text x="736" y="{y+15}">{one} / {eight}   of   {n}</text>')
    path.write_text('\n'.join(rows+['</g></svg>']))
