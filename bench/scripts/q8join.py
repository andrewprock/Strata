import re, sys
def load(p):
    d = {}
    shape = None
    for line in open(p):
        m = re.match(r'^(\S+).*?(\d+)->(\d+):', line)
        if m: shape = line.split(":")[0]; continue
        m = re.match(r'\s+(\d+) cols?\s*:\s*([\d.]+) us\s+([\d.]+) GB/s = (\d+)%', line)
        if m: d[(shape, int(m.group(1)))] = (float(m.group(2)), int(m.group(4)))
    return d
arms = {a: load(f'/tmp/q8screen-{a}.log') for a in sys.argv[1:]}
shapes = ["GDN","GDN","GDN/QSA","QSA","QSA","HC","HC","shared","shared","head"]
seen = []
for k in list(arms[sys.argv[1]].keys()):
    if k[0] not in seen: seen.append(k[0])
for s in seen:
    print(f"== {s}")
    for c in range(2, 9):
        row = f"  c{c}: "
        base = arms[sys.argv[1]].get((s, c))
        if not base: continue
        row += f"base {base[0]:7.1f}us {base[1]:3d}% "
        for a in sys.argv[2:]:
            v = arms[a].get((s, c))
            if v:
                d = (base[0]-v[0])/base[0]*100
                row += f"| {a} {v[0]:7.1f}us {v[1]:3d}% ({d:+5.1f}%)"
        print(row)
