import re, statistics, glob

def collect(pattern, arm):
    vals = {}  # tier -> list of (pp, tg)
    for f in sorted(glob.glob(pattern.format(arm))):
        m = re.search(r'-(r[12])-(\d)\.log$', f)
        if not m:
            continue
        p = int(m.group(2))
        if p == 1:  # pass 1 is the soak pass
            continue
        for line in open(f):
            t = re.match(r'.*tier (\d+k): PP ([\d.]+) tok/s .* TG ([\d.]+) tok/s', line)
            if t:
                vals.setdefault(t.group(1), []).append((float(t.group(2)), float(t.group(3))))
    out = {}
    for tier, lst in vals.items():
        out[tier] = (statistics.median(v[0] for v in lst),
                     statistics.median(v[1] for v in lst), len(lst))
    return out

print("== HEADMIX TIER: ref vs headmix (med of 4 counted passes) ==")
r = collect('/tmp/headmix-{}-r*-*', 'ref')
h = collect('/tmp/headmix-{}-r*-*', 'headmix')
for tier in ['16k', '32k', '64k', '128k']:
    if tier in r and tier in h:
        rp, rt, rn = r[tier]; hp, ht, hn = h[tier]
        print(f"{tier}: ref PP {rp:7.1f} TG {rt:5.1f} ({rn}p) | headmix PP {hp:7.1f} TG {ht:5.1f} ({hn}p) | TG d {100*(ht/rt-1):+.1f}%")
    else:
        print(f"{tier}: MISSING ref={tier in r} headmix={tier in h}")

print("== LADDER: A/B/C/D (med of 4 counted passes) ==")
cols = {a: collect('/tmp/ladder-{}-r*-*', a) for a in 'ABCD'}
for tier in ['16k', '32k', '64k', '128k']:
    row = [cols[a].get(tier) for a in 'ABCD']
    if all(row):
        parts = " | ".join(f"{a} TG {v[1]:5.1f} PP {v[0]:6.1f} ({v[2]}p)" for a, v in zip('ABCD', row))
        print(f"{tier}: {parts} | D-A {100*(row[3][1]/row[0][1]-1):+.1f}%")
    else:
        print(f"{tier}: MISSING " + str([tier in cols[a] for a in 'ABCD']))
