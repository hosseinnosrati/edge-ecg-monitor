import re, glob, json
res = {}
for core in ("m0plus", "m4f"):
    size, edges = {}, {}
    for f in glob.glob(f"{core}/*.ci"):
        for line in open(f):
            m = re.match(r'node: \{ title: "([^"]+)" label: "[^\\]+\\n[^\\]+\\n(\d+) bytes', line)
            if m: size[m.group(1).split(":")[-1]] = int(m.group(2))
            m = re.match(r'edge: \{ sourcename: "([^"]+)" targetname: "([^"]+)"', line)
            if m: edges.setdefault(m.group(1).split(":")[-1], set()).add(m.group(2).split(":")[-1])
    def depth(fn, seen=()):
        if fn in seen: return 0, [fn + "(rec)"]
        best, path = 0, []
        for c in edges.get(fn, ()):
            d, p = depth(c, seen + (fn,))
            if d > best: best, path = d, p
        return size.get(fn, 0) + best, [f"{fn}:{size.get(fn, '?')}"] + path
    d, p = depth("main"); res[core] = dict(app_worst_stack=d, path=p)
    print(core, d, " -> ".join(p))
json.dump(res, open("stack_static.json", "w"), indent=1)
