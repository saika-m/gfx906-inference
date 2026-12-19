import json, collections, statistics as st, sys
rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else 'results.jsonl')]
by = collections.OrderedDict()
for r in rows:
    d = by.setdefault(r['label'], collections.defaultdict(list))
    t = r['test']
    if t in ('code', 'prose'): d[t].append(r['decode_tps'])
    elif t == 'deep-cold': d['pf'].append(r['prefill_tps'])
    elif t == 'deep-follow': d['dd'].append(r['decode_tps'])
    elif t == 'team': d['team'].append(r['aggregate_tps'])
    elif t == 'check': d['ok'].append(r['ok'])
m = lambda v: f"{st.mean(v):6.1f}" if v else '     -'
print(f"{'label':16}{'code':>7}{'prose':>7}{'pf32k':>7}{'dec32k':>7}{'team5':>7}   n(code)  check")
for k, d in by.items():
    chk = f"{sum(d['ok'])}/{len(d['ok'])}" if d['ok'] else '-'
    print(f"{k:16}{m(d['code'])}{m(d['prose'])}{m(d['pf'])}{m(d['dd'])}{m(d['team'])}   {len(d['code']):>7}  {chk}")
