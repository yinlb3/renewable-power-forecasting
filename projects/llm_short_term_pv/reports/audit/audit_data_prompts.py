import sys, json, hashlib
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()))
import numpy as np, pandas as pd
from src.config import load_config
from src.datasets import load_pvod_grids
from src.sampling import compute_day_splits
from src.bundle import build_data_bundle

cfg = load_config(Path('config.yaml'))
grids, site_table = load_pvod_grids(cfg)
splits = compute_day_splits(grids, cfg)
print('=== day splits ===')
for s in sorted(grids):
    g = grids[s]
    tr, va, te = splits['train'][s], splits['val'][s], splits['test'][s]
    print(f'{s}: n_days={g.n_days} train={len(tr)}({g.days[tr[0]]}..{g.days[tr[-1]]}) val={len(va)}({g.days[va[0]]}..{g.days[va[-1]]}) test={len(te)}({g.days[te[0]]}..{g.days[te[-1]]}) gap_tr_va={(va[0]-tr[-1]-1)} gap_va_te={(te[0]-va[-1]-1)}')
# global overlap across splits
sets = {k: set() for k in splits}
for s in grids:
    for k in splits:
        for i in splits[k][s]:
            sets[k].add((s, grids[s].days[i]))
print('split day overlap tr/va', len(sets['train']&sets['val']), 'va/te', len(sets['val']&sets['test']), 'tr/te', len(sets['train']&sets['test']))

b = build_data_bundle(cfg)
for k, ds in [('train', b.train), ('val', b.val), ('test', b.test)]:
    print(k, 'n_windows', len(ds), 'x_shape', ds._x.shape, 'site', ds._site.shape)
    # unique station-day coverage
    st = ds.meta_arrays()
    pairs = set()
    mask = st['mask'] > 0.5
    for i in range(len(ds)):
        for d in np.unique(st['day'][i]):
            pairs.add((str(st['station'][i]), str(d)))
    print('  unique station-days', len(pairs), 'n_prompt_unique', len(set(ds.prompt_texts)))
    dd = sorted(p[1] for p in pairs)
    print('  day range', dd[0], dd[-1])

# prompt analysis
texts = {'train': b.train.prompt_texts, 'val': b.val.prompt_texts, 'test': b.test.prompt_texts}
allt = texts['train']+texts['val']+texts['test']
uniq = sorted(set(allt))
print('\n=== prompts ===')
print('total windows', len(allt), 'unique texts', len(uniq), 'ratio', len(uniq)/len(allt))
for k in texts:
    print(k, 'unique', len(set(texts[k])), '/', len(texts[k]))
trh = set(b.train.prompt_hashes)
for k in ('val','test'):
    ov = len(set(b.TOV if False else [hashlib.sha256(t.encode()).hexdigest() for t in texts[k]]) & trh)
    print(f'{k} prompts identical to a train prompt: {ov}/{len(texts[k])}')
# exact template-only similarity: strip digits
import re
strip = lambda t: re.sub(r'[-+]?\d*\.?\d+', '#', t)
s_all = [strip(t) for t in allt]
print('uniform template (after digit masking) unique forms:', len(set(s_all)), 'of', len(allt))
# pairwise similarity on unique texts: token Jaccard via char bigrams sample
import itertools, random
def sim(a, b_):
    # token/char ngram Jaccard
    ga = set(a[i:i+2] for i in range(len(a)-1)); gb = set(b_[i:i+2] for i in range(len(b_)-1))
    return len(ga & gb)/max(len(ga | gb), 1)
random.seed(0)
samp = random.sample(uniq, min(400, len(uniq)))
vals = [sim(a, b_) for a, b_ in itertools.combinations(samp[:200], 2)]
vals = np.array(vals)
print('unique-prompt char-bigram Jaccard: mean %.3f median %.3f p10 %.3f p90 %.3f min %.3f' % (vals.mean(), np.median(vals), np.percentile(vals,10), np.percentile(vals,90), vals.min()))
# same-template (digit masked) Jaccard for context
print('sample prompts:')
for t in uniq[:3]:
    print(' -', t)
print('\nlengths chars mean %.1f min %d max %d' % (np.mean([len(t) for t in allt]), min(len(t) for t in allt), max(len(t) for t in allt)))

# regime distribution
from src.prompting import PromptBuilder
pb = PromptBuilder(cfg)
regs = []
for split in ('train','val','test'):
    for s in sorted(grids):
        pass
print('\nregime counts over windows:')
from collections import Counter
cnt = Counter()
for t in allt:
    for phrase in cfg['prompt']['regime_phrases'].values():
        if phrase in t: cnt[phrase[:12]] += 1
print(dict(cnt))

# prompt token lengths with tokenizer
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg['model']['model_name_or_path'], local_files_only=True)
    lens = [len(tok(t, add_special_tokens=False)['input_ids']) for t in uniq]
    print('tokenizer prompt token len (no special): min %d max %d mean %.1f >128: %d' % (min(lens), max(lens), np.mean(lens), sum(l>128 for l in lens)))
    lens2 = [len(tok(t)['input_ids']) for t in uniq]
    print('with special: min %d max %d >128: %d' % (min(lens2), max(lens2), sum(l>128 for l in lens2)))
except Exception as e:
    print('tokenizer check skipped', e)

# cache coverage
npz = np.load(cfg['model']['cache_npz_path'], allow_pickle=True)
print('\ncache keys', list(npz.keys()), {k: npz[k].shape for k in npz.keys()})
hashes = [str(h) for h in npz['hashes']] if 'hashes' in npz else None
allh = set(b.train.prompt_hashes)|set(b.val.prompt_hashes)|set(b.test.prompt_hashes)
print('unique hashes in data', len(allh), 'missing from cache', len(allh - set(hashes)) if hashes else 'n/a')
# train window overlap
print('\ntrain windows', len(b.train), 'unique station-days', len(sets['train']))
