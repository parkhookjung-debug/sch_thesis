import hashlib, glob, json, os
R = 'D:/Assign/JIUJITSU/'
A = R + 'data/derived/two_athlete/eval_v98_merged/v99_38g/annotations'
h = hashlib.sha256(); fs = sorted(p for p in glob.glob(A + '/**', recursive=True) if os.path.isfile(p))
for p in fs:
    h.update(os.path.relpath(p, A).replace(os.sep, '/').encode()); h.update(open(p, 'rb').read())
print(len(fs), h.hexdigest())
for g, v in dict(G81='nxoLqZfS2EA', G82='Y0D2qjWux10', G83='dCiuMqVsdh8', G84='XRE0bBAnE48', G85='ypMzDNxuQuM', G86='E98Esroe3yk', G87='xGvLNTYPKvM', G88='nThenpQVpL4').items():
    m = json.load(open(R + f'data/derived/two_athlete/holdout_v101/sources/{v}/metadata.json', encoding='utf-8'))
    print(g, v, {k: m.get(k) for k in ('channel', 'uploader', 'license', 'title')} if isinstance(m, dict) else m)
