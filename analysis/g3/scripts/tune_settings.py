"""Values that Pythia 8's built-in e+e- tunes set, read from the installed build (Tune:ee = 1..7).
    python3 tune_settings.py > tune_settings.json"""
import json, pythia8
KEYS = ['TimeShower:alphaSvalue', 'TimeShower:pTmin', 'StringZ:aLund', 'StringZ:bLund', 'StringPT:sigma',
        'StringFlav:probStoUD', 'StringFlav:probQQtoQ', 'StringFlav:mesonUDvector',
        'TimeShower:alphaSorder', 'TimeShower:alphaSuseCMW', 'StringZ:aExtraDiquark', 'StringZ:aExtraSQuark',
        'StringZ:rFactC', 'StringZ:rFactB', 'StringPT:enhancedFraction', 'StringPT:enhancedWidth',
        'StringFlav:probSQtoQQ', 'StringFlav:probQQ1toQQ0', 'StringFlav:mesonSvector', 'StringFlav:mesonCvector',
        'StringFlav:mesonBvector', 'StringFlav:etaSup', 'StringFlav:etaPrimeSup', 'StringFlav:decupletSup',
        'StringFlav:popcornSpair', 'StringFlav:popcornSmeson', 'StringZ:useNonstandardB', 'StringZ:aNonstandardB',
        'StringZ:bNonstandardB', 'StringZ:rFactH']
out = {}
for n in range(0, 8):
    py = pythia8.Pythia('', False)
    if n:
        py.readString(f'Tune:ee = {n}')
    s = py.settings
    row = {}
    for k in KEYS:
        if s.isParm(k):
            row[k] = s.parm(k)
        elif s.isMode(k):
            row[k] = s.mode(k)
        elif s.isFlag(k):
            row[k] = bool(s.flag(k))
    out[str(n)] = row
print(json.dumps(out, indent=1))
