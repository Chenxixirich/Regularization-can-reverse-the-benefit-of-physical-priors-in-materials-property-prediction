from pathlib import Path
import hashlib
import subprocess
import sys
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Assertions must be enabled')
if sys.argv[1:] not in ([],['--check']):raise SystemExit('Usage: python -B run.py [--check]')
if len(sys.argv)==1:
    for step in (['benchmark.py','validate'],['paths.py'],['audit.py'],['twomode.py'],['robustness.py'],['normalize.py'],['figures.py']):
        subprocess.run([sys.executable,'-B',str(root/'src'/step[0]),*step[1:]],check=True,cwd=root)
table=pd.read_csv(root/'data/inputs.csv')
assert table.groupby('task').size().to_dict()=={'G':601,'K':885,'gap':2432}
assert hashlib.sha256((root/'data/inputs.csv').read_bytes()).hexdigest()=='cb72ae2717d16dd8b8e7e085259862255d55bb93560d152214dd199f7fdddacb'
def load(name):return pd.read_csv(root/'results'/(name+'.csv'))
assert load('folds').groupby(['task','family']).fold.nunique().max()==1
assert len(load('ridge_paths'))==3645 and len(load('grid'))==648
assert (load('crossings').test!='none').sum()==3
table=load('nested').query("task=='K'")
np.testing.assert_allclose(np.sqrt(table.groupby('arm').mse.mean()).iloc[[0,2]],[21.008251,27.253220],atol=2e-6)
repeats=load('repeated');assert repeats.seed.nunique()==20
assert (repeats.gain[np.isclose(repeats.alpha,.1)]<0).all() and (repeats.gain[np.isclose(repeats.alpha,10)]>0).all()
assert len(load('decisions'))==240
assert len(list((root/'figures').glob('*.pdf')))==5
print('PASS: inputs, partitions, paths, controlled checks, retuning and repeated splits.')
