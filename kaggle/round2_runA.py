# ==== Round 2 — RUN A: CTGAN on both datasets + NSL-KDD shift (KDDTest-21, unseen subtypes) ====
# 4 workers, 2 per GPU. Expected: about 4-6 hours. Output: /kaggle/working/results_r2A.zip (updated every 5 min).
import subprocess, time, os, glob
os.chdir('/kaggle/working/gc-ids'); os.makedirs('logs', exist_ok=True); os.makedirs('results/raw', exist_ok=True)
CFG = 'python -u -m gcids.run --dataset %s --config configs/base.yaml configs/%s.yaml configs/fast.yaml configs/round2.yaml'
NSL = 'C2-CTGAN GenQ-CTGAN S0 C1 C1b-noise SupCon C3-realpair SCARF C2-VAE C2-GAN GC-mask-GAN LightGBM'
UNSW = 'C2-CTGAN GenQ-CTGAN'
def job(gpu, ds, seeds, variants, out):
    return 'export CUDA_VISIBLE_DEVICES=%d; ' % gpu + CFG % (ds, ds) + ' --seeds %s --variants %s --device cuda --out results/raw/%s.jsonl' % (seeds, variants, out)
cmds = {
    'a1': job(0, 'nslkdd', '42 123 456 789', NSL, 'r2_nsl_a'),
    'a2': job(1, 'nslkdd', '1011 2024 2025 3407', NSL, 'r2_nsl_b'),
    'a3': job(0, 'unswnb15', '42 123 456 789 1011', UNSW, 'r2_unsw_a') + '; ' + job(0, 'nslkdd', '7777', NSL, 'r2_nsl_c'),
    'a4': job(1, 'unswnb15', '2024 2025 3407 7777 31337', UNSW, 'r2_unsw_b') + '; ' + job(1, 'nslkdd', '31337', NSL, 'r2_nsl_d'),
}
jobs = []
for name, cmd in cmds.items():
    jobs.append(subprocess.Popen(cmd, shell=True, executable='/bin/bash', stdout=open('logs/' + name + '.log', 'w'), stderr=subprocess.STDOUT))
t0 = time.time()
def count(f):
    t = open(f).read()
    return t.count(' DONE '), t.count('FAILED') + t.count('Traceback')
while any(p.poll() is None for p in jobs):
    time.sleep(300)
    s = {os.path.basename(f)[:-4]: count(f) for f in sorted(glob.glob('logs/*.log'))}
    print('%.0f min | done/failed: %s' % ((time.time() - t0) / 60, s), flush=True)
    subprocess.run('zip -rqu /kaggle/working/results_r2A.zip results logs', shell=True)
subprocess.run('zip -rq /kaggle/working/results_r2A.zip results logs', shell=True)
for f in sorted(glob.glob('logs/*.log')):
    t = open(f).read()
    print(f, 'DONE:', t.count(' DONE '), 'FAILED:', t.count('FAILED'), 'Traceback:', t.count('Traceback'))
    if 'Traceback' in t:
        print(t[t.find('Traceback'):][:1500])
print('finished in %.0f min' % ((time.time() - t0) / 60))
