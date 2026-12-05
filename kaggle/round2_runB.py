# ==== Round 2 — RUN B: cross-dataset shift NSL-KDD <-> UNSW-NB15 (binary, shared features) ====
# 4 workers, 2 per GPU. Expected: about 4-6 hours. Output: /kaggle/working/results_r2B.zip (updated every 5 min).
import subprocess, time, os, glob
os.chdir('/kaggle/working/gc-ids'); os.makedirs('logs', exist_ok=True); os.makedirs('results/raw', exist_ok=True)
CFG = 'python -u -m gcids.run --dataset %s --config configs/base.yaml configs/fast.yaml configs/round2.yaml'
X = 'S0 C1 C1b-noise SupCon C3-realpair SCARF C2-VAE C2-GAN C2-CTGAN LightGBM'
def job(gpu, ds, seeds, out):
    return 'export CUDA_VISIBLE_DEVICES=%d; ' % gpu + CFG % ds + ' --seeds %s --variants %s --device cuda --out results/raw/%s.jsonl' % (seeds, X, out)
cmds = {
    'b1': job(0, 'x_nslkdd2unswnb15', '42 123 456 789 1011', 'r2_x_n2u_a'),
    'b2': job(1, 'x_nslkdd2unswnb15', '2024 2025 3407 7777 31337', 'r2_x_n2u_b'),
    'b3': job(0, 'x_unswnb152nslkdd', '42 123 456 789 1011', 'r2_x_u2n_a'),
    'b4': job(1, 'x_unswnb152nslkdd', '2024 2025 3407 7777 31337', 'r2_x_u2n_b'),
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
    subprocess.run('zip -rqu /kaggle/working/results_r2B.zip results logs', shell=True)
subprocess.run('zip -rq /kaggle/working/results_r2B.zip results logs', shell=True)
for f in sorted(glob.glob('logs/*.log')):
    t = open(f).read()
    print(f, 'DONE:', t.count(' DONE '), 'FAILED:', t.count('FAILED'), 'Traceback:', t.count('Traceback'))
    if 'Traceback' in t:
        print(t[t.find('Traceback'):][:1500])
print('finished in %.0f min' % ((time.time() - t0) / 60))
