# Round-2 analysis (PREREG.md)

Generated 2026-11-20 05:54. Metric: Macro-F1 of the MLP probe unless stated. Holm within each family; verdict 'A > B' needs Holm p < 0.05 in BOTH the t-test and the Wilcoxon test; 'equivalent' = TOST p < 0.05 with margin ±0.02.

## Coverage (records per source)

| source   | dataset           |   records |
|:---------|:------------------|----------:|
| kaggleA  | nslkdd            |       120 |
| kaggleA  | unswnb15          |        20 |
| kaggleB  | x_nslkdd2unswnb15 |       100 |
| kaggleB  | x_unswnb152nslkdd |       100 |
| r2_4090  | nslkdd            |       127 |
| r2_4090  | unswnb15          |        75 |
| round1   | nslkdd            |       126 |
| round1   | unswnb15          |       132 |

## H1 – stronger conditional generator

**nslkdd**

| generator | MMD² | precision | recall | density | coverage | C2ST AUC |
|---|---|---|---|---|---|---|
| GenQ-VAE | 0.0281 | 0.7248 | 0.0017 | 1.7869 | 0.0090 | 0.5866 |
| GenQ-GAN | 0.0017 | 0.6048 | 0.5032 | 1.2890 | 0.2551 | 0.7971 |
| GenQ-CTGAN | 0.0083 | 0.3753 | 0.9358 | 0.2041 | 0.2367 | 0.7881 |

pre-registered rule 'fidelity does not drive downstream results' withdrawn (C2-* > C3-realpair): True; generator has lower MMD² than the cGAN: {'VAE': False, 'CTGAN': False}

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C2-CTGAN | C2-GAN | 10 | 0.5866 | 0.5491 | +0.0375 | [+0.0145, +0.0573] | 0.010 (0.020) | 0.014 (0.027) | 0.918 | A > B | kaggleA |
| C2-CTGAN | C3-realpair | 10 | 0.5866 | 0.5464 | +0.0402 | [+0.0268, +0.0518] | 0.000 (0.001) | 0.004 (0.012) | 0.993 | A > B | kaggleA |
| C2-CTGAN | C1b-noise | 10 | 0.5866 | 0.5780 | +0.0086 | [-0.0100, +0.0277] | 0.420 (0.420) | 0.695 (0.695) | 0.146 | no detectable difference | kaggleA |

**unswnb15**

| generator | MMD² | precision | recall | density | coverage | C2ST AUC |
|---|---|---|---|---|---|---|
| GenQ-VAE | 0.0615 | 0.4533 | 0.0000 | 12.9364 | 0.0457 | 0.6070 |
| GenQ-GAN | 0.0017 | 0.6717 | 0.6857 | 8.0261 | 0.3853 | 0.8160 |
| GenQ-CTGAN | 0.0113 | 0.4859 | 0.9314 | 0.3361 | 0.3959 | 0.7702 |

pre-registered rule 'fidelity does not drive downstream results' withdrawn (C2-* > C3-realpair): False; generator has lower MMD² than the cGAN: {'VAE': False, 'CTGAN': False}

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C2-CTGAN | C2-GAN | 10 | 0.3896 | 0.3739 | +0.0156 | [+0.0112, +0.0200] | 0.000 (0.000) | 0.002 (0.006) | 0.051 | A > B | mixed:kaggleA+round1 |
| C2-CTGAN | C3-realpair | 10 | 0.3896 | 0.3954 | -0.0058 | [-0.0104, -0.0015] | 0.039 (0.039) | 0.084 (0.084) | 0.000 | equivalent (±0.02) | mixed:kaggleA+round1 |
| C2-CTGAN | C1b-noise | 10 | 0.3896 | 0.3531 | +0.0365 | [+0.0296, +0.0441] | 0.000 (0.000) | 0.002 (0.006) | 0.999 | A > B | mixed:kaggleA+round1 |

## H2 – generated views with scarce labels

**nslkdd@lab0.01**

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C2-GAN@lab0.01 | C3-realpair@lab0.01 | 3 | 0.5529 | 0.5335 | +0.0193 | [+0.0017, +0.0528] | 0.368 (0.902) | 0.250 (0.750) | 0.486 | no detectable difference | r2_4090 |
| C2-DDPM@lab0.01 | C3-realpair@lab0.01 | 3 | 0.5032 | 0.5335 | -0.0304 | [-0.0714, +0.0037] | 0.301 (0.902) | 0.500 (1.000) | 0.658 | no detectable difference | r2_4090 |
| C2-CTGAN@lab0.01 | C3-realpair@lab0.01 | 3 | 0.5462 | 0.5335 | +0.0127 | [-0.0405, +0.0499] | 0.687 (0.902) | 0.750 (1.000) | 0.407 | no detectable difference | r2_4090 |

**nslkdd@lab0.05**

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C2-GAN@lab0.05 | C3-realpair@lab0.05 | 3 | 0.5558 | 0.5325 | +0.0233 | [-0.0103, +0.0671] | 0.416 (1.000) | 0.500 (1.000) | 0.551 | no detectable difference | r2_4090 |
| C2-DDPM@lab0.05 | C3-realpair@lab0.05 | 3 | 0.5210 | 0.5325 | -0.0115 | [-0.0342, +0.0095] | 0.460 (1.000) | 0.500 (1.000) | 0.285 | no detectable difference | r2_4090 |
| C2-CTGAN@lab0.05 | C3-realpair@lab0.05 | 3 | 0.5387 | 0.5325 | +0.0062 | [-0.0180, +0.0324] | 0.712 (1.000) | 0.750 (1.000) | 0.222 | no detectable difference | r2_4090 |

**nslkdd@lab0.2**

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C2-GAN@lab0.2 | C3-realpair@lab0.2 | 3 | 0.5847 | 0.5705 | +0.0142 | [-0.0072, +0.0374] | 0.387 (0.397) | 0.500 (1.000) | 0.348 | no detectable difference | r2_4090 |
| C2-DDPM@lab0.2 | C3-realpair@lab0.2 | 3 | 0.5448 | 0.5705 | -0.0257 | [-0.0528, -0.0101] | 0.199 (0.397) | 0.250 (0.750) | 0.643 | no detectable difference | r2_4090 |
| C2-CTGAN@lab0.2 | C3-realpair@lab0.2 | 2 | 0.6060 | 0.5650 | +0.0409 | [+0.0366, +0.0453] | 0.067 (0.200) | 0.500 (1.000) | 0.935 | no detectable difference | r2_4090 |

**unswnb15@lab0.01**

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C2-GAN@lab0.01 | C3-realpair@lab0.01 | 2 | 0.3666 | 0.3400 | +0.0266 | [+0.0187, +0.0345] | 0.183 (0.532) | 0.500 (1.000) | 0.722 | no detectable difference | r2_4090 |
| C2-DDPM@lab0.01 | C3-realpair@lab0.01 | 2 | 0.3661 | 0.3400 | +0.0261 | [+0.0186, +0.0335] | 0.177 (0.532) | 0.500 (1.000) | 0.718 | no detectable difference | r2_4090 |
| C2-CTGAN@lab0.01 | C3-realpair@lab0.01 | 2 | 0.3356 | 0.3400 | -0.0043 | [-0.0110, +0.0023] | 0.632 (0.632) | 1.000 (1.000) | 0.128 | no detectable difference | r2_4090 |

**unswnb15@lab0.05**

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C2-GAN@lab0.05 | C3-realpair@lab0.05 | 2 | 0.3734 | 0.3749 | -0.0015 | [-0.0063, +0.0033] | 0.804 (0.804) | 1.000 (1.000) | 0.081 | no detectable difference | r2_4090 |
| C2-DDPM@lab0.05 | C3-realpair@lab0.05 | 2 | 0.3830 | 0.3749 | +0.0081 | [+0.0022, +0.0140] | 0.401 (0.802) | 0.500 (1.000) | 0.147 | no detectable difference | r2_4090 |
| C2-CTGAN@lab0.05 | C3-realpair@lab0.05 | 2 | 0.3622 | 0.3749 | -0.0127 | [-0.0154, -0.0100] | 0.132 (0.395) | 0.500 (1.000) | 0.112 | no detectable difference | r2_4090 |

## H3 – label-free generative views vs label-free augmentations

**nslkdd@lab0.01**

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G-DDPM-edit@lab0.01 | C1@lab0.01 | 3 | 0.5686 | 0.5692 | -0.0006 | [-0.0185, +0.0156] | 0.957 (1.000) | 1.000 (1.000) | 0.094 | no detectable difference | r2_4090 |
| G-DDPM-edit@lab0.01 | C1b-noise@lab0.01 | 3 | 0.5686 | 0.5797 | -0.0111 | [-0.0428, +0.0243] | 0.626 (1.000) | 0.750 (1.000) | 0.346 | no detectable difference | r2_4090 |
| G-DDPM-edit@lab0.01 | SCARF@lab0.01 | 3 | 0.5686 | 0.5754 | -0.0068 | [-0.0181, -0.0002] | 0.354 (1.000) | 0.250 (1.000) | 0.073 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.01 | C1@lab0.01 | 3 | 0.5686 | 0.5692 | -0.0006 | [-0.0230, +0.0386] | 0.979 (1.000) | 1.000 (1.000) | 0.214 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.01 | C1b-noise@lab0.01 | 3 | 0.5686 | 0.5797 | -0.0111 | [-0.0668, +0.0473] | 0.769 (1.000) | 0.750 (1.000) | 0.406 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.01 | SCARF@lab0.01 | 3 | 0.5686 | 0.5754 | -0.0068 | [-0.0421, +0.0209] | 0.751 (1.000) | 1.000 (1.000) | 0.275 | no detectable difference | r2_4090 |

**nslkdd@lab0.05**

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G-DDPM-edit@lab0.05 | C1@lab0.05 | 3 | 0.5623 | 0.5804 | -0.0181 | [-0.0416, +0.0163] | 0.411 (1.000) | 0.500 (1.000) | 0.463 | no detectable difference | r2_4090 |
| G-DDPM-edit@lab0.05 | C1b-noise@lab0.05 | 3 | 0.5623 | 0.5783 | -0.0160 | [-0.0508, +0.0248] | 0.543 (1.000) | 0.750 (1.000) | 0.436 | no detectable difference | r2_4090 |
| G-DDPM-edit@lab0.05 | SCARF@lab0.05 | 3 | 0.5623 | 0.5881 | -0.0259 | [-0.0555, -0.0085] | 0.224 (1.000) | 0.250 (1.000) | 0.634 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.05 | C1@lab0.05 | 3 | 0.6092 | 0.5804 | +0.0289 | [+0.0039, +0.0420] | 0.147 (0.883) | 0.250 (1.000) | 0.724 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.05 | C1b-noise@lab0.05 | 3 | 0.6092 | 0.5783 | +0.0310 | [-0.0053, +0.0492] | 0.230 (1.000) | 0.500 (1.000) | 0.697 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.05 | SCARF@lab0.05 | 3 | 0.6092 | 0.5881 | +0.0211 | [-0.0100, +0.0575] | 0.395 (1.000) | 0.500 (1.000) | 0.520 | no detectable difference | r2_4090 |

**nslkdd@lab0.2**

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G-DDPM-edit@lab0.2 | C1@lab0.2 | 3 | 0.5886 | 0.6129 | -0.0243 | [-0.0662, +0.0058] | 0.377 (1.000) | 0.500 (1.000) | 0.570 | no detectable difference | r2_4090 |
| G-DDPM-edit@lab0.2 | C1b-noise@lab0.2 | 3 | 0.5886 | 0.5845 | +0.0041 | [-0.0115, +0.0335] | 0.808 (1.000) | 1.000 (1.000) | 0.196 | no detectable difference | r2_4090 |
| G-DDPM-edit@lab0.2 | SCARF@lab0.2 | 3 | 0.5886 | 0.6110 | -0.0224 | [-0.0501, +0.0182] | 0.392 (1.000) | 0.500 (1.000) | 0.541 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.2 | C1@lab0.2 | 3 | 0.6195 | 0.6129 | +0.0066 | [-0.0514, +0.0415] | 0.843 (1.000) | 1.000 (1.000) | 0.345 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.2 | C1b-noise@lab0.2 | 3 | 0.6195 | 0.5845 | +0.0350 | [+0.0050, +0.0574] | 0.154 (0.925) | 0.250 (1.000) | 0.781 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.2 | SCARF@lab0.2 | 3 | 0.6195 | 0.6110 | +0.0085 | [-0.0353, +0.0721] | 0.820 (1.000) | 1.000 (1.000) | 0.378 | no detectable difference | r2_4090 |

**unswnb15@lab0.01**

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G-DDPM-edit@lab0.01 | C1@lab0.01 | 2 | 0.3374 | 0.3622 | -0.0248 | [-0.0314, -0.0182] | 0.166 (0.646) | 0.500 (1.000) | 0.701 | no detectable difference | r2_4090 |
| G-DDPM-edit@lab0.01 | C1b-noise@lab0.01 | 2 | 0.3374 | 0.3335 | +0.0039 | [+0.0032, +0.0045] | 0.108 (0.646) | 0.500 (1.000) | 0.013 | equivalent (±0.02) | r2_4090 |
| G-DDPM-edit@lab0.01 | SCARF@lab0.01 | 2 | 0.3374 | 0.3540 | -0.0167 | [-0.0196, -0.0137] | 0.112 (0.646) | 0.500 (1.000) | 0.231 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.01 | C1@lab0.01 | 2 | 0.2888 | 0.3622 | -0.0734 | [-0.0975, -0.0493] | 0.202 (0.646) | 0.500 (1.000) | 0.865 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.01 | C1b-noise@lab0.01 | 2 | 0.2888 | 0.3335 | -0.0447 | [-0.0628, -0.0265] | 0.246 (0.646) | 0.500 (1.000) | 0.798 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.01 | SCARF@lab0.01 | 2 | 0.2888 | 0.3540 | -0.0652 | [-0.0798, -0.0507] | 0.140 (0.646) | 0.500 (1.000) | 0.901 | no detectable difference | r2_4090 |

**unswnb15@lab0.05**

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G-DDPM-edit@lab0.05 | C1@lab0.05 | 2 | 0.3553 | 0.3885 | -0.0332 | [-0.0349, -0.0315] | 0.033 (0.200) | 0.500 (1.000) | 0.958 | trend (unadjusted p<0.05 only) | r2_4090 |
| G-DDPM-edit@lab0.05 | C1b-noise@lab0.05 | 2 | 0.3553 | 0.3567 | -0.0014 | [-0.0027, -0.0001] | 0.475 (0.475) | 0.500 (1.000) | 0.022 | equivalent (±0.02) | r2_4090 |
| G-DDPM-edit@lab0.05 | SCARF@lab0.05 | 2 | 0.3553 | 0.3754 | -0.0201 | [-0.0227, -0.0175] | 0.082 (0.411) | 0.500 (1.000) | 0.512 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.05 | C1@lab0.05 | 2 | 0.3071 | 0.3885 | -0.0814 | [-0.0919, -0.0708] | 0.082 (0.411) | 0.500 (1.000) | 0.946 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.05 | C1b-noise@lab0.05 | 2 | 0.3071 | 0.3567 | -0.0496 | [-0.0597, -0.0395] | 0.128 (0.411) | 0.500 (1.000) | 0.895 | no detectable difference | r2_4090 |
| G-VAE-recon@lab0.05 | SCARF@lab0.05 | 2 | 0.3071 | 0.3754 | -0.0683 | [-0.0797, -0.0568] | 0.106 (0.411) | 0.500 (1.000) | 0.926 | no detectable difference | r2_4090 |

## H4 – label-free pretraining vs supervised (scarce labels)

**nslkdd@lab1**

best label-free method by validation Macro-F1: C1 ({'C1': 0.7047, 'C1b-noise': 0.6721, 'SCARF': 0.6904})

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | S0 | 10 | 0.6142 | 0.5981 | +0.0161 | [-0.0019, +0.0350] | 0.135 (0.135) | 0.275 (0.275) | 0.351 | no detectable difference | kaggleA |
| C1 | LightGBM | 10 | 0.6142 | 0.5459 | +0.0684 | [+0.0534, +0.0850] | 0.000 (0.000) | 0.002 (0.004) | 1.000 | A > B | kaggleA |

**nslkdd@lab0.01**

best label-free method by validation Macro-F1: SCARF@lab0.01 ({'C1@lab0.01': 0.8605, 'C1b-noise@lab0.01': 0.8325, 'G-DDPM-edit@lab0.01': 0.828, 'G-VAE-recon@lab0.01': 0.791, 'SCARF@lab0.01': 0.8803})

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SCARF@lab0.01 | S0@lab0.01 | 3 | 0.5754 | 0.5695 | +0.0058 | [-0.0020, +0.0167] | 0.411 (0.411) | 0.500 (0.500) | 0.064 | no detectable difference | r2_4090 |
| SCARF@lab0.01 | LightGBM@lab0.01 | 3 | 0.5754 | 0.5146 | +0.0607 | [+0.0393, +0.0859] | 0.047 (0.093) | 0.250 (0.500) | 0.952 | trend (unadjusted p<0.05 only) | r2_4090 |

**nslkdd@lab0.05**

best label-free method by validation Macro-F1: SCARF@lab0.05 ({'C1@lab0.05': 0.8003, 'C1b-noise@lab0.05': 0.772, 'G-DDPM-edit@lab0.05': 0.7603, 'G-VAE-recon@lab0.05': 0.7458, 'SCARF@lab0.05': 0.8258})

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SCARF@lab0.05 | S0@lab0.05 | 3 | 0.5881 | 0.5491 | +0.0390 | [+0.0129, +0.0542] | 0.097 (0.097) | 0.250 (0.500) | 0.858 | no detectable difference | r2_4090 |
| SCARF@lab0.05 | LightGBM@lab0.05 | 3 | 0.5881 | 0.5309 | +0.0572 | [+0.0393, +0.0729] | 0.028 (0.056) | 0.250 (0.500) | 0.969 | trend (unadjusted p<0.05 only) | r2_4090 |

**nslkdd@lab0.2**

best label-free method by validation Macro-F1: C1@lab0.2 ({'C1@lab0.2': 0.7694, 'C1b-noise@lab0.2': 0.7226, 'G-DDPM-edit@lab0.2': 0.7133, 'G-VAE-recon@lab0.2': 0.6967, 'SCARF@lab0.2': 0.7504})

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1@lab0.2 | S0@lab0.2 | 3 | 0.6129 | 0.5637 | +0.0492 | [+0.0386, +0.0628] | 0.021 (0.041) | 0.250 (0.500) | 0.972 | trend (unadjusted p<0.05 only) | r2_4090 |
| C1@lab0.2 | LightGBM@lab0.2 | 3 | 0.6129 | 0.5443 | +0.0686 | [+0.0435, +0.1004] | 0.055 (0.055) | 0.250 (0.500) | 0.949 | no detectable difference | r2_4090 |

**unswnb15@lab1**

best label-free method by validation Macro-F1: C1 ({'C1': 0.4611, 'C1b-noise': 0.4102, 'SCARF': 0.4532})

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | S0 | 10 | 0.3895 | 0.4086 | -0.0191 | [-0.0252, -0.0130] | 0.000 (0.000) | 0.004 (0.008) | 0.390 | A < B | round1 |
| C1 | LightGBM | 6 | 0.3871 | 0.5191 | -0.1320 | [-0.1448, -0.1196] | 0.000 (0.000) | 0.031 (0.031) | 1.000 | A < B | round1 |

**unswnb15@lab0.01**

best label-free method by validation Macro-F1: C1@lab0.01 ({'C1@lab0.01': 0.5042, 'C1b-noise@lab0.01': 0.4726, 'G-DDPM-edit@lab0.01': 0.4611, 'G-VAE-recon@lab0.01': 0.3983, 'SCARF@lab0.01': 0.4975})

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1@lab0.01 | S0@lab0.01 | 2 | 0.3622 | 0.3756 | -0.0134 | [-0.0282, +0.0014] | 0.532 (0.532) | 1.000 (1.000) | 0.366 | no detectable difference | r2_4090 |
| C1@lab0.01 | LightGBM@lab0.01 | 2 | 0.3622 | 0.4283 | -0.0661 | [-0.0679, -0.0643] | 0.018 (0.035) | 0.500 (1.000) | 0.987 | trend (unadjusted p<0.05 only) | r2_4090 |

**unswnb15@lab0.05**

best label-free method by validation Macro-F1: C1@lab0.05 ({'C1@lab0.05': 0.4578, 'C1b-noise@lab0.05': 0.4224, 'G-DDPM-edit@lab0.05': 0.4079, 'G-VAE-recon@lab0.05': 0.3809, 'SCARF@lab0.05': 0.4485})

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1@lab0.05 | S0@lab0.05 | 2 | 0.3885 | 0.3887 | -0.0002 | [-0.0005, +0.0001] | 0.618 (0.618) | 1.000 (1.000) | 0.004 | equivalent (±0.02) | r2_4090 |
| C1@lab0.05 | LightGBM@lab0.05 | 2 | 0.3885 | 0.4593 | -0.0708 | [-0.0765, -0.0652] | 0.051 (0.101) | 0.500 (1.000) | 0.965 | no detectable difference | r2_4090 |

## H5 – unseen-subtype mechanism (NSL-KDD)

**@lab1**

| method | unseen DR | seen DR | gap | KDDTest-21 F1 | n |
|---|---|---|---|---|---|
| C1 | 0.6033 | 0.9294 | -0.3261 | 0.5207 | 10 |
| C1b-noise | 0.4685 | 0.8534 | -0.3849 | 0.4708 | 10 |
| C2-GAN | 0.4132 | 0.7616 | -0.3484 | 0.4497 | 10 |
| C3-realpair | 0.4495 | 0.7719 | -0.3224 | 0.4476 | 10 |
| SCARF | 0.3885 | 0.9176 | -0.5292 | 0.5378 | 10 |
| SupCon | 0.4299 | 0.7593 | -0.3294 | 0.4520 | 10 |

label-aware minus label-free gap: +0.0800 [+0.0509, +0.1125], t p = 0.001, Wilcoxon p = 0.002 -> H5 supported: False

**@lab0.01**

| method | unseen DR | seen DR | gap | KDDTest-21 F1 | n |
|---|---|---|---|---|---|
| C1@lab0.01 | 0.4229 | 0.8177 | -0.3947 | 0.4646 | 3 |
| C1b-noise@lab0.01 | 0.4812 | 0.8308 | -0.3497 | 0.4712 | 3 |
| C2-GAN@lab0.01 | 0.3999 | 0.7957 | -0.3958 | 0.4493 | 3 |
| C3-realpair@lab0.01 | 0.4929 | 0.7815 | -0.2886 | 0.4335 | 3 |
| G-DDPM-edit@lab0.01 | 0.5236 | 0.8064 | -0.2829 | 0.4593 | 3 |
| G-VAE-recon@lab0.01 | 0.5000 | 0.8235 | -0.3235 | 0.4909 | 3 |
| SCARF@lab0.01 | 0.3036 | 0.8297 | -0.5260 | 0.4639 | 3 |
| SupCon@lab0.01 | 0.5316 | 0.7621 | -0.2305 | 0.4475 | 3 |

label-aware minus label-free gap: +0.0704 [+0.0401, +0.1300], t p = 0.142, Wilcoxon p = 0.250 -> H5 supported: False

**@lab0.05**

| method | unseen DR | seen DR | gap | KDDTest-21 F1 | n |
|---|---|---|---|---|---|
| C1@lab0.05 | 0.4144 | 0.8285 | -0.4141 | 0.4836 | 3 |
| C1b-noise@lab0.05 | 0.3236 | 0.8124 | -0.4888 | 0.4698 | 3 |
| C2-GAN@lab0.05 | 0.4730 | 0.7554 | -0.2825 | 0.4658 | 3 |
| C3-realpair@lab0.05 | 0.4826 | 0.7411 | -0.2586 | 0.4343 | 3 |
| G-DDPM-edit@lab0.05 | 0.5064 | 0.8045 | -0.2981 | 0.4559 | 3 |
| G-VAE-recon@lab0.05 | 0.4773 | 0.8099 | -0.3325 | 0.5102 | 3 |
| SCARF@lab0.05 | 0.3136 | 0.8384 | -0.5248 | 0.4807 | 3 |
| SupCon@lab0.05 | 0.5160 | 0.7551 | -0.2391 | 0.4667 | 3 |

label-aware minus label-free gap: +0.1516 [+0.1363, +0.1599], t p = 0.003, Wilcoxon p = 0.250 -> H5 supported: False

**@lab0.2**

| method | unseen DR | seen DR | gap | KDDTest-21 F1 | n |
|---|---|---|---|---|---|
| C1@lab0.2 | 0.4830 | 0.8584 | -0.3754 | 0.5159 | 3 |
| C1b-noise@lab0.2 | 0.3812 | 0.8285 | -0.4474 | 0.4745 | 3 |
| C2-GAN@lab0.2 | 0.4211 | 0.8282 | -0.4071 | 0.4929 | 3 |
| C3-realpair@lab0.2 | 0.4662 | 0.7809 | -0.3147 | 0.4715 | 3 |
| G-DDPM-edit@lab0.2 | 0.5247 | 0.8313 | -0.3065 | 0.4827 | 3 |
| G-VAE-recon@lab0.2 | 0.4924 | 0.8240 | -0.3316 | 0.5150 | 3 |
| SCARF@lab0.2 | 0.3319 | 0.8679 | -0.5360 | 0.5051 | 3 |
| SupCon@lab0.2 | 0.4575 | 0.7857 | -0.3282 | 0.4669 | 3 |

label-aware minus label-free gap: +0.0494 [+0.0280, +0.0688], t p = 0.053, Wilcoxon p = 0.250 -> H5 supported: False

## H6 – cross-dataset shift

**x_nslkdd2unswnb15**

| method | in-domain | target | drop | 95 % CI | Holm p | target SD |
|---|---|---|---|---|---|---|
| SCARF | 0.8148 | 0.5009 | -0.3139 | [-0.3227, -0.3044] | 0.000 | 0.0056 |
| C1 | 0.8198 | 0.4749 | -0.3449 | [-0.3773, -0.3227] | 0.000 | 0.0540 |
| C2-CTGAN | 0.8425 | 0.4644 | -0.3781 | [-0.4182, -0.3516] | 0.000 | 0.0587 |
| C2-GAN | 0.8338 | 0.4551 | -0.3787 | [-0.4099, -0.3516] | 0.000 | 0.0463 |
| SupCon | 0.8574 | 0.3992 | -0.4582 | [-0.4869, -0.4246] | 0.000 | 0.0524 |
| C3-realpair | 0.8571 | 0.3844 | -0.4727 | [-0.4978, -0.4393] | 0.000 | 0.0519 |
| S0 | 0.8610 | 0.3800 | -0.4809 | [-0.4916, -0.4716] | 0.000 | 0.0143 |
| C2-VAE | 0.8642 | 0.3797 | -0.4845 | [-0.5181, -0.4418] | 0.000 | 0.0557 |
| C1b-noise | 0.8407 | 0.3644 | -0.4763 | [-0.5076, -0.4358] | 0.000 | 0.0667 |
| LightGBM | 0.8260 | 0.3315 | -0.4945 | [-0.5004, -0.4882] | 0.000 | 0.0010 |

all methods degrade: True; Kendall τ (in-domain vs target ranking): {'tau': -0.37777777777777777, 'p': 0.1557418430335097}

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C2-GAN | C3-realpair | 10 | 0.4551 | 0.3844 | +0.0707 | [+0.0171, +0.1128] | 0.023 (0.029) | 0.064 (0.064) | 0.959 | trend (unadjusted p<0.05 only) | kaggleB |
| C2-GAN | C1b-noise | 10 | 0.4551 | 0.3644 | +0.0908 | [+0.0292, +0.1404] | 0.014 (0.029) | 0.014 (0.027) | 0.978 | A > B | kaggleB |
| C2-GAN | LightGBM | 10 | 0.4551 | 0.3315 | +0.1236 | [+0.0934, +0.1484] | 0.000 (0.000) | 0.002 (0.006) | 1.000 | A > B | kaggleB |

**x_unswnb152nslkdd**

| method | in-domain | target | drop | 95 % CI | Holm p | target SD |
|---|---|---|---|---|---|---|
| C1 | 0.8587 | 0.4430 | -0.4158 | [-0.4722, -0.3589] | 0.000 | 0.0985 |
| LightGBM | 0.9034 | 0.3843 | -0.5191 | [-0.5289, -0.5104] | 0.000 | 0.0150 |
| SupCon | 0.8560 | 0.3454 | -0.5106 | [-0.5397, -0.4825] | 0.000 | 0.0496 |
| C2-GAN | 0.8571 | 0.3432 | -0.5139 | [-0.5634, -0.4609] | 0.000 | 0.0893 |
| SCARF | 0.8524 | 0.3350 | -0.5174 | [-0.5691, -0.4683] | 0.000 | 0.0847 |
| C2-CTGAN | 0.8580 | 0.3280 | -0.5300 | [-0.5650, -0.4913] | 0.000 | 0.0619 |
| C2-VAE | 0.8496 | 0.3184 | -0.5312 | [-0.5489, -0.5137] | 0.000 | 0.0303 |
| C3-realpair | 0.8541 | 0.3170 | -0.5370 | [-0.5685, -0.5032] | 0.000 | 0.0575 |
| C1b-noise | 0.8351 | 0.2815 | -0.5536 | [-0.5813, -0.5263] | 0.000 | 0.0500 |
| S0 | 0.8604 | 0.1852 | -0.6752 | [-0.7172, -0.6301] | 0.000 | 0.0672 |

all methods degrade: True; Kendall τ (in-domain vs target ranking): {'tau': 0.3333333333333333, 'p': 0.21637345679012346}

| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C2-GAN | C3-realpair | 10 | 0.3432 | 0.3170 | +0.0262 | [-0.0426, +0.0907] | 0.492 (0.492) | 0.432 (0.465) | 0.565 | no detectable difference | kaggleB |
| C2-GAN | C1b-noise | 10 | 0.3432 | 0.2815 | +0.0617 | [+0.0011, +0.1251] | 0.099 (0.298) | 0.105 (0.316) | 0.877 | no detectable difference | kaggleB |
| C2-GAN | LightGBM | 10 | 0.3432 | 0.3843 | -0.0411 | [-0.0911, +0.0146] | 0.184 (0.368) | 0.232 (0.465) | 0.761 | no detectable difference | kaggleB |

## H7 – full training budget

*No data yet.*

## H8 – hyper-parameter sensitivity

base means: {'C1b-noise': 0.5704, 'C2-GAN': 0.5473, 'C3-realpair': 0.5427, 'SupCon': 0.5442}

| setting | Kendall τ | stable (τ > 0.6) | means |
|---|---|---|---|

share of stable settings: None

## Overview (latest record per run; mean ± SD over seeds)

**nslkdd **

| method | Macro-F1 | Rare-F1 | n | source | mean wall s |
|---|---|---|---|---|---|
| SCARF | 0.6371 ± 0.0241 | 0.3696 ± 0.0536 | 10 | kaggleA | 207 |
| C1 | 0.6142 ± 0.0269 | 0.3014 ± 0.0419 | 10 | kaggleA | 223 |
| C1b-mixup | 0.6019 ± 0.0230 | 0.3100 ± 0.0445 | 6 | round1 | 151 |
| S0 | 0.5981 ± 0.0249 | 0.2544 ± 0.0581 | 10 | kaggleA | 109 |
| C2-CTGAN | 0.5866 ± 0.0218 | 0.2585 ± 0.0412 | 10 | kaggleA | 3984 |
| C1b-noise | 0.5780 ± 0.0224 | 0.3030 ± 0.0308 | 10 | kaggleA | 238 |
| GC-mask-VAE | 0.5713 ± 0.0264 | 0.1987 ± 0.0708 | 6 | round1 | 158 |
| FT-Transformer | 0.5628 ± 0.0143 | 0.2095 ± 0.0429 | 6 | round1 | 365 |
| C2-VAE | 0.5566 ± 0.0360 | 0.1669 ± 0.0846 | 10 | kaggleA | 500 |
| C2-GAN | 0.5491 ± 0.0266 | 0.1816 ± 0.0604 | 10 | kaggleA | 1039 |
| SupCon | 0.5480 ± 0.0183 | 0.1549 ± 0.0422 | 10 | kaggleA | 258 |
| C3-realpair | 0.5464 ± 0.0191 | 0.1603 ± 0.0414 | 10 | kaggleA | 225 |
| LightGBM | 0.5459 ± 0.0073 | 0.1421 ± 0.0146 | 10 | kaggleA | 584 |
| GC-mask-GAN | 0.5454 ± 0.0181 | 0.1630 ± 0.0401 | 10 | kaggleA | 254 |

**nslkdd @lab0.01**

| method | Macro-F1 | Rare-F1 | n | source | mean wall s |
|---|---|---|---|---|---|
| C1b-noise | 0.5797 ± 0.0189 | 0.3037 ± 0.0257 | 3 | r2_4090 | 122 |
| SCARF | 0.5754 ± 0.0125 | 0.2843 ± 0.0150 | 3 | r2_4090 | 123 |
| C2-VAE | 0.5731 ± 0.0033 | 0.2376 ± 0.0082 | 3 | r2_4090 | 227 |
| C1 | 0.5692 ± 0.0130 | 0.2222 ± 0.0321 | 3 | r2_4090 | 132 |
| G-VAE-recon | 0.5686 ± 0.0384 | 0.3399 ± 0.0318 | 3 | r2_4090 | 273 |
| G-DDPM-edit | 0.5686 ± 0.0155 | 0.2508 ± 0.0497 | 3 | r2_4090 | 1104 |
| S0 | 0.5626 ± 0.0154 | 0.2021 ± 0.0326 | 4 | r2_4090 | 24 |
| C2-GAN | 0.5529 ± 0.0302 | 0.2403 ± 0.0508 | 3 | r2_4090 | 610 |
| C2-CTGAN | 0.5462 ± 0.0107 | 0.2155 ± 0.0317 | 3 | r2_4090 | 339 |
| SupCon | 0.5457 ± 0.0468 | 0.2037 ± 0.0699 | 3 | r2_4090 | 208 |
| C3-realpair | 0.5335 ± 0.0377 | 0.1883 ± 0.0821 | 3 | r2_4090 | 207 |
| S1 | 0.5248 ± 0.0592 | 0.1390 ± 0.1098 | 3 | r2_4090 | 31 |
| LightGBM | 0.5146 ± 0.0181 | 0.1186 ± 0.0424 | 3 | r2_4090 | 4809 |
| C2-DDPM | 0.5032 ± 0.0096 | 0.1045 ± 0.0201 | 3 | r2_4090 | 495 |

**nslkdd @lab0.05**

| method | Macro-F1 | Rare-F1 | n | source | mean wall s |
|---|---|---|---|---|---|
| G-VAE-recon | 0.6092 ± 0.0302 | 0.3221 ± 0.0661 | 3 | r2_4090 | 46 |
| SCARF | 0.5881 ± 0.0116 | 0.2999 ± 0.0360 | 3 | r2_4090 | 37 |
| C1 | 0.5804 ± 0.0112 | 0.2531 ± 0.0280 | 3 | r2_4090 | 51 |
| C1b-noise | 0.5783 ± 0.0098 | 0.2899 ± 0.0354 | 3 | r2_4090 | 39 |
| G-DDPM-edit | 0.5623 ± 0.0308 | 0.2296 ± 0.0312 | 3 | r2_4090 | 39 |
| SupCon | 0.5590 ± 0.0074 | 0.1612 ± 0.0171 | 3 | r2_4090 | 240 |
| S0 | 0.5562 ± 0.0185 | 0.1652 ± 0.0409 | 4 | r2_4090 | 67 |
| C2-GAN | 0.5558 ± 0.0403 | 0.1700 ± 0.0813 | 3 | r2_4090 | 658 |
| S1 | 0.5434 ± 0.0141 | 0.1272 ± 0.0468 | 3 | r2_4090 | 78 |
| C2-CTGAN | 0.5387 ± 0.0040 | 0.1813 ± 0.0542 | 3 | r2_4090 | 455 |
| C3-realpair | 0.5325 ± 0.0213 | 0.1251 ± 0.0340 | 3 | r2_4090 | 253 |
| LightGBM | 0.5309 ± 0.0154 | 0.1218 ± 0.0216 | 3 | r2_4090 | 8320 |
| C2-VAE | 0.5292 ± 0.0290 | 0.1175 ± 0.0691 | 3 | r2_4090 | 245 |
| C2-DDPM | 0.5210 ± 0.0214 | 0.1393 ± 0.0036 | 3 | r2_4090 | 509 |

**nslkdd @lab0.2**

| method | Macro-F1 | Rare-F1 | n | source | mean wall s |
|---|---|---|---|---|---|
| G-VAE-recon | 0.6195 ± 0.0259 | 0.3413 ± 0.0297 | 3 | r2_4090 | 38 |
| C1 | 0.6129 ± 0.0318 | 0.3016 ± 0.0666 | 3 | r2_4090 | 35 |
| SCARF | 0.6110 ± 0.0311 | 0.3387 ± 0.0455 | 3 | r2_4090 | 40 |
| C2-CTGAN | 0.6060 ± 0.0148 | 0.3221 ± 0.0199 | 2 | r2_4090 | 816 |
| G-DDPM-edit | 0.5886 ± 0.0063 | 0.2935 ± 0.0401 | 3 | r2_4090 | 35 |
| C2-GAN | 0.5847 ± 0.0111 | 0.2458 ± 0.0530 | 3 | r2_4090 | 647 |
| C1b-noise | 0.5845 ± 0.0244 | 0.3046 ± 0.0530 | 3 | r2_4090 | 39 |
| S1 | 0.5733 ± 0.0242 | 0.2170 ± 0.1005 | 2 | r2_4090 | 64 |
| C3-realpair | 0.5705 ± 0.0113 | 0.2259 ± 0.0428 | 3 | r2_4090 | 231 |
| SupCon | 0.5656 ± 0.0289 | 0.2218 ± 0.0581 | 3 | r2_4090 | 249 |
| S0 | 0.5649 ± 0.0190 | 0.2156 ± 0.0376 | 4 | r2_4090 | 58 |
| C2-VAE | 0.5551 ± 0.0154 | 0.2006 ± 0.0155 | 3 | r2_4090 | 265 |
| C2-DDPM | 0.5448 ± 0.0145 | 0.2036 ± 0.0580 | 3 | r2_4090 | 519 |
| LightGBM | 0.5443 ± 0.0198 | 0.1395 ± 0.0200 | 3 | r2_4090 | 9429 |

**unswnb15 **

| method | Macro-F1 | Rare-F1 | n | source | mean wall s |
|---|---|---|---|---|---|
| LightGBM | 0.5191 ± 0.0027 | 0.3102 ± 0.0074 | 6 | round1 | 1050 |
| S1 | 0.4325 ± 0.0108 | 0.1318 ± 0.0231 | 6 | round1 | 589 |
| FT-Transformer | 0.4178 ± 0.0055 | 0.0907 ± 0.0125 | 6 | round1 | 1103 |
| S0 | 0.4086 ± 0.0046 | 0.0905 ± 0.0080 | 10 | round1 | 142 |
| SupCon | 0.3977 ± 0.0101 | 0.0901 ± 0.0097 | 10 | round1 | 266 |
| C3-realpair | 0.3954 ± 0.0082 | 0.0798 ± 0.0136 | 10 | round1 | 260 |
| C2-VAE | 0.3916 ± 0.0104 | 0.0840 ± 0.0127 | 10 | round1 | 481 |
| C2-CTGAN | 0.3896 ± 0.0039 | 0.0818 ± 0.0054 | 10 | kaggleA | 5458 |
| C1 | 0.3895 ± 0.0130 | 0.0918 ± 0.0085 | 10 | round1 | 254 |
| GC-mask-VAE | 0.3828 ± 0.0048 | 0.0719 ± 0.0080 | 6 | round1 | 264 |
| SCARF | 0.3812 ± 0.0081 | 0.0723 ± 0.0079 | 10 | round1 | 258 |
| GC-mask-GAN | 0.3749 ± 0.0110 | 0.0639 ± 0.0106 | 10 | round1 | 306 |
| C2-GAN | 0.3739 ± 0.0071 | 0.0651 ± 0.0066 | 10 | round1 | 549 |
| C1b-noise | 0.3531 ± 0.0138 | 0.0637 ± 0.0077 | 10 | round1 | 252 |
| C1b-mixup | 0.3510 ± 0.0070 | 0.0556 ± 0.0090 | 6 | round1 | 247 |

**unswnb15 @lab0.01**

| method | Macro-F1 | Rare-F1 | n | source | mean wall s |
|---|---|---|---|---|---|
| LightGBM | 0.4283 ± 0.0230 | 0.1211 ± 0.0177 | 2 | r2_4090 | 10133 |
| S0 | 0.3789 ± 0.0054 | 0.0885 ± 0.0097 | 4 | r2_4090 | 35 |
| S1 | 0.3717 ± 0.0071 | 0.0601 ± 0.0120 | 2 | r2_4090 | 45 |
| C2-GAN | 0.3666 ± 0.0041 | 0.0648 ± 0.0221 | 2 | r2_4090 | 716 |
| C2-DDPM | 0.3661 ± 0.0176 | 0.0521 ± 0.0101 | 2 | r2_4090 | 573 |
| C1 | 0.3622 ± 0.0204 | 0.0655 ± 0.0167 | 2 | r2_4090 | 182 |
| C2-VAE | 0.3608 ± 0.0026 | 0.0618 ± 0.0037 | 2 | r2_4090 | 310 |
| SCARF | 0.3540 ± 0.0069 | 0.0673 ± 0.0029 | 2 | r2_4090 | 183 |
| SupCon | 0.3468 ± 0.0067 | 0.0482 ± 0.0040 | 2 | r2_4090 | 306 |
| C3-realpair | 0.3400 ± 0.0070 | 0.0579 ± 0.0057 | 2 | r2_4090 | 298 |
| G-DDPM-edit | 0.3374 ± 0.0111 | 0.0484 ± 0.0116 | 2 | r2_4090 | 1474 |
| C2-CTGAN | 0.3356 ± 0.0024 | 0.0499 ± 0.0016 | 2 | r2_4090 | 569 |
| C1b-noise | 0.3335 ± 0.0120 | 0.0502 ± 0.0003 | 2 | r2_4090 | 175 |
| G-VAE-recon | 0.2888 ± 0.0136 | 0.0476 ± 0.0029 | 2 | r2_4090 | 384 |

**unswnb15 @lab0.05**

| method | Macro-F1 | Rare-F1 | n | source | mean wall s |
|---|---|---|---|---|---|
| LightGBM | 0.4593 ± 0.0148 | 0.1586 ± 0.0193 | 2 | r2_4090 | 13484 |
| S1 | 0.3987 ± 0.0222 | 0.0896 ± 0.0057 | 2 | r2_4090 | 116 |
| S0 | 0.3914 ± 0.0066 | 0.0910 ± 0.0038 | 3 | r2_4090 | 83 |
| C1 | 0.3885 ± 0.0068 | 0.0898 ± 0.0036 | 2 | r2_4090 | 47 |
| C2-DDPM | 0.3830 ± 0.0096 | 0.0747 ± 0.0111 | 2 | r2_4090 | 619 |
| SupCon | 0.3757 ± 0.0023 | 0.0752 ± 0.0140 | 2 | r2_4090 | 357 |
| SCARF | 0.3754 ± 0.0081 | 0.0715 ± 0.0065 | 2 | r2_4090 | 52 |
| C3-realpair | 0.3749 ± 0.0013 | 0.0773 ± 0.0084 | 2 | r2_4090 | 360 |
| C2-GAN | 0.3734 ± 0.0055 | 0.0694 ± 0.0192 | 2 | r2_4090 | 768 |
| C2-VAE | 0.3682 ± 0.0015 | 0.0638 ± 0.0042 | 2 | r2_4090 | 369 |
| C2-CTGAN | 0.3622 ± 0.0050 | 0.0664 ± 0.0039 | 2 | r2_4090 | 754 |
| C1b-noise | 0.3567 ± 0.0062 | 0.0581 ± 0.0033 | 2 | r2_4090 | 53 |
| G-DDPM-edit | 0.3553 ± 0.0044 | 0.0598 ± 0.0045 | 2 | r2_4090 | 51 |
| G-VAE-recon | 0.3071 ± 0.0081 | 0.0354 ± 0.0062 | 2 | r2_4090 | 60 |

**unswnb15 @lab0.2**

| method | Macro-F1 | Rare-F1 | n | source | mean wall s |
|---|---|---|---|---|---|
| LightGBM | 0.4772 ± – | 0.2031 ± – | 1 | r2_4090 | 16602 |
| S0 | 0.4093 ± 0.0157 | 0.1162 ± 0.0165 | 3 | r2_4090 | 90 |
| S1 | 0.3987 ± – | 0.0591 ± – | 1 | r2_4090 | 89 |
| SCARF | 0.3937 ± – | 0.0791 ± – | 1 | r2_4090 | 51 |
| C1 | 0.3918 ± – | 0.0957 ± – | 1 | r2_4090 | 50 |
| SupCon | 0.3865 ± – | 0.0787 ± – | 1 | r2_4090 | 332 |
| C2-VAE | 0.3826 ± – | 0.0769 ± – | 1 | r2_4090 | 394 |
| C3-realpair | 0.3821 ± – | 0.0714 ± – | 1 | r2_4090 | 372 |
| C2-GAN | 0.3738 ± – | 0.0794 ± – | 1 | r2_4090 | 774 |
| C2-CTGAN | 0.3721 ± – | 0.0663 ± – | 1 | r2_4090 | 1321 |
| C2-DDPM | 0.3720 ± – | 0.0703 ± – | 1 | r2_4090 | 630 |
| C1b-noise | 0.3663 ± – | 0.0699 ± – | 1 | r2_4090 | 54 |
| G-DDPM-edit | 0.3495 ± – | 0.0542 ± – | 1 | r2_4090 | 56 |
| G-VAE-recon | 0.3378 ± – | 0.0430 ± – | 1 | r2_4090 | 47 |

**x_nslkdd2unswnb15 **

| method | Macro-F1 | Rare-F1 | n | source | mean wall s |
|---|---|---|---|---|---|
| SCARF | 0.5009 ± 0.0056 | – ± – | 10 | kaggleB | 245 |
| C1 | 0.4749 ± 0.0540 | – ± – | 10 | kaggleB | 253 |
| C2-CTGAN | 0.4644 ± 0.0587 | – ± – | 10 | kaggleB | 1576 |
| C2-GAN | 0.4551 ± 0.0463 | – ± – | 10 | kaggleB | 1012 |
| SupCon | 0.3992 ± 0.0524 | – ± – | 10 | kaggleB | 250 |
| C3-realpair | 0.3844 ± 0.0519 | – ± – | 10 | kaggleB | 251 |
| S0 | 0.3800 ± 0.0143 | – ± – | 10 | kaggleB | 112 |
| C2-VAE | 0.3797 ± 0.0557 | – ± – | 10 | kaggleB | 488 |
| C1b-noise | 0.3644 ± 0.0667 | – ± – | 10 | kaggleB | 254 |
| LightGBM | 0.3315 ± 0.0010 | – ± – | 10 | kaggleB | 120 |

**x_unswnb152nslkdd **

| method | Macro-F1 | Rare-F1 | n | source | mean wall s |
|---|---|---|---|---|---|
| C1 | 0.4430 ± 0.0985 | – ± – | 10 | kaggleB | 308 |
| LightGBM | 0.3843 ± 0.0150 | – ± – | 10 | kaggleB | 328 |
| SupCon | 0.3454 ± 0.0496 | – ± – | 10 | kaggleB | 335 |
| C2-GAN | 0.3432 ± 0.0893 | – ± – | 10 | kaggleB | 1073 |
| SCARF | 0.3350 ± 0.0847 | – ± – | 10 | kaggleB | 307 |
| C2-CTGAN | 0.3280 ± 0.0619 | – ± – | 10 | kaggleB | 1823 |
| C2-VAE | 0.3184 ± 0.0303 | – ± – | 10 | kaggleB | 594 |
| C3-realpair | 0.3170 ± 0.0575 | – ± – | 10 | kaggleB | 328 |
| C1b-noise | 0.2815 ± 0.0500 | – ± – | 10 | kaggleB | 303 |
| S0 | 0.1852 ± 0.0672 | – ± – | 10 | kaggleB | 147 |
