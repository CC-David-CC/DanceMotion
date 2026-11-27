# Step 72 decision

Keep the four-state branch as the control. The 64-state branch fails the frozen promotion rule. Both received 2,000 updates and 40,000 image exposures from the same Step 69 initialization. Reserved evaluation comprises 32 body states from two related performances, each seen in five views.

| Reserved metric | Four states | 64 states |
|---|---:|---:|
| Mean joint error, px | 4.127 | 3.961 |
| P95 joint error, px | 20.113 | 11.147 |
| Mean error / projected joint height, left | 2.389% | 2.775% |
| Mean error / projected joint height, right | 2.333% | 2.730% |
| Ankle mean, px | 2.783 | 2.147 |
| Hindfoot (heel proxy) mean, px | 3.149 | 1.951 |
| Toe mean, px | 2.683 | 1.392 |

The sweep view improved from 10.91 to 4.46 px mean. All four fixed views regressed, from 2.24–2.54 to 3.73–3.93 px. Relative ankle error rose from 1.189% to 1.492% of projected height. This is a tradeoff across views and scales. The existing design cannot isolate scale from camera trajectory. Reserved records lack joint visibility labels; ancestral Step 68 exposure labels concern different performances.

Next experiment: test scale augmentation as the sole change to the 64-state training recipe, preserving optimization budget and transforming target coordinates with the image. Evaluate with matched apparent-height bands across fixed and moving cameras. Use left/right for development from now on and reserve fresh whole performances for confirmation. Stop here before starting that experiment.

The complete per-performance, per-camera, size-band and anatomical results (including normalized p95 and the original Step 69 baseline) are in reserved.csv. The protocol, capture handoff, immutable manifest, branch reports, and final verification bind the inputs and checkpoints.

narrow final checkpoint: {'bytes': 24440050, 'path': 'final.pt', 'sha256': 'bcc42be8ed37dda5f6a847c530fe28fc9898a634b504c0c55fb37e03574f04d8', 'step': 4000}

broad final checkpoint: {'bytes': 24542322, 'path': 'final.pt', 'sha256': '02dedfdc6d059e7121629a53985257dbedeac97d33e0ec40921626e6c3fe847f', 'step': 4000}

Dataset SHA-256: 0fbd3c8261d1fa005fb2f79a443d40053c7e479f02af4cc2439cdfb04a22583f
