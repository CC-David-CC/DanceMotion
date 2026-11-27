"""Try alternative stereo patch matches when independent joint picks violate arm lengths."""
import argparse
import json

import cv2
import numpy as np

from benchmark import folder, standing
from refine_arm_reach import candidates, fundamental, pair_scores, views
from triangulate import reconstruct


def recover(images, guesses, bank, cameras, matrix, reference, check_agreement):
    points, positions, scores = [], [], []
    for j in range(3):
        front, oblique = [candidates(im, guess[j], bank[f'v{i}_w{j}'], .04)
                          for i,(im,guess) in enumerate(zip(images,guesses))]
        score, distance = pair_scores(front, oblique, matrix)
        eligible = np.flatnonzero((distance <= 2) & (score >= score.max() - .10))
        if not len(eligible):
            return None
        ranks = eligible[np.argsort(score.flat[eligible])[::-1][:8]]
        a,b = np.unravel_index(ranks,score.shape)
        pixels = {views[0]:front[0][a,:2], views[1]:oblique[0][b,:2]}
        points.append(np.stack(list(pixels.values()),axis=1))
        positions.append(reconstruct(pixels,cameras))
        scores.append(score[a,b])
    deviations = [abs(np.linalg.norm(start[:,None]-end,axis=-1)/length-1)
                  for start,end,length in zip(positions,positions[1:],reference)]
    upper,lower = deviations
    valid = (upper[:,:,None] <= .20) & (lower[None,:,:] <= .20)
    if not valid.any():
        return None
    value = (scores[0][:,None,None]+scores[1][None,:,None]+scores[2][None,None,:]
             -upper[:,:,None]-lower[None,:,:])
    indices = np.unravel_index(np.where(valid,value,-np.inf).argmax(),value.shape)
    pixels = np.array([pts[i] for pts,i in zip(points,indices)])
    if not check_agreement:
        return pixels, None, None
    # Compare alternative arms close to the best score in this same image pair.
    a,b,c = np.where(valid & (value >= value[indices] - .10))
    shoulder, elbow, wrist = (xyz[i] for xyz,i in zip(positions,(a,b,c)))
    arm_length = np.linalg.norm(shoulder-elbow,axis=1) + np.linalg.norm(wrist-elbow,axis=1)
    reach = 100 * np.linalg.norm(wrist-shoulder,axis=1) / arm_length
    return pixels, len(reach), float(np.ptp(reach))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agreement',action='store_true',help='Require two near-best arm configurations with reach spread at most five percentage points.')
    agreement=parser.parse_args().agreement
    cv2.setNumThreads(2)
    with np.load(folder/'arm-reach-templates.npz') as archive:
        bank=dict(archive)
    for source in [standing/'raise-right',standing/'candidates/right-wave-261125451']:
        for path in sorted(source.glob('*/blender-views/size-test/arm-length-checked-predictions.npz')):
            cameras=json.loads((path.parents[1]/'calibration-and-joints.json').read_text())['views']
            matrix=fundamental(cameras)
            with np.load(path) as baseline, np.load(path.with_name('arm-size-predictions.npz')) as coarse:
                frames=baseline['frame_indices']
                np.testing.assert_array_equal(frames,coarse['frame_indices'])
                pixels=np.stack([baseline[v+'_pixels'] for v in views],axis=2)
                rescued=np.zeros(len(frames),dtype=bool)
                counts=np.zeros(len(frames),dtype=int)
                spreads=np.full(len(frames),np.nan)
                for i in range(5,len(frames)):
                    if baseline['accepted'][i]:
                        continue
                    images=[cv2.imread(str(path.parent/v/f'frame-{frames[i]+1:04}.png')) for v in views]
                    guess=[coarse[v+'_pixels'][i] for v in views]
                    result=recover(images,guess,bank,cameras,matrix,baseline['initial_segment_lengths_m'],agreement)
                    if result is not None:
                        candidate,count,spread=result
                        if agreement:
                            counts[i],spreads[i]=count,spread
                            if count<2 or spread>5.:
                                continue
                        pixels[i]=candidate
                        rescued[i]=True
                name='arm-agreement-predictions.npz' if agreement else 'arm-recovered-predictions.npz'
                diagnostics=dict(candidate_count=counts,reach_spread_pp=spreads) if agreement else {}
                np.savez_compressed(path.with_name(name),frame_indices=frames,
                                    front_pixels=pixels[:,:,0],oblique_pixels=pixels[:,:,1],rescued=rescued,**diagnostics)
                print(path.parents[2].name,rescued.sum(),flush=True)


if __name__=='__main__':
    main()
