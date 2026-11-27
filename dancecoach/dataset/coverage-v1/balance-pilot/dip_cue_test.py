"""Score each fresh paired sample against both its spatial guide and its written instruction."""
import json

import numpy as np

from screen import HERE,evaluate


def assess():
    decisions=[]
    for matched in sorted((HERE/'dip-cue-matched').glob('*/*/generation.json')):
        relative=matched.parent.relative_to(HERE/'dip-cue-matched')
        reversed_dir=HERE/'dip-cue-reversed'/relative
        a=json.loads(matched.read_text())
        b=json.loads((reversed_dir/'generation.json').read_text())
        for field in ('checkpoint_sha256','encoder_files','stats','prefix_sha256','seed','batch_index',
                      'cfg','steps','frames','block_frames','guide_side','latent_updates_per_block'):
            assert a[field]==b[field],field
        assert a['seed']==261140002 and a['requested_side']==a['guide_side']!=b['requested_side']
        assert a['block_prompts']!=b['block_prompts']
        with np.load(matched.with_name('motion.npz')) as za,np.load(reversed_dir/'motion.npz') as zb:
            np.testing.assert_array_equal(za['guided_path'],zb['guided_path'])
            # Initial reverse diffusion is conditioned on different text, so the
            # final denoiser inputs differ even with the same initial noise seed.
            assert not np.array_equal(za['positions_y_up'],zb['positions_y_up'])
        row=dict(index=a['batch_index'],side=a['guide_side'])
        for name,folder in [('matched',matched.parent),('reversed',reversed_dir)]:
            result={}
            for side in ('left','right'):
                result[side]=evaluate(folder,side)['passes_both']
            row[name]=result
        decisions.append(row)
    assert len(decisions)==24 and len({r['index'] for r in decisions})==24
    summary={}
    for name in ('matched','reversed'):
        guide=sum(x[name][x['side']] for x in decisions)
        opposite=sum(x[name]['right' if x['side']=='left' else 'left'] for x in decisions)
        summary[name]=dict(pairs=len(decisions),guide_side_pass=guide,
                           requested_side_pass=(opposite if name=='reversed' else guide),
                           opposite_guide_side_pass=opposite)
    (HERE/'dip-cue-check.json').write_text(json.dumps(dict(summary=summary,rows=decisions),indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    assess()
