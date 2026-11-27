"""Generate seeded ten-second native BVH and float32 world joints with sprong_export."""
import argparse
from pathlib import Path
import subprocess

PROMPTS = {
    'stand':'Stand still with your arms down.',
    'raise-left':'Stand in place. Raise your left hand above your head, then lower it.',
    'raise-right':'Stand in place. Raise your right hand above your head, then lower it.',
    'open-arms':'Stand in place. Open both arms to the sides, then return them to your sides.',
    'right-wave':'Stand in place and wave your right hand twice.',
}


def generate(checkout, out, actions):
    for action in actions:
        folder = out/action
        folder.mkdir(parents=True,exist_ok=True)
        for seed in range(101,109):
            with (folder/f'{seed}.f32').open('wb') as joints,(folder/f'{seed}.joints').open('w') as names:
                subprocess.run([checkout/'sprong_export',checkout/'SprongMotion-14M-v1.0-Q8_0.gguf',
                                PROMPTS[action],str(seed),folder/f'{seed}.bvh'],
                               stdout=joints,stderr=names,check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('actions',nargs='+',choices=PROMPTS)
    args=parser.parse_args()
    generate(args.checkout.resolve(),args.out.resolve(),args.actions)
