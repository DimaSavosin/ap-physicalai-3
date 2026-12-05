"""Inspect an NPZ demonstration and show frames with all eight actions."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episode', type=Path, default=Path('dataset/demo/episode_0000.npz'))
    parser.add_argument('--output', type=Path, default=Path('episode_frames.png'))
    args = parser.parse_args()
    with np.load(args.episode, allow_pickle=False) as data:
        images = data['obs'].copy()
        actions = data['actions'].copy()
        dones = data['dones'].copy()
        success = int(data['success'])

    if images.ndim != 4 or images.shape[1:] != (84, 84, 3):
        raise ValueError(f'Unexpected image shape: {images.shape}')
    if len(images) == 0 or actions.shape != (len(images), 8) or dones.shape != (len(images),):
        raise ValueError('Episode arrays must contain matching steps and eight actions')
    print('obs.shape:', images.shape)
    print('actions.shape:', actions.shape)
    print('dones.shape:', dones.shape)
    print('success:', success)
    print('Simulated duration:', len(actions) * 0.05, 'seconds')
    steps = sorted(set(min(step, len(images)-1) for step in (0, 10, 20, 30)))
    fig, axes = plt.subplots(1, len(steps), figsize=(3.6 * len(steps), 4.2), squeeze=False)
    for ax, step in zip(axes[0], steps):
        action = actions[step]
        print(f'Step {step}:', np.array2string(action, precision=4, max_line_width=200))
        ax.imshow(images[step], interpolation='nearest')
        ax.set_title(f'Step {step}')
        ax.set_xticks([])
        ax.set_yticks([])
        first = ', '.join(f'{value:.3f}' for value in action[:4])
        second = ', '.join(f'{value:.3f}' for value in action[4:])
        ax.set_xlabel(f'action = [{first},\n{second}]', fontsize=9, labelpad=10)
    fig.suptitle(f'Expert episode: {len(images)} steps, success={success}', fontsize=13)
    fig.text(0.5, 0.04, 'Action: 7 joint commands + 1 gripper command', ha='center', fontsize=10)
    fig.subplots_adjust(left=0.03, right=0.99, bottom=0.24, top=0.84, wspace=0.22)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
