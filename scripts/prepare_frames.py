"""Decode the clip once and save every frame at 640x640 for the timing runs.

Usage:
    python3 scripts/prepare_frames.py --video data/clip.mp4 --output assets/frames_640.npy
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.frames import frames_are_valid, save_frames


def parse_args():
    p = argparse.ArgumentParser(description='Save the clip as prepared frames')
    p.add_argument('--video', required=True)
    p.add_argument('--output', required=True, help='The .npy file to write')
    p.add_argument('--expect', type=int, help='Stop if the clip does not have this many frames')
    p.add_argument('--limit', type=int, help='Save only the first frames, for a rehearsal')
    return p.parse_args()


def main():
    args = parse_args()
    if frames_are_valid(args.output):
        print(f'{args.output} is already complete.')
        return
    details = save_frames(args.video, args.output, limit=args.limit)
    print(f'Saved {details["count"]} frames to {args.output}')
    if args.expect and details['count'] != args.expect:
        sys.exit(f'Expected {args.expect} frames. Is this the right clip?')


if __name__ == '__main__':
    main()
