"""Synthesize sibling portraits from two parent images."""

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer.')
    return number


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError('Expected a finite nonnegative number.')
    return number


def save_grid(files, path):
    cell, label = 256, 24
    columns = min(4, len(files))
    rows = (len(files) + columns - 1) // columns
    grid = Image.new('RGB', (cell * columns, (cell + label) * rows), 'white')
    draw = ImageDraw.Draw(grid)
    for index, file in enumerate(files):
        x, y = index % columns * cell, index // columns * (cell + label)
        with Image.open(file) as portrait:
            grid.paste(portrait.resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 8, y + cell + 4), file.stem, fill='black')
    grid.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--father', required=True, type=Path, help='Father portrait')
    parser.add_argument('--mother', required=True, type=Path, help='Mother portrait')
    parser.add_argument('--output_dir', type=Path, default=Path('outputs'), help='Output directory')
    parser.add_argument('--checkpoint', type=Path, help='Local weights; otherwise download the pretrained release')
    parser.add_argument('--local-files-only', action='store_true', help='Use cached model files without network access')
    parser.add_argument('--gender', choices=('male', 'female', 'both'), default='both', help='Portrait prompts')
    parser.add_argument('--ages', nargs='+', type=positive_int, default=[3, 10, 18, 28], help='Ages to cycle through')
    parser.add_argument('--prompt', help='Text prompt to use for all portraits instead of age and gender prompts')
    parser.add_argument('--num_samples', type=positive_int, default=4, help='Total portraits to generate')
    parser.add_argument('--sigma', type=nonnegative, default=0.75, help='Flow noise scale')
    parser.add_argument('--cfg_scale', type=nonnegative, default=0.85, help='Family guidance strength')
    parser.add_argument('--id_scale', type=nonnegative, default=1.2, help='PuLID identity strength')
    parser.add_argument('--sdxl_cfg', type=nonnegative, default=1.0, help='SDXL text guidance strength')
    parser.add_argument('--flow_steps', type=positive_int, default=4, help='Euler steps')
    parser.add_argument('--sdxl_steps', type=positive_int, default=4, help='SDXL denoising steps')
    parser.add_argument('--seed', type=int, default=2026, help='Base seed for flow and rendering')
    parser.add_argument('--save_grid', action='store_true', help='Also save a labeled contact sheet')
    args = parser.parse_args()

    for portrait in (args.father, args.mother):
        if not portrait.expanduser().is_file():
            parser.error(f'No portrait found at {portrait}')

    from kinflow import KinFlowPipeline

    try:
        pipe = KinFlowPipeline(args.checkpoint, local_files_only=args.local_files_only)
        parents = pipe.encode_parents(args.father, args.mother)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f'KinFlow: {exc}\n')

    output = args.output_dir.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    files = []
    for index in range(args.num_samples):
        age = args.ages[index % len(args.ages)]
        gender = ('male', 'female')[index % 2] if args.gender == 'both' else args.gender
        person = ('boy' if gender == 'male' else 'girl') if age < 18 else ('man' if gender == 'male' else 'woman')
        prompt = args.prompt or f'a {age}-year-old {person}, portrait, color, cinematic, soft light, real face'
        flow_seed = (args.seed + 2 * index) % 2**64
        render_seed = (flow_seed + 1) % 2**64
        embedding = pipe.sample(parents, flow_seed=flow_seed, sigma=args.sigma,
                                cfg_scale=args.cfg_scale, flow_steps=args.flow_steps)
        image = pipe.render(embedding, prompt, render_seed=render_seed, id_scale=args.id_scale,
                            sdxl_cfg=args.sdxl_cfg, sdxl_steps=args.sdxl_steps)
        label = 'portrait' if args.prompt else f'{gender}-age{age}'
        path = output / f'{index + 1:02d}-{label}.png'
        image.save(path)
        files.append(path)
        print(f'Saved {path}', flush=True)
    if args.save_grid:
        save_grid(files, output / 'grid.png')
        print(f'Saved {output / "grid.png"}')


if __name__ == '__main__':
    main()
