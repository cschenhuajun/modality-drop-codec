import argparse
from pathlib import Path
import shutil
import sys

from . import codec, carrier

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(allow_abbrev=False,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    commands = p.add_subparsers(dest='command', required=True)
    def command(name):
        return commands.add_parser(name, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    rgb = command('carrier-encode')
    rgb.add_argument('--rgb', required=True, help='Input RGB frame directory')
    rgb.add_argument('--output', required=True, help='Output directory')
    rgb.add_argument('--ffmpeg', default=shutil.which('ffmpeg'), help='FFmpeg executable from PATH')
    rgb.add_argument('--crf', type=int, default=22, help='RGB carrier quality')
    rgb.add_argument('--size', type=int, nargs=2, default=[160, 120], help='Carrier width and height')

    restore = command('restore')
    restore.add_argument('--bitstream', required=True, help='Input RGB bitstream')
    restore.add_argument('--output', required=True, help='Output directory')
    restore.add_argument('--ffmpeg', default=shutil.which('ffmpeg'), help='FFmpeg executable from PATH')
    restore.add_argument('--ffprobe', default=shutil.which('ffprobe'), help='FFprobe executable from PATH')
    restore.add_argument('--uav-root', default=str(ROOT / 'third_party/Upscale-A-Video'), help='Upscale-A-Video source directory')
    restore.add_argument('--uav-python', default=str(ROOT / '.venv-uav/bin/python'), help='Upscale-A-Video interpreter')
    restore.add_argument('--vda-root', default=str(ROOT / 'third_party/Video-Depth-Anything'), help='Video Depth Anything source directory')
    restore.add_argument('--vda-python', default=sys.executable, help='Video Depth Anything interpreter')
    restore.add_argument('--checkpoint', default=str(ROOT / 'pretrained/video_depth_anything_vitl.pth'), help='Video Depth Anything checkpoint')

    enc = command('encode')
    for name in ('prior', 'depth', 'output'):
        enc.add_argument('--' + name, required=True, help=name.capitalize() + ' path')
    enc.add_argument('--kind', choices=('affine', 'sparse', 'dense'), default='affine', help='Depth stream kind')
    enc.add_argument('--k', type=int, default=4, help='Sparse support size')
    enc.add_argument('--qp', type=int, default=32, help='Dense residual quantization parameter')
    enc.add_argument('--window-size', type=int, default=16, help='Alignment window length')
    enc.add_argument('--lattice-spacing', type=int, default=64, help='Sparse lattice spacing')
    enc.add_argument('--qstep-m', type=float, default=.01, help='Sparse coefficient step in metres')
    enc.add_argument('--coordinate-passes', type=int, default=2, help='Sparse refinement passes')
    enc.add_argument('--vvenc', default=str(ROOT / 'third_party/vvenc/bin/release-static/vvencapp'), help='VVenC executable for dense encoding')

    dec = command('decode')
    for name in ('prior', 'stream', 'output'):
        dec.add_argument('--' + name, required=True, help=name.capitalize() + ' path')
    dec.add_argument('--vvdec', default=str(ROOT / 'third_party/vvdec/bin/release-static/vvdecapp'), help='VVdeC executable for dense decoding')

    args = vars(p.parse_args())
    name = args.pop('command')
    if name in ('carrier-encode', 'restore') and args['ffmpeg'] is None:
        p.error('ffmpeg was not found on PATH; specify its executable with --ffmpeg')
    if name == 'restore' and args['ffprobe'] is None:
        p.error('ffprobe was not found on PATH; specify its executable with --ffprobe')
    {'carrier-encode': carrier.encode_rgb, 'restore': carrier.restore,
     'encode': codec.encode, 'decode': codec.decode}[name](**args)


if __name__ == '__main__':
    main()
