"""Command-line model download, inference and official RoboDojo evaluation."""
import argparse
from pathlib import Path
import subprocess
import shutil
DEFAULT_MODEL_ID = "DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo"

def resolve_model_dir(*args, **kwargs):
    from physbrain_vla.model import resolve_model_dir as resolve
    return resolve(*args, **kwargs)


def add_model_args(parser):
    parser.add_argument('--model', default=DEFAULT_MODEL_ID, help=f'Local model bundle directory or Hugging Face repo ID (default: {DEFAULT_MODEL_ID})')
    parser.add_argument('--revision', help='Hugging Face revision; use a commit for reproducible downloads')
    parser.add_argument('--cache-dir', help='Hugging Face download cache directory')
    parser.add_argument('--local-files-only', action='store_true', help='Use only locally available model assets')


def install_adapter(root):
    source = Path(__file__).parent / 'evaluation' / 'RoboDojo'
    target = root / 'XPolicyLab' / 'policy' / 'PhysBrainVLA'
    files = ['__init__.py', 'model.py', 'history.py', 'deploy.py', 'deploy.yml',
             'eval.sh', 'setup_eval_policy_server.sh', 'setup_eval_env_client.sh']
    if target.exists():
        if not all((target / f).is_file() and (target / f).read_bytes() == (source / f).read_bytes() for f in files):
            raise FileExistsError(f'Existing adapter differs; preserve or move it before installation: {target}')
        return target
    if not (root / 'XPolicyLab' / 'model_template.py').is_file():
        raise FileNotFoundError(f'Install official XPolicyLab inside {root} before evaluation')
    target.mkdir()
    for name in files:
        shutil.copy2(source / name, target / name)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    download = commands.add_parser('download', help='Download an HF bundle or resolve a local directory')
    add_model_args(download)
    infer = commands.add_parser('infer', help='Predict actions from an observation NPZ file')
    add_model_args(infer)
    infer.add_argument('--input', required=True, help='NPZ: initial_head, current_head, left_wrist, right_wrist (RGB uint8), history_state (251,14), history_mask (251,), instruction (string)')
    infer.add_argument('--output', required=True, help='Output NPY array of absolute actions')
    infer.add_argument('--device', default='cuda')
    infer.add_argument('--noise-seed', type=int, default=0, help='Gaussian noise seed for this standalone invocation')
    smoke = commands.add_parser('smoke', help='Load a bundle and predict once on synthetic inputs; not a task-success evaluation')
    add_model_args(smoke)
    smoke.add_argument('--device', default='cuda')
    smoke.add_argument('--noise-seed', type=int, default=0)
    evaluate = commands.add_parser('eval-robodojo', help='Install the packaged adapter and run the official RoboDojo evaluator')
    add_model_args(evaluate)
    evaluate.add_argument('--robodojo-root', required=True, help='Official RoboDojo checkout with XPolicyLab installed')
    evaluate.add_argument('--task', required=True)
    evaluate.add_argument('--seed', type=int, default=0)
    evaluate.add_argument('--policy-env', required=True, help='Conda environment with this model package installed')
    evaluate.add_argument('--eval-env', default='RoboDojo', help='Official simulator conda environment')
    evaluate.add_argument('--policy-gpu', default='0')
    evaluate.add_argument('--env-gpu', default='0')
    evaluate.add_argument('--eval-num', default='native', help='native keeps official per-task evaluation counts')
    evaluate.add_argument('--dry-run', action='store_true', help='Install/reuse adapter and print the official launch command without simulation')
    args = parser.parse_args(argv)
    bundle = resolve_model_dir(args.model, args.revision, args.cache_dir, args.local_files_only)
    if args.command == 'download':
        print(bundle)
        return
    if args.command == 'eval-robodojo':
        root = Path(args.robodojo_root).expanduser().resolve()
        adapter = install_adapter(root)
        cmd = ['bash', str(root / 'scripts' / 'robodojo.sh'), 'eval',
               '--policy-dir', str(adapter), '--task', args.task, '--ckpt', str(bundle),
               '--action-type', 'joint', '--env-cfg', 'arx_x5', '--seed', str(args.seed),
               '--policy-env', args.policy_env, '--eval-env', args.eval_env,
               '--policy-gpu', args.policy_gpu, '--env-gpu', args.env_gpu,
               '--eval-num', args.eval_num]
        if args.dry_run:
            cmd.append('--dry-run')
        subprocess.run(cmd, cwd=root, check=True)
        return
    import numpy as np
    import torch
    from physbrain_vla.predictor import Predictor
    if args.command == 'infer':
        with np.load(args.input, allow_pickle=False) as data:
            images = [data[k].copy() for k in ('initial_head', 'current_head', 'left_wrist', 'right_wrist')]
            history = data['history_state'].copy()
            mask = data['history_mask'].copy()
            instruction = str(data['instruction'].item())
        if len(images) != 4 or any(x.dtype != np.uint8 or x.ndim != 3 or x.shape[-1] != 3 for x in images):
            raise ValueError('Images must be RGB uint8 arrays')
        if history.shape != (251, 14) or mask.shape != (251,) or mask.dtype != np.bool_:
            raise ValueError('Expected history_state (251,14) and boolean history_mask (251,)')
    else:
        images = [np.zeros((480,640,3),dtype=np.uint8) for _ in range(4)]
        history = np.zeros((251,14),dtype=np.float32)
        mask = np.arange(251) == 250
        instruction = 'Stack the bowls.'
    predictor = Predictor(bundle, device=args.device)
    # Set noise seed after construction so initialization does not affect it.
    torch.manual_seed(args.noise_seed)
    action = predictor.predict(images, instruction, history, mask, 'cli', 'episode-0')
    if not np.isfinite(action).all():
        raise ValueError('Nonfinite predicted actions')
    if args.command == 'infer':
        np.save(args.output, action)
        print(f'Saved actions {action.shape} to {args.output}')
    else:
        print(f'PASS: synthetic-input inference produced finite actions {action.shape}; not a benchmark score')


if __name__ == '__main__':
    main()
