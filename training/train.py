"""Fine-tune PhysBrain VLA on the official RoboDojo dataset.

Install: pip install -e ".[training]"
Run: accelerate launch --config_file training/accelerate.yaml -m training.train --data-root DATA
Single GPU: python -m training.train --data-root DATA
Resume: add --resume OUTPUT/checkpoints/step_N
"""
import argparse
import itertools
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, GradientAccumulationPlugin, set_seed
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler
from transformers import get_scheduler

from physbrain_vla.model import DEFAULT_MODEL_ID, DEFAULT_WEIGHTS, PhysBrainVLA, resolve_model_dir
from training.dataset import RoboDojoDataset, RoboDojoHDF5Dataset


def resolve_initialization(options):
    if 'initialization' in options:
        if options['initialization'] != 'pretrained' or 'vlm_init' in options or 'dit_init' in options:
            raise ValueError('Remove model.initialization and base_vlm and use vlm_init and dit_init')

    paths = []
    for name in ('vlm_init', 'dit_init'):
        source = options.get(name)
        path = Path(source).expanduser().resolve() if source is not None else None
        if path is not None and not path.is_file():
            raise FileNotFoundError(f'Invalid model.{name} checkpoint: {path}')
        paths.append(path)

    files = [DEFAULT_WEIGHTS] if None in paths else []
    assets = resolve_model_dir(options['bundle'], weight_files=files)
    default = assets / DEFAULT_WEIGHTS
    if files and not default.is_file():
        # Local bundles from inference may contain only model.pt.
        from huggingface_hub import hf_hub_download
        default = Path(hf_hub_download(DEFAULT_MODEL_ID, DEFAULT_WEIGHTS))
    return assets, paths[0] or default, paths[1] or default


def initialize_model(model, vlm_path, dit_path):
    def read(path):
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)

    if vlm_path == dit_path:
        model.load_state_dict(read(vlm_path), strict=True)
        return

    for path, prefix, module in (
        (vlm_path, 'qwen_vl_interface.model.', model.qwen_vl_interface.model),
        (dit_path, 'action_model.', model.action_model),
    ):
        weights = read(path)
        component = {key.removeprefix(prefix): value for key, value in weights.items()
                     if key.startswith(prefix)}
        # Standalone module state dicts already have local parameter names.
        module.load_state_dict(component or weights, strict=True)


class ResumeBatchSampler(BatchSampler):
    start_batch = 0

    def __iter__(self):
        return itertools.islice(super().__iter__(), self.start_batch, None)


def collate(examples):
    return examples


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def build_optimizer(model, options):
    rates = options['learning_rate']
    decay = options['weight_decay']
    adam_options = dict(betas=tuple(options['betas']), eps=options['eps'])
    # Older training states have a single parameter group in model order.
    if not isinstance(rates, dict):
        return torch.optim.AdamW(model.parameters(), lr=rates, weight_decay=decay, **adam_options)

    groups = {name: [] for name in ('action', 'vlm', 'vit')}
    for name, parameter in model.named_parameters():
        if name.startswith('qwen_vl_interface.model.model.visual.'):
            groups['vit'].append(parameter)
        elif name.startswith('qwen_vl_interface.'):
            groups['vlm'].append(parameter)
        else:
            groups['action'].append(parameter)
    return torch.optim.AdamW([
        dict(name=name, params=params, lr=rates[name], weight_decay=decay[name])
        for name, params in groups.items()
    ], **adam_options)


def copy_assets(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('model_config.json', 'normalization.json', 'inference_contract.json'):
        shutil.copy2(source / name, destination / name)
    target = destination / 'processor'
    target.mkdir(exist_ok=True)
    for path in (source / 'processor').iterdir():
        if path.is_file() and not path.name.startswith('.'):
            shutil.copy2(path, target / path.name)


def export_model(accelerator, model, assets, destination):
    state = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        copy_assets(assets, destination)
        # A bundle is independent of optimizer/trainer state and has no run metadata.
        torch.save(state, destination / 'model.pt')
    accelerator.wait_for_everyone()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')))
    parser.add_argument('--data-root', help='Official LeRobot v2.1 root or HDF5 data/RoboDojo directory')
    parser.add_argument('--data-format', choices=('lerobot', 'hdf5'))
    parser.add_argument('--legacy-robodojo-image-alignment', action=argparse.BooleanOptionalAction,
                        help='Use image t+1 with state and action t for legacy recordings')
    parser.add_argument('--model', help='Local model bundle or Hugging Face ID')
    parser.add_argument('--vlm-init', help='Local VLM or full VLA checkpoint (.pt)')
    parser.add_argument('--dit-init', help='Local action head or full VLA checkpoint (.pt)')
    parser.add_argument('--output-dir')
    parser.add_argument('--resume', help='Full training-state checkpoint directory')
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.data_root:
        cfg['dataset']['root'] = args.data_root
    if args.data_format:
        cfg['dataset']['format'] = args.data_format
    if args.legacy_robodojo_image_alignment is not None:
        cfg['dataset']['legacy_robodojo_image_alignment'] = args.legacy_robodojo_image_alignment
    data_format = cfg['dataset'].get('format', 'lerobot')
    readers = {'lerobot': RoboDojoDataset, 'hdf5': RoboDojoHDF5Dataset}
    if data_format not in readers:
        parser.error('dataset.format must be lerobot or hdf5')
    if args.model:
        cfg['model']['bundle'] = args.model
    if args.vlm_init is not None:
        cfg['model']['vlm_init'] = args.vlm_init
    if args.dit_init is not None:
        cfg['model']['dit_init'] = args.dit_init
    if args.output_dir:
        cfg['output_dir'] = args.output_dir
    if not cfg['dataset']['root']:
        parser.error('Set dataset.root or --data-root to the official dataset directory')
    options = cfg['training']
    accelerator = Accelerator(
        mixed_precision=options['mixed_precision'],
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=options['gradient_accumulation_steps'], sync_with_dataloader=False),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    set_seed(cfg['seed'])
    resume = Path(args.resume).resolve() if args.resume else None
    # Resume carries its own model assets and config; never silently switch normalization.
    if resume:
        saved = yaml.safe_load((resume / 'training_config.yaml').read_text())
        for name in ('model', 'dataset', 'augmentation', 'training', 'seed'):
            if cfg[name] != saved[name]:
                raise ValueError(f'Resume configuration differs in {name}; use the saved training_config.yaml')
        assets = resume / 'bundle'
    else:
        assets, vlm_path, dit_path = resolve_initialization(cfg['model'])
        accelerator.print(f'Initializing VLM={vlm_path} DiT={dit_path}')
    output = Path(cfg['output_dir']).expanduser().resolve()
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'training_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    accelerator.wait_for_everyone()
    model = PhysBrainVLA(assets).float()  # FP32 parameters; BF16 is compute-only.
    if not resume:
        initialize_model(model, vlm_path, dit_path)
    model.train()
    model.gradient_checkpointing = options['gradient_checkpointing']
    model.action_model.model.gradient_checkpointing = options['gradient_checkpointing']
    dataset = readers[data_format](
        root=cfg['dataset']['root'], bundle_dir=assets,
        legacy_robodojo_image_alignment=cfg['dataset']['legacy_robodojo_image_alignment'],
        augmentation=cfg['augmentation'], seed=cfg['seed'],
        episode_indices=cfg['dataset'].get('episode_indices'))
    accelerator.print(f'Data format={data_format} episodes={len(dataset.episodes)} '
                      f'frames={len(dataset)} image_offset={int(dataset.legacy_robodojo_image_alignment)}')
    sampler = DistributedSampler(dataset, num_replicas=accelerator.num_processes,
                                 rank=accelerator.process_index, seed=cfg['seed'], shuffle=True)
    batch_sampler = ResumeBatchSampler(sampler, options['batch_size'], drop_last=True)
    if len(batch_sampler) == 0:
        raise ValueError('Dataset is smaller than one per-rank batch')
    loader = DataLoader(dataset, batch_sampler=batch_sampler,
                        num_workers=options['num_workers'], collate_fn=collate,
                        worker_init_fn=seed_worker, persistent_workers=False,
                        generator=torch.Generator().manual_seed(cfg['seed']))
    optimizer = build_optimizer(model, options)
    scheduler = get_scheduler(options['scheduler'], optimizer=optimizer,
                              num_warmup_steps=options['warmup_steps'],
                              num_training_steps=options['max_steps'],
                              scheduler_specific_kwargs=options.get('scheduler_kwargs'))
    repeats = options.get('repeated_diffusion_steps', 1)
    global_batch = options['batch_size'] * accelerator.num_processes * options['gradient_accumulation_steps']
    accelerator.print(f'global_batch={global_batch} flow_samples_per_chunk={repeats}')
    model, optimizer = accelerator.prepare(model, optimizer)
    accelerator.register_for_checkpointing(scheduler)
    step = epoch = next_batch = 0
    if resume:
        accelerator.load_state(str(resume / 'state'))
        progress = json.loads((resume / 'progress.json').read_text())
        if progress['world_size'] != accelerator.num_processes:
            raise ValueError('Full-state resume requires the same world size')
        step, epoch, next_batch = (progress[k] for k in ('step', 'epoch', 'next_batch'))
        accelerator.print(f'Resumed optimizer, scheduler, RNG and model at step {step}')
    optimizer.zero_grad(set_to_none=True)

    def save_checkpoint():
        path = output / 'checkpoints' / f'step_{step:08d}'
        accelerator.save_state(str(path / 'state'), safe_serialization=False)
        export_model(accelerator, model, assets, path / 'bundle')
        if accelerator.is_main_process:
            (path / 'training_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
            (path / 'progress.json').write_text(json.dumps(dict(
                step=step, epoch=epoch, next_batch=next_batch,
                world_size=accelerator.num_processes), indent=2))
        accelerator.wait_for_everyone()

    last_saved = step if resume else -1
    while step < options['max_steps']:
        sampler.set_epoch(epoch)
        dataset.set_epoch(epoch)
        batch_sampler.start_batch = next_batch
        for batch in loader:
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    loss = model(batch, repeated_diffusion_steps=repeats)['action_loss']
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), options['max_grad_norm'])
                optimizer.step()
                if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            next_batch += 1
            if not accelerator.sync_gradients:
                continue
            step += 1
            if step % options['log_every'] == 0:
                mean_loss = accelerator.reduce(loss.detach(), reduction='mean').item()
                rates = ' '.join(f'{group.get("name", "lr")}={group["lr"]:.7g}'
                                 for group in optimizer.param_groups)
                accelerator.print(f'step={step} loss={mean_loss:.7g} {rates} grad_norm={float(grad_norm):.7g}')
            if step % options['save_every'] == 0:
                save_checkpoint()
                last_saved = step
            if step >= options['max_steps']:
                break
        else:
            epoch += 1
            next_batch = 0
    if last_saved != step:
        save_checkpoint()
    export_model(accelerator, model, assets, output / 'model')
    accelerator.print(f'Training complete: {output / "model"}')
    accelerator.end_training()


if __name__ == '__main__':
    main()
