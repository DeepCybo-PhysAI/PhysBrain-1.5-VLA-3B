"""Official RoboDojo LeRobot v2.1 and HDF5 episode readers."""

from bisect import bisect_right
from collections import OrderedDict
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from torch.utils.data import Dataset

from physbrain_vla.preprocessing import decode_jpeg
from training.augmentation import SharedAugmentation


class RoboDojoDataset(Dataset):
    """Return episode-local histories, four images, and absolute action chunks.

    Image order is initial head, current head, current left wrist, current right
    wrist. The optional legacy flag uses frame t+1 for current images while
    keeping state and action at t. It consequently omits the final step.
    """

    CAMERA_KEYS = ('observation.images.cam_high',
                   'observation.images.cam_left_wrist',
                   'observation.images.cam_right_wrist')

    def __init__(self, root, bundle_dir, legacy_robodojo_image_alignment=False,
                 augmentation=None, episode_indices=None, seed=0):
        self.root = Path(root)
        self.bundle_dir = Path(bundle_dir)
        self.contract = json.loads((self.bundle_dir / 'inference_contract.json').read_text())
        self.stats = json.loads((self.bundle_dir / 'normalization.json').read_text())
        self.legacy_robodojo_image_alignment = bool(legacy_robodojo_image_alignment)
        self.augmentation = SharedAugmentation(**augmentation) if isinstance(augmentation, dict) else augmentation
        self.seed = int(seed)
        self.epoch = 0
        self.history_length = int(self.contract.get('history_frames', 250) +
                                  self.contract.get('current_state_frames', 1))
        model_config_path = self.bundle_dir / 'model_config.json'
        model_config = json.loads(model_config_path.read_text()) if model_config_path.exists() else {}
        self.action_horizon = int(self.contract.get('action_horizon', model_config.get('action_horizon', 32)))
        self.state_mean = np.asarray(self.stats['state']['mean'], dtype=np.float32)
        self.state_std = np.asarray(self.stats['state']['std'], dtype=np.float32)
        self.action_mean = np.asarray(self.stats['action']['mean'], dtype=np.float32)
        self.action_std = np.asarray(self.stats['action']['std'], dtype=np.float32)

        self.episodes = self._index_episodes(episode_indices)
        self.offsets = [0]
        for episode in self.episodes:
            self.offsets.append(self.offsets[-1] + max(0, episode['length'] - int(self.legacy_robodojo_image_alignment)))
        self._episode_cache = OrderedDict()
        self._initial_head_cache = OrderedDict()

    def _index_episodes(self, episode_indices):
        self.info = json.loads((self.root / 'meta/info.json').read_text())
        with (self.root / 'meta/tasks.jsonl').open() as stream:
            self.tasks = {row['task_index']: row['task'] for row in map(json.loads, stream)}
        with (self.root / 'meta/episodes.jsonl').open() as stream:
            all_episodes = {row['episode_index']: row for row in map(json.loads, stream)}
        selected = sorted(all_episodes) if episode_indices is None else list(episode_indices)
        return [all_episodes[i] for i in selected]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.offsets[-1]

    def _episode_path(self, episode_index):
        return self.root / self.info['data_path'].format(
            episode_chunk=episode_index // self.info['chunks_size'], episode_index=episode_index)

    def _video_path(self, episode_index, camera_key):
        return self.root / self.info['video_path'].format(
            episode_chunk=episode_index // self.info['chunks_size'],
            episode_index=episode_index, video_key=camera_key)

    def _episode_arrays(self, episode_index):
        if episode_index in self._episode_cache:
            self._episode_cache.move_to_end(episode_index)
            return self._episode_cache[episode_index]
        table = pq.read_table(self._episode_path(episode_index),
                              columns=['observation.state', 'action', 'task_index'])
        state = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
        action = np.asarray(table['action'].to_pylist(), dtype=np.float32)
        task_index = int(table['task_index'][0].as_py())
        result = (state, action, task_index)
        self._episode_cache[episode_index] = result
        if len(self._episode_cache) > 8:
            self._episode_cache.popitem(last=False)
        return result

    def _frame(self, episode_index, camera_key, frame_index):
        path = self._video_path(episode_index, camera_key)
        fps = float(self.info['fps'])
        target_time = frame_index / fps
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            container.seek(int(target_time / stream.time_base), stream=stream, backward=True)
            for frame in container.decode(stream):
                if frame.time is not None and abs(frame.time - target_time) < 0.5 / fps:
                    return Image.fromarray(frame.to_ndarray(format='rgb24'))
                if frame.time is not None and frame.time > target_time + 0.5 / fps:
                    break
        raise IndexError(f'Video frame {frame_index} unavailable: {path}')

    def _initial_head(self, episode_index):
        if episode_index in self._initial_head_cache:
            self._initial_head_cache.move_to_end(episode_index)
            return self._initial_head_cache[episode_index]
        image = self._frame(episode_index, self.CAMERA_KEYS[0], int(self.legacy_robodojo_image_alignment))
        self._initial_head_cache[episode_index] = image
        if len(self._initial_head_cache) > 16:
            self._initial_head_cache.popitem(last=False)
        return image

    def _read_step(self, episode, image_step):
        episode_index = episode['episode_index']
        states, actions, task_index = self._episode_arrays(episode_index)
        images = [self._initial_head(episode_index)]
        images.extend(self._frame(episode_index, camera, image_step) for camera in self.CAMERA_KEYS)
        return states, actions, self.tasks[task_index], images

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        episode_position = bisect_right(self.offsets, index) - 1
        episode = self.episodes[episode_position]
        step = index - self.offsets[episode_position]
        image_step = step + int(self.legacy_robodojo_image_alignment)
        states, actions, language, images = self._read_step(episode, image_step)
        sizes = (self.contract['image_size_wh'], self.contract['current_head_size_wh'],
                 self.contract['image_size_wh'], self.contract['image_size_wh'])
        images = [image.resize(tuple(size)) for image, size in zip(images, sizes)]
        if self.augmentation is not None:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            images = self.augmentation(images, rng)

        history_start = max(0, step + 1 - self.history_length)
        history = states[history_start:step + 1]
        valid_history = len(history)
        history = np.concatenate((np.repeat(history[:1], self.history_length - valid_history, axis=0),
                                  history), axis=0)
        history_mask = np.arange(self.history_length) >= self.history_length - valid_history
        history_state = np.divide(history - self.state_mean, self.state_std,
                                  out=np.zeros_like(history), where=self.state_std != 0)
        history_state = np.where(self.state_std == 0, history, history_state)
        history_state = np.clip(history_state, -5, 5).astype(np.float32)

        effective_end = len(actions) - int(self.legacy_robodojo_image_alignment)
        chunk = actions[step:min(step + self.action_horizon, effective_end)]
        valid_actions = len(chunk)
        chunk = np.concatenate((chunk, np.repeat(chunk[-1:], self.action_horizon - valid_actions, axis=0)))
        normalized_action = np.divide(chunk - self.action_mean, self.action_std,
                                      out=np.zeros_like(chunk), where=self.action_std != 0)
        action_mask = np.arange(self.action_horizon) < valid_actions
        return dict(image=images, lang=language, history_state=history_state,
                    history_mask=history_mask, action=normalized_action.astype(np.float32),
                    action_mask=action_mask)


class RoboDojoHDF5Dataset(RoboDojoDataset):
    """Read the public ARX X5 split directly from data/RoboDojo."""

    # Keep the published split explicit even when the root contains other tasks.
    TASKS = (
        'arrange_largest_number', 'build_tower', 'classify_objects', 'cover_blocks',
        'deposit_coin', 'dlc', 'fasten_screws', 'fill_egg_holder', 'fill_pen_holder',
        'fold_clothes', 'hang_mugs', 'imitate_sorting_sequence', 'insert_key',
        'insert_tubes', 'make_kong', 'make_toast', 'match_and_pick_from_conveyor',
        'organize_table', 'pack_objects_into_box', 'play_Xylophone', 'play_stacking_toy',
        'play_tic_tac_toe', 'plug_in_charger', 'pour_balls_into_vase', 'pour_liquid_into_cup',
        'press_by_number', 'push_T', 'put_bottles_into_dustbin', 'sort_nesting_dolls_by_size',
        'stack_blocks', 'stack_bowls', 'store_laptop_and_headphones', 'swap_T',
        'swap_blocks', 'sweep_blocks',
    )
    CAMERA_KEYS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')

    def _index_episodes(self, episode_indices):
        import h5py

        paths = [path for task in self.TASKS
                 for path in sorted((self.root / task / 'arx_x5/data').glob('episode_*.hdf5'))]
        if not paths:
            raise FileNotFoundError(f'No RoboDojo ARX X5 episodes under {self.root}')
        selected = range(len(paths)) if episode_indices is None else episode_indices
        episodes = []
        for i in selected:
            with h5py.File(paths[i], 'r') as f:
                length = len(f['action/left_arm_joint_states'])
            episodes.append(dict(episode_index=i, path=paths[i], length=length))
        return episodes

    @staticmethod
    def _joints(group):
        fields = [group[f'{side}_{part}_joint_states'][:]
                  for side in ('left', 'right') for part in ('arm', 'ee')]
        return np.concatenate(fields, axis=1).astype(np.float32)

    def _read_step(self, episode, image_step):
        import h5py

        with h5py.File(episode['path'], 'r') as f:
            states = self._joints(f['state'])
            actions = self._joints(f['action'])
            language = f['instruction'].asstr()[()]
            cameras = [f[f'vision/{key}/colors'] for key in self.CAMERA_KEYS]
            images = [Image.fromarray(decode_jpeg(camera[image_step])) for camera in cameras]
            first = int(self.legacy_robodojo_image_alignment)
            initial = images[0] if image_step == first else Image.fromarray(decode_jpeg(cameras[0][first]))
        return states, actions, language, [initial, *images]
