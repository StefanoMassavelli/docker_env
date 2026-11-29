"""Check the mounted toolkit, CUDA, native rendering, and local logging sinks."""
import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import tempfile


# The legacy compatibility pins supplied by Dockerfile, not by the toolkit's
# additional requirements. Keep these checks aligned with that Dockerfile.
BASE_PACKAGES = {
    'numpy': '1.23.5', 'gym': '0.10.8', 'pyglet': '1.3.2', 'six': '1.16.0',
    'numpy-stl': '3.1.1', 'opencv-python-headless': '4.8.1.78',
    'tqdm': '4.66.5', 'protobuf': '3.20.3',
    'torch': '2.7.1+cu128', 'torchvision': '0.22.1+cu128',
}


def pinned_requirements(path, seen=None):
    path = Path(path).resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise RuntimeError('Circular requirements include: ' + str(path))
    seen.add(path)
    result = {}
    for line in path.read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        if line.startswith('-r '):
            result.update(pinned_requirements(path.parent / line[3:].strip(), seen))
            continue
        match = re.fullmatch(r'([A-Za-z0-9_.-]+)==([^\s;]+)', line)
        if not match:
            raise RuntimeError('Expected a pinned package==version requirement: ' + line)
        result[match[1]] = match[2]
    seen.remove(path)
    return result


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-cuda', action='store_true')
    options = parser.parse_args(args)
    project = Path.cwd().resolve()
    if not (project / 'support/__main__.py').is_file():
        raise RuntimeError('Run this check from the mounted toolkit root: /root/marl-copa')
    sys.path.insert(0, str(project))
    from support.common import require, verify_files

    expected = dict(BASE_PACKAGES)
    toolkit_pins = pinned_requirements(project / 'requirements-training.txt')
    for name, version in toolkit_pins.items():
        if name in expected:
            # Standard PEP440 ==2.7.1 accepts the locally tagged 2.7.1+cu128 wheel.
            acceptable = {expected[name]}
            if name in ('torch', 'torchvision'):
                acceptable.add(expected[name].split('+', 1)[0])
            require(version in acceptable,
                    'Toolkit requirements conflict with RTX 50 runtime: {}=={} vs {}. '
                    'Update the toolkit requirements and rebuild.'.format(name, version, expected[name]))
        else:
            expected[name] = version
    versions = {}
    for name, version in expected.items():
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError('Missing dependency: ' + name + '; rebuild the Docker image') from error
        require(versions[name] == version, '{} version mismatch: {} != {}; rebuild the Docker image'.format(name, versions[name], version))

    import numpy as np
    import torch
    import torchvision  # Also check that the compiled torchvision package imports.
    import cv2
    from PIL import Image
    from support.config import DEFAULTS
    from support.logging import ExperimentLogger
    from support.runtime import install_baselines_interface

    torch.set_num_threads(1)
    cuda = torch.cuda.is_available()
    require(not options.require_cuda or cuda, 'CUDA is unavailable. Check the host NVIDIA driver, Container Toolkit, and --gpus all.')
    matrix = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    reference = matrix @ matrix
    require(bool(torch.isfinite(reference).all()), 'CPU tensor calculation failed')
    if cuda:
        require(torch.version.cuda == '12.8', 'PyTorch was not built against CUDA 12.8')
        actual = matrix.cuda() @ matrix.cuda()
        torch.cuda.synchronize()
        require(torch.equal(actual.cpu(), reference), 'CUDA tensor result differs from the CPU reference')

    source = project / 'copa'
    upstream = json.loads((source / 'UPSTREAM.json').read_text())
    verify_files(source, upstream['source_sha256'])
    install_baselines_interface()
    sys.path[:0] = [str(source), str(source / 'multiagent-particle-envs')]
    import multiagent
    require((source / 'multiagent-particle-envs').resolve() in Path(multiagent.__file__).resolve().parents,
            'MPE was imported from outside the mounted toolkit')
    from main import reset_wrapper, step_wrapper
    from environment.env_wrappers import DummyVecEnv
    from environment.mpe84 import make_env
    from environment.mpe84_5 import make_env_5
    from environment.mpe84_6 import make_env_6

    environments = {}
    previous = Path.cwd()
    try:
        # Match the native relative config/test.npy lookups, without changing code.
        os.chdir(source)
        for name, factory in (('training_distribution', make_env), ('five_agents', make_env_5), ('six_agents', make_env_6)):
            np.random.seed(0)
            vector = DummyVecEnv([factory])
            native = vector.envs[0]
            try:
                observation, entities, attributes, mask, full_mask = reset_wrapper(vector)
                require(observation.shape == (1, 6, 14), 'Unexpected observation shape')
                require(attributes.shape[-1] == 4 and entities.shape[-1] == 7, 'Unexpected entity/attribute dimensions')
                stepped = step_wrapper(vector, np.zeros((1, 6), dtype=np.int64))
                require(all(np.isfinite(value).all() for value in stepped), 'Nonfinite environment step')
                frame = native.render(mode='rgb_array')[0]
                require(frame.shape == (700, 700, 3) and frame.dtype == np.uint8, 'Unexpected native RGB frame')
                with tempfile.TemporaryDirectory(prefix='copa-render-check-') as temporary:
                    gif = Path(temporary) / 'frame.gif'
                    Image.fromarray(frame).save(gif, format='GIF', loop=0, duration=100)
                    with Image.open(gif) as image:
                        image.load()
                        require(image.format == 'GIF' and image.size == (700, 700), 'GIF round trip failed')
                environments[name] = dict(step_verified=True, frame_shape=list(frame.shape), gif_verified=True)
            finally:
                for viewer in native.viewers:
                    if viewer is not None:
                        viewer.close()
                vector.close()
    finally:
        os.chdir(previous)
    verify_files(source, upstream['source_sha256'])

    # Exercise the same logging adapter as training. Offline mode sends nothing
    # to W&B; all temporary files are removed after both writers have closed.
    os.environ['WANDB_SILENT'] = 'true'
    os.environ['WANDB_CONSOLE'] = 'off'
    with tempfile.TemporaryDirectory(prefix='copa-logging-check-') as temporary:
        directory = Path(temporary)
        settings = copy.deepcopy(DEFAULTS['logging'])
        settings['backend'] = 'both'
        settings['wandb']['mode'] = 'offline'
        logger = ExperimentLogger(settings, directory, dict(condition='copa', seed=0),
                                  'environment-check', 'environment-check')
        try:
            logger.add_scalar('reward', 1.25, 1)
        finally:
            logger.close()
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        events = EventAccumulator(str(directory / 'tensorboard'))
        events.Reload()
        values = events.Scalars('reward')
        require(len(values) == 1 and values[0].step == 1 and values[0].value == 1.25, 'TensorBoard scalar round trip failed')
        require(any(p.stat().st_size > 0 for p in (directory / 'wandb').rglob('*.wandb')), 'W&B offline record missing')

    print(json.dumps(dict(status='passed', python=sys.version.split()[0], packages=versions,
        cuda_available=cuda, gpu=torch.cuda.get_device_name(0) if cuda else None,
        pytorch_cuda_version=torch.version.cuda,
        gpu_compute_capability=torch.cuda.get_device_capability(0) if cuda else None,
        tensor_calculations_verified=True, upstream_source_verified=True,
        environments=environments, tensorboard_verified=True, wandb_offline_verified=True), indent=2))
    print('Smoke test passed. No training was started; W&B used offline mode.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
