"""Wrapper contracts without installing Docker or changing host containers."""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ('requirements-training.txt', 'requirements-logging.txt',
    'configs/smoke.yaml', 'configs/experiment.yaml', 'scripts/train.sh',
    'scripts/evaluate.sh', 'scripts/plot.sh', 'support/__main__.py',
    'copa/main.py', 'copa/UPSTREAM.json', 'copa/test.npy',
    'copa/multiagent-particle-envs/multiagent/core.py')

FAKE_DOCKER = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys
args = sys.argv[1:]
state = json.loads(Path(os.environ['DOCKER_TEST_STATE']).read_text())
record = {'args': args}
if args and args[0] == 'exec' and '-i' in args:
    data = sys.stdin.read()
    record['checker_received'] = 'def main(' in data and 'BASE_PACKAGES' in data
with Path(os.environ['DOCKER_TEST_LOG']).open('a') as stream:
    stream.write(json.dumps(record) + '\n')
if args[0] == 'info':
    raise SystemExit(0 if state.get('daemon', True) else 1)
if args[:2] == ['image', 'inspect']:
    if not state.get('image', True):
        raise SystemExit(1)
    if '--format' in args:
        print(state.get('image_id', 'sha256:new'))
    raise SystemExit(0)
if args[:2] == ['container', 'inspect']:
    if not state.get('container', False):
        raise SystemExit(1)
    if '--format' in args:
        template = args[args.index('--format') + 1]
        if '.Mounts' in template:
            print(state['mount'])
        elif '.Config.WorkingDir' in template:
            print(state.get('workdir', '/root/marl-copa'))
        elif '.State.Running' in template:
            print('true' if state.get('running', True) else 'false')
        elif '.Image' in template:
            print(state.get('container_image_id', 'sha256:new'))
        else:
            raise SystemExit('Unexpected inspect template')
    raise SystemExit(0)
if args[0] in ('build', 'run', 'exec', 'start'):
    raise SystemExit(0)
raise SystemExit('Unexpected Docker command: ' + repr(args))
'''


class DockerWrapperTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='copa docker wrapper ')
        self.addCleanup(self.temporary.cleanup)
        self.outer = Path(self.temporary.name) / 'outer project'
        shutil.copytree(ROOT, self.outer / 'docker', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copyfile(ROOT.parent / '.dockerignore', self.outer / '.dockerignore')
        self.code = self.outer / 'src/marl-copa'
        self.binary = Path(self.temporary.name) / 'bin'
        self.binary.mkdir()
        fake = self.binary / 'docker'
        fake.write_text(FAKE_DOCKER)
        fake.chmod(0o755)
        self.log = Path(self.temporary.name) / 'docker.jsonl'
        self.state_path = Path(self.temporary.name) / 'state.json'
        self.state = dict(mount=str(self.code))
        self.environment = dict(os.environ, PATH=str(self.binary) + os.pathsep + os.environ['PATH'],
            DOCKER_TEST_STATE=str(self.state_path), DOCKER_TEST_LOG=str(self.log),
            DISPLAY=':999', XAUTHORITY='/this/must/not/be/mounted')

    def place_code(self):
        for name in REQUIRED:
            path = self.code / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('')

    def run_script(self, name):
        self.state_path.write_text(json.dumps(self.state))
        return subprocess.run(['bash', str(self.outer / 'docker' / name)],
            cwd=self.temporary.name, env=self.environment, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def records(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_scripts_have_valid_bash_syntax(self):
        for script in ROOT.glob('*.sh'):
            result = subprocess.run(['bash', '-n', str(script)], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_and_upstream_only_code_are_rejected_without_downloads(self):
        for script in ('build.sh', 'run.sh', 'start.sh', 'smoke_test.sh'):
            result = self.run_script(script)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('complete toolkit checkout', result.stdout)
        self.assertFalse(self.code.exists())
        self.code.mkdir(parents=True)
        (self.code / 'main.py').write_text('# Old upstream layout')
        self.assertNotEqual(self.run_script('build.sh').returncode, 0)
        self.assertEqual(self.records(), [])
        self.assertFalse((self.outer / 'docker/upstream_commit.txt').exists())

    def test_build_resolves_its_own_location_and_only_builds_the_local_context(self):
        self.place_code()
        result = self.run_script('build.sh')
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.records()[-1]['args'], ['build', '-f', str(self.outer / 'docker/Dockerfile'),
            '-t', 'copa_lab_rtx50:cu128', str(self.outer)])

    def test_build_requires_the_ignore_file_and_daemon(self):
        self.place_code()
        (self.outer / '.dockerignore').unlink()
        self.assertIn('Missing .dockerignore', self.run_script('build.sh').stdout)
        self.assertEqual(self.records(), [])
        shutil.copyfile(ROOT.parent / '.dockerignore', self.outer / '.dockerignore')
        self.state['daemon'] = False
        result = self.run_script('build.sh')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Docker daemon', result.stdout)

    def test_run_mounts_toolkit_with_gpu_host_network_and_no_host_display(self):
        self.place_code()
        result = self.run_script('run.sh')
        self.assertEqual(result.returncode, 0, result.stdout)
        args = self.records()[-1]['args']
        self.assertEqual(args[0], 'run')
        self.assertEqual(args[args.index('--mount') + 1], 'type=bind,src={},dst=/root/marl-copa'.format(self.code))
        self.assertEqual(args[args.index('--gpus') + 1], 'all')
        self.assertEqual(args[args.index('--network') + 1], 'host')
        self.assertIn('--shm-size=2g', args)
        self.assertEqual(args[-2:], ['copa_lab_rtx50:cu128', 'bash'])
        self.assertFalse(any('DISPLAY' in value or 'Xauthority' in value for value in args))

    def test_run_refuses_missing_images_and_existing_containers(self):
        self.place_code()
        for state, message in ((dict(image=False), 'build.sh'), (dict(image=True, container=True), 'start.sh')):
            self.state.update(state)
            result = self.run_script('run.sh')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stdout)
        self.assertFalse(any(record['args'][0] == 'run' for record in self.records()))

    def test_start_attaches_to_running_or_restarts_stopped_container(self):
        self.place_code()
        self.state['container'] = True
        result = self.run_script('start.sh')
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.records()[-1]['args'], ['exec', '-it', '-w', '/root/marl-copa', 'copa_lab_rtx50', 'bash'])
        self.state['running'] = False
        self.assertEqual(self.run_script('start.sh').returncode, 0)
        self.assertEqual(self.records()[-1]['args'], ['start', '-ai', 'copa_lab_rtx50'])

    def test_existing_container_must_match_mount_workdir_and_built_image(self):
        self.place_code()
        self.state['container'] = True
        original = dict(self.state)
        for key, value, message in (('mount', '/wrong/project', 'different code directory'),
                ('workdir', '/wrong/workdir', 'different working directory'),
                ('container_image_id', 'sha256:old', 'older or different image')):
            self.state = dict(original, **{key: value})
            for script in ('start.sh', 'smoke_test.sh'):
                result = self.run_script(script)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stdout)
        self.assertFalse(any(record['args'][0] in ('exec', 'start', 'rm') for record in self.records()))

    def test_smoke_uses_stdin_checker_xvfb_and_requires_cuda(self):
        self.place_code()
        self.state['container'] = True
        result = self.run_script('smoke_test.sh')
        self.assertEqual(result.returncode, 0, result.stdout)
        record = self.records()[-1]
        self.assertTrue(record['checker_received'])
        self.assertEqual(record['args'], ['exec', '-i', '-w', '/root/marl-copa', 'copa_lab_rtx50',
            'xvfb-run', '-a', 'env', 'LIBGL_ALWAYS_SOFTWARE=1', 'python3', '-B', '-', '--require-cuda'])
        self.state['running'] = False
        result = self.run_script('smoke_test.sh')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('stopped', result.stdout)

    def test_gpu_check_launches_disposable_cuda_container(self):
        result = self.run_script('gpu_check.sh')
        self.assertEqual(result.returncode, 0, result.stdout)
        args = self.records()[-1]['args']
        self.assertEqual(args[:5], ['run', '--rm', '-i', '--gpus', 'all'])
        self.assertEqual(args[5:7], ['copa_lab_rtx50:cu128', 'python3'])
        self.assertEqual(args[7], '-')

    def test_dockerfile_keeps_runtime_pins_and_only_copies_dependency_definitions(self):
        spec = importlib.util.spec_from_file_location('environment_check', ROOT / 'check_environment.py')
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        text = (ROOT / 'Dockerfile').read_text()
        pins = dict(re.findall(r"'([A-Za-z0-9_.-]+)==([^']+)'", text))
        for name, version in checker.BASE_PACKAGES.items():
            self.assertEqual(pins[name], version.split('+')[0])
        self.assertIn('FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04', text)
        self.assertNotIn('git clone', text)
        self.assertNotIn('PYTHONPATH', text)
        self.assertNotIn('pip install --no-cache-dir --no-deps', text)
        self.assertIn('--index-url https://download.pytorch.org/whl/cu128', text)
        self.assertIn('-c /tmp/copa-constraints.txt', text)
        copy_block = re.search(r'(?m)^COPY (.*?)(?=\nRUN)', text, re.S).group(1)
        self.assertIn('src/marl-copa/requirements-training.txt', copy_block)
        self.assertIn('src/marl-copa/requirements-logging.txt', copy_block)
        self.assertNotIn('multiagent-particle-envs', copy_block)
        ignore = (ROOT.parent / '.dockerignore').read_text()
        self.assertIn('\n**\n', ignore)
        allowed = {line[1:] for line in ignore.splitlines() if line.startswith('!')}
        self.assertEqual(allowed, {'docker/', 'docker/Dockerfile', 'docker/constraints-rtx50.txt', 'src/', 'src/marl-copa/',
            'src/marl-copa/requirements-training.txt', 'src/marl-copa/requirements-logging.txt'})

    def test_constraints_match_base_packages(self):
        spec = importlib.util.spec_from_file_location('environment_check', ROOT / 'check_environment.py')
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        constraints = dict(line.split('==', 1) for line in (ROOT / 'constraints-rtx50.txt').read_text().splitlines()
                           if line.strip() and not line.startswith('#'))
        for package, version in checker.BASE_PACKAGES.items():
            self.assertEqual(constraints[package], version.split('+')[0])

    def test_requirements_include_resolution_and_cycles(self):
        spec = importlib.util.spec_from_file_location('environment_check', ROOT / 'check_environment.py')
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        root = Path(self.temporary.name)
        (root / 'logging.txt').write_text('wandb==0.19.11\n')
        (root / 'training.txt').write_text('# comment\n-r logging.txt\ncloudpickle==3.0.0\n')
        self.assertEqual(checker.pinned_requirements(root / 'training.txt'), {'wandb': '0.19.11', 'cloudpickle': '3.0.0'})
        (root / 'logging.txt').write_text('-r training.txt\n')
        with self.assertRaisesRegex(RuntimeError, 'Circular'):
            checker.pinned_requirements(root / 'training.txt')


if __name__ == '__main__':
    unittest.main()
