#!/usr/bin/env bash
# Run on the login node. Use the environment's Python directly; no activation.
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
check_scratch=0
relocate_from=
extend=0
if [[ "${1:-}" == --check-scratch ]]; then
  check_scratch=1
  shift
elif [[ "${1:-}" == --relocate-from ]]; then
  relocate_from="${2:?Usage: prepare_reconstruction.sh --relocate-from OLD_RUN_ROOT}"
  shift 2
elif [[ "${1:-}" == --extend-to-50 ]]; then
  extend=50
  shift
fi
if (( $# )); then
  echo "Usage: prepare_reconstruction.sh [--extend-to-50 | --check-scratch | --relocate-from OLD_RUN_ROOT]" >&2
  echo "Set FASTGS_SWEEP to select a named sweep or edit ObjaverseRenderer/orchestrator_config.json." >&2
  exit 2
fi
scratch_root="${FASTGS_SCRATCH_ROOT:-/scratch/vc15/${USER:?}}"
env_python="$HOME/miniforge3/envs/adl4cv-learning/bin/python"

if (( check_scratch )); then
  torch_cache="${TORCH_HOME:-$scratch_root/.cache/torch}"
  "$env_python" - "$torch_cache" <<'PY'
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path('ObjaverseRenderer').resolve()))
import orchestrator

orchestrator.build_parser().parse_args(['--use-candidate-base', '--skip-failed-object'])
config = orchestrator.CONFIG
manifest = orchestrator.check_prepared_run()

print('Checking prepared run:', config['run_root'])
for object_id in manifest['objects']:
    glb = config['objects_root'] / f'{object_id}.glb'
    with glb.open('rb') as asset:
        if asset.read(4) != b'glTF':
            raise SystemExit(f'Invalid GLB header: {glb}')

torch_cache = Path(sys.argv[1])
checkpoints = torch_cache / 'hub' / 'checkpoints'
for filename in ('vgg16-397923af.pth', 'vgg.pth'):
    weight = checkpoints / filename
    with weight.open('rb') as cached:
        if not cached.read(1):
            raise SystemExit(f'Empty LPIPS weight file: {weight}')
print('GLB headers and LPIPS cache are readable:', checkpoints)

directories = [config[f'{name}_root'] for name in ('views', 'reconstructions', 'results')]
for directory in directories:
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.fastgs-preflight-', dir=directory) as probe:
        pending = Path(probe) / 'pending'
        data = b'scratch check\n'
        pending.write_bytes(data)
        saved = pending.replace(Path(probe) / 'saved')
        if saved.read_bytes() != data:
            raise SystemExit(f'Scratch read-back failed: {directory}')
    print('Write, rename, read, cleanup OK:', directory)
sys.stdout.flush()
for flags in ('-hP', '-iP'):
    subprocess.run(['df', flags, '--', *directories, torch_cache], check=True)
PY
  echo "Login-node scratch check passed."
  exit 0
fi

mkdir -p logs
"$env_python" - "$relocate_from" "$extend" <<'PY'
from pathlib import Path
import subprocess
import sys
from urllib.parse import quote

sys.path.insert(0, str(Path('ObjaverseRenderer').resolve()))
import orchestrator
from download_gbuffer_objaverse import GLB_BASE_URL, download_file, load_index, select_objects
from gaussian_initialization import sha256
from sync_reconstruction import run_lock

root = orchestrator.CONFIG['run_root']
objects_root = orchestrator.CONFIG['objects_root']
relocate_from = sys.argv[1]
manifest_path = root / 'run_manifest.json'
extend = int(sys.argv[2])
experiment_count = orchestrator.CONFIG.get('experiments_per_object')
assets_path = orchestrator.CONFIG.get('objects_manifest')
original_index = 'ObjaverseRenderer/objects/unflagged20_20261113.json'
config_path = orchestrator.CONFIG_PATH.relative_to(Path.cwd())
extension30 = 'ObjaverseRenderer/objects/extension30_20261121.json'


def download_original_objects():
    subprocess.run([
        sys.executable, 'ObjaverseRenderer/download_gbuffer_objaverse.py',
        '--index', original_index, '--count', '20', '--seed', '77', '--output-dir', objects_root,
    ], check=True)


def download_screened_assets(assets):
    for asset in assets:
        path = objects_root / f"{asset['object_id']}.glb"
        url = GLB_BASE_URL + quote(f"glbs/{asset['mapped_path']}", safe='/')
        download_file(url, path)
        if sha256(path) != asset['sha256']:
            raise SystemExit(f'GLB does not match the screened asset: {path}')


def save_prepared_run(objects, source_ids, experiment_ids, selection_seed=77):
    # Freeze the selection and settings so submission needs no shell variables.
    config_files = [Path('ObjaverseRenderer/training_config.json'), Path('ObjaverseRenderer/config.json')]
    config_files.extend(sorted(orchestrator.CONFIG['experiments_dir'].glob('*.json')))
    if assets_path is not None:
        repo_root = Path.cwd()
        config_files.append(assets_path.relative_to(repo_root) if assets_path.is_relative_to(repo_root) else assets_path)
    configs = {str(path): orchestrator.load_json(path) for path in config_files}
    configs[str(config_path)] = orchestrator.config_snapshot()
    normalize_scene, bounding_box_init = orchestrator.prepared_render_modes(root)
    manifest = {
        'source_ids': source_ids,
        'selection_seed': selection_seed,
        'objects': objects,
        'experiments': experiment_ids,
        'normalize_scene': normalize_scene is not False,
        'bounding_box_init': bounding_box_init is not False,
        'configs': configs,
    }
    if experiment_count is not None:
        manifest['experiment_selection_seed'] = 77
        manifest['experiments_by_object'] = orchestrator.sample_experiments_by_object(
            objects, experiment_ids, experiment_count, manifest['experiment_selection_seed']
        )
    orchestrator.save_json(manifest_path, manifest)
    print(f'Prepared {len(objects)} objects x {experiment_count or len(experiment_ids)} experiments.')
    print(f'Run directory: {root}')
    print('Objects:', ', '.join(objects))
    sweep = f'FASTGS_SWEEP={orchestrator.SWEEP} ' if orchestrator.SWEEP else ''
    print(f'Submit from the repository root: {sweep}sbatch reconstruct.sbatch')


if extend == 50:
    if assets_path is not None or experiment_count is not None:
        raise SystemExit('Use the legacy run configuration with --extend-to-50.')
    assets = load_index(extension30)['objects']
    names = {asset['object_id'] for asset in assets}
    source_ids = {asset['source_id'] for asset in assets}
    manifest = orchestrator.check_prepared_run(extra_objects=names)
    objects = set(manifest['objects'])
    if len(objects) == 50 and names <= objects and source_ids <= set(manifest['source_ids']):
        print(f'The 50-object run is already prepared at {root}.')
        raise SystemExit(0)
    if len(objects) != 20 or len(names) != 30 or len(source_ids) != 30:
        raise SystemExit('Expected an existing 20-object run and 30 distinct additions.')
    if names & objects or source_ids.intersection(manifest['source_ids']):
        raise SystemExit('The extension overlaps the existing object selection.')
    download_screened_assets(assets)

    skips_path = root / 'skipped_objects.json'
    skipped = orchestrator.load_json(skips_path) if skips_path.is_file() else {}
    for name, experiment in (
        ('Dinavac DV-19', 'furthest_4_seed_77'),
        ('Measuring Tape', 'furthest_14_seed_77'),
    ):
        receipt = orchestrator.CONFIG['results_root'] / name / experiment / 'results.json'
        if name not in objects or not receipt.is_file():
            continue
        if orchestrator.load_json(receipt).get('status') == 'skipped':
            skipped.setdefault(name, {
                'experiment_id': experiment,
                'reason': 'Base repeatedly failed',
                'slurm_job_id': '3591',
            })
    orchestrator.save_json(skips_path, skipped)
    manifest['objects'] = sorted(objects | names)
    manifest['source_ids'].extend(asset['source_id'] for asset in assets)
    orchestrator.save_json(manifest_path, manifest)
    print(f'Prepared 50 objects at {root}.')
    raise SystemExit(0)

if assets_path is not None and not relocate_from:
    asset_manifest = load_index(assets_path)
    assets = asset_manifest['objects']
    objects = sorted(asset['object_id'] for asset in assets)
    source_ids = [asset['source_id'] for asset in assets]
    expected = orchestrator.CONFIG.get('object_count', 100)
    if len(assets) != expected or len(set(source_ids)) != expected or len(set(objects)) != expected:
        raise SystemExit(f'Expected {expected} distinct assets, source IDs, and filenames in {assets_path}.')
    with run_lock(root):
        if manifest_path.is_file():
            manifest = orchestrator.load_json(manifest_path)
            if manifest['objects'] != objects or manifest['source_ids'] != source_ids:
                raise SystemExit(f'{root} already contains a different object selection. Use a fresh run_root.')
            orchestrator.check_prepared_run()
            print(f'The {expected}-object run is already prepared at {root}.')
            raise SystemExit(0)
        experiments_ids = [item['id'] for item in orchestrator.load_experiments()]
        if experiment_count is not None and experiment_count > len(experiments_ids):
            raise SystemExit(f'Cannot select {experiment_count} experiments from {len(experiments_ids)} definitions.')
        if set(orchestrator.discover_objects()) - set(objects):
            raise SystemExit(f'{objects_root} contains GLBs outside the configured selection. Use a fresh run_root.')
        download_screened_assets(assets)
        if orchestrator.discover_objects() != objects:
            raise SystemExit(f'Expected the {expected} selected GLBs in {objects_root}.')
        save_prepared_run(objects, source_ids, experiments_ids, selection_seed=asset_manifest['seed'])
    raise SystemExit(0)

if not relocate_from:
    download_original_objects()
objects = orchestrator.discover_objects()
if not relocate_from and len(objects) != 20:
    raise SystemExit(f'Expected exactly 20 GLBs in {objects_root}, found {len(objects)}')
experiments = orchestrator.load_experiments()

experiments_ids = [experiment['id'] for experiment in experiments]

if relocate_from:
    old_root = Path(relocate_from).expanduser().resolve()
    if old_root == root:
        raise SystemExit('Old and new run roots must differ.')
    manifest = orchestrator.load_json(manifest_path)
    if objects != manifest['objects'] or experiments_ids != manifest['experiments']:
        raise SystemExit('The copied objects or current experiments differ from the prepared run.')
    config = manifest['configs'][str(config_path)]
    for filename, expected in manifest['configs'].items():
        if filename != str(config_path) and orchestrator.load_json(Path(filename)) != expected:
            raise SystemExit(f'Configuration changed since preparation: {filename}')
    for folder in orchestrator.RUN_FOLDERS:
        key = f'{folder}_root'
        old_path = Path(config[key])
        if old_path.is_relative_to(old_root):
            config[key] = str(root / old_path.relative_to(old_root))
    if config != orchestrator.config_snapshot():
        raise SystemExit(f'Configuration changed since preparation: {config_path}')

    def relocate_paths(record, fields):
        changed = False
        for field in fields:
            if field in record:
                path = Path(record[field])
                if path.is_relative_to(old_root):
                    record[field] = str(root / path.relative_to(old_root))
                    changed = True
        return changed

    for path in sorted(orchestrator.CONFIG['results_root'].glob('*/*/results.json')):
        result = orchestrator.load_json(path)
        changed = relocate_paths(result, ('dataset_path', 'reconstruction_path', 'checkpoint_path'))
        for record in result.get('reconstructions', {}).values():
            if relocate_paths(record, ('reconstruction_path', 'checkpoint_path')):
                changed = True
        if changed:
            orchestrator.save_json(path, result)
    orchestrator.save_json(manifest_path, manifest)
    print(f'Relocated run to {root}.')
    raise SystemExit(0)

original_ids = select_objects(load_index(original_index), count=20, seed=77)
save_prepared_run(objects, original_ids, experiments_ids)
PY
