"""Package the local source tree and exact extracted demo geometry, without git history."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
geometry = root / 'build/coupled.tri'
with geometry.open() as f:
    if sum(1 for _ in f) != 49944:
        raise ValueError('Export the full Shoebox scene first')
out = root / 'build/PRS-Realtime.zip'
files = [root / 'CMakeLists.txt', root / 'scripts/prepare-colab.py']
files.append(root / 'docs/baseline-t4/faza-6-gpu-realtime.csv')
files.extend((root/'docs/baseline-t4-2').glob('*.csv'))
for folder in ['src', 'test-app', 'external/glad']:
    files.extend(p for p in (root / folder).rglob('*') if p.is_file() and
                 (p.suffix in {'.h','.hpp','.c','.cpp','.cu','.cuh','.inl','.cmake'} or p.name=='CMakeLists.txt'))
neon = root / 'assets/models/gltf/dragon_gate_inn_with_neon'
files.extend(neon / name for name in ['scene.gltf','scene.bin','license.txt'])
with ZipFile(out, 'w', compression=ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, path.relative_to(root).as_posix())
    archive.write(geometry, 'coupled.tri')
with ZipFile(out) as archive:
    assert archive.testzip() is None
    print(out, len(archive.namelist()), 'entries', out.stat().st_size, 'bytes')
