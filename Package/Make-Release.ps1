$ErrorActionPreference = 'Stop'
$package = $PSScriptRoot
$root = Split-Path -Parent $package
$python = Join-Path $root '.release-venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Missing .release-venv Python environment. See AGENTS.md.' }

$version = & $python -B -c "import struct,sys; sys.path.insert(0,sys.argv[1]); from studio import APP_VERSION; assert struct.calcsize('P') == 8; print(APP_VERSION)" $root
if ($LASTEXITCODE -ne 0) { throw 'A working x64 Python environment is required.' }
& $python -B -c "import PyInstaller, torch; assert torch.__version__ == '2.8.0+cu128', 'Expected the pinned CUDA-enabled PyTorch version'"
if ($LASTEXITCODE -ne 0) { throw 'Install Package\release-requirements.txt in .release-venv.' }
$modelConfig = & $python -B -c "import sys; sys.path.insert(0,sys.argv[1]); from huggingface_hub import try_to_load_from_cache; from mtv import MODEL; p=try_to_load_from_cache(MODEL, 'config.json'); assert isinstance(p, str), 'Model is not cached'; print(p)" $root
if ($LASTEXITCODE -ne 0) { throw 'The offline speech model is not cached.' }
$modelDir = Split-Path -Parent $modelConfig
$ffmpegLink = (Get-Command ffmpeg.exe -ErrorAction Stop).Source
$ffprobeLink = (Get-Command ffprobe.exe -ErrorAction Stop).Source
$ffmpegItem = Get-Item -LiteralPath $ffmpegLink
$ffprobeItem = Get-Item -LiteralPath $ffprobeLink
$ffmpeg = if ($ffmpegItem.LinkType) { $ffmpegItem.Target } else { $ffmpegItem.FullName }
$ffprobe = if ($ffprobeItem.LinkType) { $ffprobeItem.Target } else { $ffprobeItem.FullName }
$ffmpegRoot = Split-Path -Parent (Split-Path -Parent $ffmpeg)
foreach ($file in @('README.txt', 'LICENSE')) {
    if (-not (Test-Path -LiteralPath (Join-Path $ffmpegRoot $file))) {
        throw "FFmpeg redistribution notice is missing: $file"
    }
}

$releaseRoot = Join-Path $root 'release'
New-Item -ItemType Directory -Force -Path $releaseRoot | Out-Null
$name = 'MTV-Studio-{0}-win-x64-{1}' -f $version, (Get-Date -Format 'yyyyMMdd-HHmmss')
$destination = Join-Path $releaseRoot $name
$archive = Join-Path $releaseRoot ($name + '.zip')
if ((Test-Path -LiteralPath $destination) -or (Test-Path -LiteralPath $archive)) {
    throw "Release already exists: $name"
}
$buildRoot = Join-Path $env:TEMP ('mtv-release-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $buildRoot | Out-Null
$success = $false
$oldBytecode = $env:PYTHONDONTWRITEBYTECODE
$env:PYTHONDONTWRITEBYTECODE = '1'
try {
    $modelCopy = Join-Path $buildRoot 'model'
    & $python (Join-Path $package 'release_support.py') model $modelDir $modelCopy
    if ($LASTEXITCODE -ne 0) { throw 'Could not copy the offline model.' }
    foreach ($file in @('config.json', 'preprocessor_config.json', 'pytorch_model.bin', 'vocab.json')) {
        if (-not (Test-Path -LiteralPath (Join-Path $modelCopy $file))) { throw "Model file is missing: $file" }
    }

    $ErrorActionPreference = 'Continue'
    & $python -m PyInstaller --noconfirm --windowed --onedir `
        --name 'MTV-Studio' --paths $root --icon (Join-Path $root 'crystal_logo.jpg') `
        --distpath (Join-Path $buildRoot 'dist') --workpath (Join-Path $buildRoot 'work') `
        --specpath $buildRoot --add-binary "$($ffmpeg);bin" --add-binary "$($ffprobe);bin" `
        --add-data "$($modelCopy);model" `
        --add-data "$(Join-Path $root 'crystal_logo.jpg');." `
        --exclude-module 'nltk' `
        --hidden-import 'transformers.models.wav2vec2.modeling_wav2vec2' `
        --hidden-import 'transformers.models.wav2vec2.processing_wav2vec2' `
        --hidden-import 'transformers.models.wav2vec2.tokenization_wav2vec2' `
        --hidden-import 'transformers.models.wav2vec2.feature_extraction_wav2vec2' `
        --copy-metadata 'transformers' --copy-metadata 'torch' `
        (Join-Path $package 'release_entry.py') 2>&1 | Out-File -LiteralPath (Join-Path $buildRoot 'pyinstaller.log')
    $buildExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($buildExit -ne 0) {
        Get-Content -LiteralPath (Join-Path $buildRoot 'pyinstaller.log') -Tail 100
        throw 'PyInstaller build failed.'
    }
    $app = Join-Path $buildRoot 'dist\MTV-Studio'
    # Alignment uses one device; cuSOLVER's multi-GPU library is not needed.
    $multiGpuSolver = Join-Path $app '_internal\torch\lib\cusolverMg64_11.dll'
    if (Test-Path -LiteralPath $multiGpuSolver) {
        Remove-Item -LiteralPath $multiGpuSolver
    }
    Copy-Item -LiteralPath (Join-Path $package 'RELEASE-README.txt') -Destination (Join-Path $app 'README.txt')
    $notices = Join-Path $app 'THIRD-PARTY'
    $ffmpegNotices = Join-Path $notices 'FFmpeg'
    New-Item -ItemType Directory -Force -Path $ffmpegNotices | Out-Null
    Copy-Item -LiteralPath (Join-Path $ffmpegRoot 'README.txt'), (Join-Path $ffmpegRoot 'LICENSE') -Destination $ffmpegNotices
    & $python (Join-Path $package 'release_support.py') licenses (Join-Path $notices 'Python')
    if ($LASTEXITCODE -ne 0) { throw 'Could not collect dependency license notices.' }

    $oldPath, $oldHome, $oldOffline, $oldCuda = $env:PATH, $env:HF_HOME, $env:HF_HUB_OFFLINE, $env:CUDA_VISIBLE_DEVICES
    try {
        $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
        $env:HF_HOME = Join-Path $buildRoot 'empty-huggingface-cache'
        $env:HF_HUB_OFFLINE = '1'
        foreach ($mode in @('default', 'cpu')) {
            if ($mode -eq 'cpu') { $env:CUDA_VISIBLE_DEVICES = '-1' } else { $env:CUDA_VISIBLE_DEVICES = $oldCuda }
            $report = Join-Path $buildRoot ("smoke-$mode.json")
            $process = Start-Process -FilePath (Join-Path $app 'MTV-Studio.exe') `
                -ArgumentList @('--release-self-test', ('"' + $report + '"')) -WorkingDirectory $app -Wait -PassThru
            if (Test-Path -LiteralPath $report) { Get-Content -LiteralPath $report -Encoding UTF8 }
            if ($process.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $report)) {
                throw "Packaged $mode smoke test failed (exit $($process.ExitCode))."
            }
            $result = Get-Content -LiteralPath $report -Raw -Encoding UTF8 | ConvertFrom-Json
            if (-not $result.ok -or ($mode -eq 'cpu' -and $result.cuda_available)) {
                throw "Packaged $mode smoke test returned an invalid result."
            }
        }
    } finally {
        $env:PATH, $env:HF_HOME, $env:HF_HUB_OFFLINE, $env:CUDA_VISIBLE_DEVICES = $oldPath, $oldHome, $oldOffline, $oldCuda
    }
    Move-Item -LiteralPath $app -Destination $destination
    & $python (Join-Path $package 'release_support.py') zip $destination $archive
    if ($LASTEXITCODE -ne 0) { throw 'ZIP creation or integrity check failed.' }
    Write-Output "Release: $destination"
    Write-Output "ZIP: $archive"
    $success = $true
} finally {
    $env:PYTHONDONTWRITEBYTECODE = $oldBytecode
    if ($success) {
        Remove-Item -LiteralPath $buildRoot -Recurse -Force
    } else {
        Write-Output "Build files: $buildRoot"
    }
}

