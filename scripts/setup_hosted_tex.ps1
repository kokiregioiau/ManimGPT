$ErrorActionPreference = 'Stop'

# Official Basic MiKTeX installer. Use a new runner-local installation for reproducibility.
$installer = Join-Path $env:RUNNER_TEMP 'basic-miktex-25.12-x64.exe'
$install = Join-Path $env:RUNNER_TEMP 'MiKTeX'
$mirror = 'https://mirrors.mit.edu/CTAN/systems/win32/miktex'
$url = "$mirror/setup/windows-x64/basic-miktex-25.12-x64.exe"
curl.exe --fail --silent --show-error --location --retry 3 --max-time 180 --output $installer $url
if ($LASTEXITCODE) { throw 'MiKTeX download failed.' }
if ((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ne '14b42dd9f4b4a7813a8bfd69c8f99316c2888cc4ee26f631f397e163d85d6c62') {
    throw 'MiKTeX installer checksum mismatch.'
}
$process = Start-Process -FilePath $installer -ArgumentList @('--unattended', '--private', "--user-install=`"$install`"") -WindowStyle Hidden -Wait -PassThru
if ($process.ExitCode) { throw "MiKTeX setup exited with $($process.ExitCode)." }
$bin = Join-Path $install 'miktex\bin\x64'
$env:PATH = "$bin;$env:PATH"
latex --version
if ($LASTEXITCODE) { throw 'LaTeX is unavailable after setup.' }
if (-not (Get-Command dvisvgm -ErrorAction SilentlyContinue)) {
    miktex packages install --repository "$mirror/tm/packages/" dvisvgm
    if ($LASTEXITCODE) { throw 'Could not install dvisvgm.' }
}
# The standalone class is bundled, but its preview dependency is optional.
miktex packages install --repository "$mirror/tm/packages/" preview
if ($LASTEXITCODE) { throw 'Could not install the LaTeX preview package.' }
dvisvgm --version
if ($LASTEXITCODE) { throw 'dvisvgm is unavailable after setup.' }
Add-Content -LiteralPath $env:GITHUB_PATH -Value $bin -Encoding utf8
