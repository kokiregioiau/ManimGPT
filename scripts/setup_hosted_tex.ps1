$ErrorActionPreference = 'Stop'
$manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../configs/hosted-tex.json') -Raw | ConvertFrom-Json
$cache = Join-Path $env:RUNNER_TEMP 'ManimGPT-tex-cache'
$install = Join-Path $env:RUNNER_TEMP 'MiKTeX'
$overlay = Join-Path $env:RUNNER_TEMP 'ManimGPT-tex-overlay'
New-Item -ItemType Directory -Force -Path $cache, $overlay | Out-Null

function Get-PinnedAsset($asset) {
    $target = Join-Path $cache $asset.file
    if ((Test-Path -LiteralPath $target -PathType Leaf) -and
        (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -eq $asset.sha256) {
        Write-Host "Verified cached $($asset.file)"
        return $target
    }
    $partial = "$target.partial"
    try {
        foreach ($mirror in $manifest.mirrors) {
            Write-Host "Downloading $($asset.file) from $mirror"
            curl.exe --fail --silent --show-error --location --retry 2 --retry-max-time 80 --connect-timeout 10 --max-time 45 --output $partial "$mirror/$($asset.path)"
            if ($LASTEXITCODE -ne 0) { continue }
            if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $asset.sha256) {
                Write-Warning "Checksum mismatch for $($asset.file) from $mirror."
                continue
            }
            Move-Item -LiteralPath $partial -Destination $target -Force
            return $target
        }
        throw "Download or checksum verification failed for $($asset.file)."
    } finally {
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial }
    }
}

$installer = Get-PinnedAsset $manifest.installer
$preview = Get-PinnedAsset $manifest.preview
Write-Host 'Installing the verified MiKTeX bundle'
$process = Start-Process -FilePath $installer -ArgumentList @('--unattended', '--private', "--user-install=`"$install`"") -WindowStyle Hidden -PassThru
if (-not $process.WaitForExit(120000)) {
    $process.Kill($true)
    throw 'MiKTeX setup timed out.'
}
if ($process.ExitCode) { throw "MiKTeX setup exited with $($process.ExitCode)." }

# Register the pinned preview files without downloading the MiKTeX package index.
Write-Host 'Registering the verified preview package'
tar.exe -xf $preview -C $overlay texmf/tex
if ($LASTEXITCODE) { throw 'Could not unpack the pinned LaTeX preview package.' }
$bin = Join-Path $install 'miktex\bin\x64'
$texmf = Join-Path $overlay 'texmf'
& (Join-Path $bin 'initexmf.exe') "--register-root=$texmf"
if ($LASTEXITCODE) { throw 'Could not register the pinned LaTeX preview package.' }
& (Join-Path $bin 'miktex.exe') fndb refresh
if ($LASTEXITCODE) { throw 'Could not refresh the MiKTeX filename database.' }
Add-Content -LiteralPath $env:GITHUB_PATH -Value $bin -Encoding utf8
