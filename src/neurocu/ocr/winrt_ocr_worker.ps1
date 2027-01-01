# NeuroCU WinRT OCR persistent worker (Windows PowerShell 5.1, built-in Windows.Media.Ocr).
# Line JSON protocol: stdin one-line request -> stdout one-line compressed JSON response.
# Never use host output cmdlets or implicit pipeline output on stdout.
$ErrorActionPreference = 'Stop'
$OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$script:initError = $null
$script:engine = $null
$script:engineLang = ''

function Write-Response {
    param([hashtable]$Obj)
    $json = $Obj | ConvertTo-Json -Depth 10 -Compress
    [Console]::Out.WriteLine($json)
    [Console]::Out.Flush()
}

function Invoke-WinRtAwait {
    param($AsyncOp, [Type]$ResultType)
    # Must filter generic AsTask<T>(IAsyncOperation<T>) precisely:
    # System.WindowsRuntimeSystemExtensions also has non-generic AsTask(IAsyncAction).
    $methods = @([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1
    })
    if ($methods.Count -eq 0) { throw 'AsTask<T> reflection MethodInfo not found' }
    $method = $methods[0].MakeGenericMethod($ResultType)
    $task = $method.Invoke($null, @($AsyncOp))
    $task.GetAwaiter().GetResult()
}

function Initialize-OcrEngine {
    try {
        $langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
        foreach ($l in $langs) {
            $tag = [string]$l.LanguageTag
            if ($tag -like 'zh-Hans*' -or $tag -like 'zh-CN*' -or $tag -like 'zh-*') {
                $candidate = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($l)
                if ($null -ne $candidate) {
                    if (-not $script:engineLang) { $script:engineLang = $tag }
                    return $candidate
                }
            }
        }
    } catch { }

    try {
        $created = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
        if ($null -ne $created) {
            try { $script:engineLang = [string]$created.Language.LanguageTag } catch { }
            return $created
        }
    } catch { }

    try {
        $en = [Windows.Globalization.Language]::new('en-US')
        $created = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($en)
        if ($null -ne $created) {
            $script:engineLang = 'en-US'
            return $created
        }
    } catch { }

    throw 'Windows.Media.Ocr engine unavailable (no recognizer language)'
}

function Invoke-OcrFile {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw 'file_not_found' }
    $stream = $null
    $bitmap = $null
    try {
        $file = Invoke-WinRtAwait ([Windows.Storage.StorageFile]::GetFileFromPathAsync($Path)) ([Windows.Storage.StorageFile])
        $stream = Invoke-WinRtAwait ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        $decoder = Invoke-WinRtAwait ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Invoke-WinRtAwait ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $ocr = Invoke-WinRtAwait ($script:engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])

        $lineList = @()
        foreach ($line in $ocr.Lines) {
            $wordList = @()
            $x1 = [double]::MaxValue
            $y1 = [double]::MaxValue
            $x2 = [double]::MinValue
            $y2 = [double]::MinValue
            foreach ($w in $line.Words) {
                $r = $w.BoundingRect
                $wx = [double]$r.X
                $wy = [double]$r.Y
                $ww = [double]$r.Width
                $wh = [double]$r.Height
                $wordList += @{ text = [string]$w.Text; bbox = @($wx, $wy, $ww, $wh) }
                if ($wx -lt $x1) { $x1 = $wx }
                if ($wy -lt $y1) { $y1 = $wy }
                if (($wx + $ww) -gt $x2) { $x2 = $wx + $ww }
                if (($wy + $wh) -gt $y2) { $y2 = $wy + $wh }
            }
            if ($x1 -eq [double]::MaxValue) {
                $lbox = @(0.0, 0.0, 0.0, 0.0)
            } else {
                $lbox = @($x1, $y1, ($x2 - $x1), ($y2 - $y1))
            }
            $lineText = ''
            if ($null -ne $line.Text) {
                $lineText = [string]$line.Text
            } elseif ($wordList.Count -gt 0) {
                $lineText = (($wordList | ForEach-Object { $_.text }) -join ' ')
            }
            $lineList += @{ text = $lineText; bbox = $lbox; words = $wordList }
        }
        return @{ text = [string]$ocr.Text; lines = $lineList }
    } finally {
        if ($null -ne $bitmap) { try { $bitmap.Dispose() } catch { } }
        if ($null -ne $stream) { try { $stream.Dispose() } catch { } }
    }
}

try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime -ErrorAction SilentlyContinue
    [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
    [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
    [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
    [Windows.Storage.StorageFile, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
    [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
    try {
        [Windows.Globalization.Language, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
    } catch { }
    $script:engine = Initialize-OcrEngine
    if (-not $script:engineLang) {
        try { $script:engineLang = [string]$script:engine.Language.LanguageTag } catch { }
    }
} catch {
    $script:initError = $_.Exception.Message
}

while ($true) {
    $raw = [Console]::In.ReadLine()
    if ($null -eq $raw) { break }
    $req = $null
    try {
        if ([string]::IsNullOrWhiteSpace($raw)) { continue }
        $req = $raw | ConvertFrom-Json
        $cmd = [string]$req.cmd
        $id = $req.id
        switch ($cmd) {
            'quit' {
                Write-Response @{ id = $id; ok = $true; bye = $true }
                return
            }
            'ping' {
                if ($null -ne $script:initError) {
                    Write-Response @{ id = $id; ok = $false; error = ('winrt_unavailable: ' + $script:initError) }
                } else {
                    Write-Response @{ id = $id; ok = $true; pong = $true; engine_lang = $script:engineLang }
                }
            }
            'ocr' {
                if ($null -ne $script:initError) {
                    Write-Response @{ id = $id; ok = $false; error = ('winrt_unavailable: ' + $script:initError) }
                } else {
                    $ocr = Invoke-OcrFile -Path ([string]$req.image_path)
                    Write-Response @{ id = $id; ok = $true; text = $ocr.text; lines = $ocr.lines; engine_lang = $script:engineLang }
                }
            }
            default {
                Write-Response @{ id = $id; ok = $false; error = 'unknown_cmd' }
            }
        }
    } catch {
        $errId = if ($null -ne $req) { $req.id } else { '' }
        Write-Response @{ id = $errId; ok = $false; error = $_.Exception.Message }
    }
}
