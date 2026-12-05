# Starts the app using the project-local Python venv, ffmpeg and model folder.
$root = $PSScriptRoot
$env:PATH = "$root\.tools\ffmpeg;$env:PATH"
$env:TORCH_HOME = "$root\.tools\models\torch"
$env:PIANO_MODEL_DIR = "$root\.tools\models\piano"
Set-Location $root
& "$root\.venv\Scripts\python.exe" -m uvicorn main:app --host 0.0.0.0 --port 8000
