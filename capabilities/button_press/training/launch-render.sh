#!/usr/bin/env bash
# Start the RAMMS editor offscreen on the render machine and render the first batch:
#   launch-render.sh COUNT START OUTPUT [LANE]   (a lane per editor when several run side by side)
# Staging (in /mnt/data/ws15-button-synth): editor-jobs.py as render.py, render.py as job.py,
# assets/, and project/ (a hard-link copy of the built RAMMS editor project).
set -euo pipefail
cd -- "$(dirname -- "$0")"
root="$PWD"
engine=/mnt/data/ue58/Engine
deps=$(find "$engine/Plugins" "$root/project/Plugins" -type d -path '*/Binaries/Linux' -print | paste -sd :)
urlab="$root/project/Plugins/unreal-robotics-lab/third_party/install"
native=$(find "$urlab" -type d -name lib -print | paste -sd :)
export LD_LIBRARY_PATH="$engine/Binaries/Linux:$deps:$native:${LD_LIBRARY_PATH:-}"
export BTN_COUNT="${1:-30}" BTN_START="${2:-0}" BTN_OUTPUT="${3:-samples}" BTN_LANE="${4:-0}"
port=$((10059 + 200 * BTN_LANE))
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
exec timeout -k 15s 6h "$engine/Binaries/Linux/UnrealEditor" "$root/project/Ramms.uproject" /Engine/Maps/Entry \
    -RenderOffscreen -vulkan -unattended -nosplash -NoSound -NoTraceServer -NoCrashReports \
    -RammsPhysics=MuJoCo -EnablePlugins=UnrealRoboticsLab,PythonScriptPlugin \
    -DisablePlugins=RemoteControlWebInterface -URLabBindAddress=127.0.0.1 \
    -URLabStepPort=$port -URLabStatePort=$((port + 1)) -URLabCamBasePort=$((port + 2)) \
    -URLabCtrlPort=$((port + 31)) -URLabInfoPort=$((port + 32)) -ModelContextProtocolPort=$((9510 + BTN_LANE)) \
    '-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRemoteExecution=False,[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False' \
    -stdout -FullStdOutLogOutput '-ExecCmds=t.MaxFPS 30' -NoZenAutoLaunch -DDC=NoZenLocalFallback \
    -LocalDataCachePath=/mnt/data/ws13-sim/sim4-render/cache/ddc -UserDir="$root/user$BTN_LANE" \
    -ABSLOG="$root/editor-$BTN_OUTPUT.log" -ExecutePythonScript="$root/render.py"
