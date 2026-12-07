#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root="$PWD"
engine=/mnt/data/ue58/Engine
deps=$(find "$engine/Plugins" "$root/project/Plugins" -type d -path '*/Binaries/Linux' -print | paste -sd :)
urlab="$root/project/Plugins/unreal-robotics-lab/third_party/install"
native=$(find "$urlab" -type d -name lib -print | paste -sd :)
export LD_LIBRARY_PATH="$engine/Binaries/Linux:$deps:$native:${LD_LIBRARY_PATH:-}"
export BRIM_COUNT="${1:-30}" BRIM_START="${2:-0}" BRIM_OUTPUT="${3:-samples}"
nvidia-smi
exec timeout -k 15s 3600s "$engine/Binaries/Linux/UnrealEditor" "$root/project/Ramms.uproject" /Engine/Maps/Entry \
    -RenderOffscreen -vulkan -unattended -nosplash -NoSound -NoTraceServer -NoCrashReports \
    -RammsPhysics=MuJoCo -EnablePlugins=UnrealRoboticsLab,PythonScriptPlugin \
    -DisablePlugins=RemoteControlWebInterface -URLabBindAddress=127.0.0.1 \
    -URLabStepPort=9959 -URLabStatePort=9960 -URLabCamBasePort=9961 \
    -URLabCtrlPort=9990 -URLabInfoPort=9991 -ModelContextProtocolPort=9410 \
    '-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRemoteExecution=False,[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False' \
    -stdout -FullStdOutLogOutput '-ExecCmds=t.MaxFPS 30' -NoZenAutoLaunch -DDC=NoZenLocalFallback \
    -LocalDataCachePath=/mnt/data/ws13-sim/sim4-render/cache/ddc -UserDir="$root/cavity-user" \
    -ABSLOG="$root/editor-$BRIM_OUTPUT.log" -ExecutePythonScript="$root/inspect-appliances.py"
