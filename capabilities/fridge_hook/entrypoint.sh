#!/bin/sh
# Humble's ros2 run waits on a child without forwarding Docker's stop signal.
# Keep the declared command and let the node receive the signal as PID 1.
if [ "$#" -ge 4 ] && [ "$1" = ros2 ] && [ "$2" = run ] &&
    [ "$3" = fridge_hook ] && [ "$4" = fridge_node ]; then
    shift 4
    set -- /module_ws/install/fridge_hook/lib/fridge_hook/fridge_node "$@"
fi
exec /ros_entrypoint.sh "$@"
