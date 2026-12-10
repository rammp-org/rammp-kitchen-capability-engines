# Place Mug: interface

**Tier:** experimental

`place_mug` is a second engine in this package, with its own button on a tapped table. It puts down a drink held in the
gripper, using Place Container's map picker, lowering and release ([interface.md](interface.md)). What differs is below.

```bash
ros2 run place_container place_mug_node --ros-args -p allow_execute:=true -p mug_map:=drink_0deg
```

## What it does

1. **Picks.** The user taps the scene camera's picture. The tap is where the middle of the gripper goes. Where the arm
   can't place, the nearest spot where it can is taken instead, at most `mug_nearest_m` away, and only if the camera
   sees nothing standing on it. The circle shows it before the user presses Place here.
1. **Levels the hand.** The arm goes to the map's start, where the hand is exactly level: a joint move at 0.2 x
   speed. On the way the drink never tilts more than 3 deg past how it started, the wrist keeps the same side up
   and stays the way round it is, and the drink stays 10 cm over the table (or no lower than it started).
1. **Carries** the drink level to above the spot: straight, or through up to a few tool poses with a stop at each where
   the straight line runs a joint into its limit. The hand may turn about vertical. This is the map's stored plan, run
   as it is.
1. **Lowers** it in joint impedance until it feels the table, lets go and backs out, as Place Container does.
1. **Goes home,** by way of the map's start.

If a spot won't plan, the nearest clear one that does is used, and the result's `placed_at` says where.

## Action

| Action      | Params | Result payload                                      |
| ----------- | ------ | --------------------------------------------------- |
| `place_mug` | —      | Place Container's `place_here`, and `placed_at` (m) |

It is offered as unavailable, with the reason, when `allow_execute` is false or the map is missing.

## Parameters

Place Container's, with these defaults in `rammp-alternative.place_mug.yaml`, and its own:

| Parameter          | Default       | Meaning                                                                        |
| ------------------ | ------------- | ------------------------------------------------------------------------------ |
| `mug_map`          | `""`          | The map: a directory in `state_dir/maps/`, or a path                           |
| `mug_radius_m`     | `0.045`       | The drink's radius (m): the picker's outline                                   |
| `mug_nearest_m`    | `0.30`        | How far (m) a spot may be moved to one that works; 0: never                    |
| `mug_nearest_s`    | `30.0`        | How long (s) one is looked for when a spot won't plan                          |
| `lower_from`       | `0.12`        | The slow lowering starts this high (m); the map is made for it                 |
| `contact_ignore_m` | `0.05`        | A drink taller than a container meets the table sooner                         |
| `impedance_kq`     | 160 x4, 60 x3 | The driver's "stiff" profile, so the wrist sags less as the arm goes compliant |

## The map

`tools/preplan_mug.py` makes it: for one level start, the arm's model and the chair's boxes, a checked plan for every
spot of a 2 cm grid the arm can place at. Make it again when any of those, `go_to_speed_scale` or `lower_from` changes:
until then the node plans each place when it is run.

## Limits

- What stands on the table is not checked at a spot the user taps.
- A drink may reach at most 13 cm below the middle of the gripper. The carry keeps the gripper 18 cm over the table.
