# Glossary

## Shelf view

The mode in which the wrist camera looks into a storage space and the user steps between the items in it with the
wheelchair joystick, then grabs one. For now the only storage space is the fridge; cabinets, pantries and grocery
shelves are meant to follow.
_Avoid_: fridge mode, peer, peering, teleop

## Item

Something in the storage space the user can grab: a food container, a cup or a can. Anything else is not an item and
is not offered.
_Avoid_: object (the orchestrator's word for what the scene camera tracks), target

## Scan

The first look into the storage space when shelf view starts: it finds every item and sorts them into rows. The user
sees that it is scanning while it runs.

## Row

The items that sit at about the same height, found from where the items are, not from measured shelves. Rows are
ordered top to bottom; the items in a row are ordered left to right as the user sees them.
_Avoid_: shelf (a row is defined by its items, not by the fridge's structure)

## Selected item

The one item highlighted in shelf view. Exactly one item is selected at any time while shelf view shows a row.

## Grab

The one button offered on the selected item. Shelf view ends with the arm in front of the selected item and leaves the
grab itself to the drinking task, which starts from that pose.
_Avoid_: take out, pick, pick up

## Exit

Leaving shelf view without grabbing: the arm goes straight back to its home pose and the joystick goes back to
driving. The user exits by holding the joystick past the last item in any direction.

## Approach

Getting the gripper to the selected item after Grab. The gripper first moves by itself in a
straight line from where it is looking toward the item, stopping in front of the storage space.
Then the wheelchair joystick drives the wheelchair forward or back while the gripper stays still in
the room. Grab becomes available once the item is within the grab's reach.
_Avoid_: teleop, reach, drive in

## Retreat

Bringing the grabbed item out, wheels first: the arm holds still while pulling the wheelchair
joystick back reverses the wheelchair. Once the item and the fingertips are clear of the storage
space, the carry starts without stopping: the joystick drives the wheelchair as it normally does
while the arm brings the item in to its carry pose. Driving is handed back once the arm is there
and the joystick is let go. Without the wheelchair, the arm alone goes back the way it came.
_Avoid_: back off, pull out
