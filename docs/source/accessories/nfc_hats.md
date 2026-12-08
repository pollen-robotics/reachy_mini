# NFC Hats

Snap a hat onto Reachy Mini's head and it becomes that character: the hat switches the robot to the personality written on it. Take the hat off and Reachy goes back to the personality it had before.

![NFC Hats](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-hats.png)

## What's in the pack

The [Accessory Pack](https://store.pollen-robotics.com/products/reachy-mini-accessory-pack) contains:

- **1 NFC upgrade module**: a 3D-printed part with built-in magnets, an electronic board with the NFC reader, and a USB cable. It slides into the top of Reachy Mini's head, no glue needed.
- **3 magnetic hats** with built-in NFC tags: a chef hat, a crown (with its gems) and a pirate hat (with its feather).
- **4 extra NFC tags and 8 magnets**, to make your own accessories.

![Accessory Pack contents](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/accessory-pack-contents.png)

Each hat comes linked to a personality of the conversation app:

| Hat | Personality |
|---|---|
| Chef hat | Chef Bot Appétit |
| Crown | Queen Antennette |
| Pirate hat | Captain Circuit |

This is only a starting point: you can link any hat to any personality, including the ones you create yourself, and erase it to start over.

Compatible with Reachy Mini (Wireless) and Reachy Mini Lite. It needs the robot software 1.15.0 or newer and the conversation app 1.3.0 or newer: update them from the [mobile app](../platforms/mobile_app/using.md) or [Reachy Mini Control](../platforms/reachy_mini_lite/usage.md).

## Installation

<iframe
  width="560"
  height="315"
  src="https://www.youtube.com/embed/FFsOMDu1tXg"
  frameborder="0"
  allowfullscreen
/>

About 10 minutes. Some steps differ between Reachy Mini (Wireless) and Reachy Mini Lite. The assembly guide that comes in the box shows every step: [download it as a PDF](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-kit-assembly-guide.pdf) to print it.

![Assembly guide, page 1](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-kit-assembly-guide-1.jpg)
![Assembly guide, page 2](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-kit-assembly-guide-2.jpg)

From the kit you need the 3D-printed module, the electronic board, the 3 screws and the USB cable. You also need your Reachy Mini and its screwdriver.

Before you start, update your Reachy Mini to the latest version, then switch it off and unplug it.

1. **Screw on the board.** Line up the three holes of the board and the module, then fasten the 3 screws. Snug is enough, don't force.
2. **Plug the USB cable into the board.** On a Wireless, use the straight end. On a Lite, use the angled end.
3. **Remove the 4 screws** at the back of the head: 2 on top, next to the antennas, and 2 underneath (tilt the head to reach them). Keep all four.
4. **Open the head.** Turn the robot around, pull the face off gently and lay it down in front. Don't pull on its two ribbon cables. Then slide the microphone module out of the top of the head.
5. **Connect the kit.**
   - On a Wireless: unplug the USB cable already plugged in the middle of the head, plug it into the free port on the kit's board, then plug the kit's cable into the port you just freed. Cable too tight? Loosen its clip with the screwdriver to get some slack.
   - On a Lite: plug the kit's cable into the free USB port inside the head.
6. **Slide the kit in** the slot at the top of the head, board face down, magnets up. Then slide the microphone module back into the head.
7. **Close the head.** Tuck the ribbon cables back in and press the face on: make sure no cable gets pinched. Turn the robot around and put the 4 screws back.

Switch Reachy Mini on. In the mobile app, [NFC settings](#nfc-settings) should show **Reader connected**.

## With the mobile app

Open your robot in the [mobile app](../platforms/mobile_app/get_started.md) and go to the **Conversation** tab. With the reader installed, a hat button sits above the orb, and an NFC icon next to the latency shows the reader status.

![Hat button](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-hat-none.png)

### Change personality

Put a hat on Reachy's head. The robot switches to the hat's personality, even in the middle of a conversation, and the app shows it under the orb (**Accessory: Chef Bot Appétit**). The hat button turns orange.

![A hat on the reader](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-hat-on.png)

Take the hat off: Reachy goes back to the personality it had before. Put another hat on to switch again.

Tap the hat button to see what the hat on the reader carries:

- **None**: no hat on the reader.
- **Linked**: the hat carries a personality of this robot.
- **Blank**: the hat carries nothing yet (the button is dashed).
- **Unrecognized**: the hat carries something this robot does not know, such as a personality deleted since.

![Hat menu](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-hat-menu-linked.png)

### Link a hat to a personality

A hat takes the personality running on the robot.

1. Tap **Personality** and pick the one you want for the hat. It can be one of yours: tap **New** to [create one](../platforms/mobile_app/using.md#conversation).

   ![Personalities](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-personality-picker.png)

2. Put the hat on Reachy's head, then tap the hat button.
3. Tap **Link personality**. The app writes the personality on the hat and confirms: **Accessory linked to "…"**.

   ![Blank hat](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-unlinked.png)
   ![Hat linked](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-linked.png)

A hat carrying another personality offers **Relink personality** instead: it replaces the hat's personality with the running one.

![Relink a hat](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-hat-menu-relink.png)

You can also ask Reachy itself: during a conversation, describe the personality you want and ask Reachy to create it for a hat. It creates the personality and writes it on the blank hat on its head, or on the next blank hat you put on.

### Erase a hat

Tap the hat button, then **Unlink personality**. The hat is blank again, ready to be linked to another personality. The personality itself is not deleted.

## NFC settings

Tap the hat button, then **NFC settings** (or the gear icon). The **NFC** section shows:

- the reader status and a switch to turn the reader off. Off, hats are ignored until you turn it back on;
- the tag on the reader: its model, size, UID and content.

![NFC settings](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-settings.png)

The reader works with any NFC tag of the NTAG21x family, not only the hats:

- **Modify content** writes text or a link on the tag.
- **Erase tag** empties it, after a confirmation. A tag holding data that is not text or a link offers **Wipe tag**, which clears its whole memory.

![Erase a tag](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-erase-confirm.png)

## Make your own

Turn any object into an accessory: give it one of the extra NFC tags and two magnets from the pack, then [link it](#link-a-hat-to-a-personality) like a hat.

### Dimensions

To snap onto the head like the hats, your accessory needs three pockets on its bottom face: one for the tag in the middle, and one for each magnet on both sides.

![Pocket positions and diameters](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-diy-footprint.png)

| Part | Part size (diameter × thickness) | Suggested pocket (diameter × depth) |
|---|---|---|
| NFC tag | 25 mm × 1 mm | about 26 mm × 1.1 mm |
| Magnet (×2) | 10 mm × 3 mm | about 10.5 mm × 3.5 mm |

What matters is the size of the parts: the pocket sizes leave a little room around them and depend on your printer and its settings. Print a test piece and adjust them until the tag and the magnets fit snugly.

- The centers of the two magnet pockets are **40 mm apart**.
- The three centers are **on the same line**, with the tag pocket halfway between the magnets.
- The tag pocket is **centered on the robot's head**: that is where the reader is, and where the module's magnets meet yours.

![Pocket depths](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/accessories/nfc-diy-section.png)

The pockets open on the bottom face, so the tag and the magnets sit as close as possible to the module. Less than 2 mm of material separates the tag pocket from each magnet pocket: keep this wall in your model.

### Build it

1. **Model your accessory** with the three pockets above, and print it.
2. **Check the magnets' polarity.** Put a magnet on each magnet of the module, at the top of Reachy's head, and mark the face that points up. Your accessory's magnets must attract the module's, or it will be pushed off the head.
3. **Press the magnets in**, marked face first, into the bottom of their pockets. Add a drop of glue if they are loose.
4. **Put the tag in** its pocket.
5. **Try it on**: the accessory should snap in place, centered on the head. Then [link it](#link-a-hat-to-a-personality) to a personality.

### From your apps

Your apps can react to accessories too: the robot's [REST API](../API/rest-api) reads the tag on the reader (`GET /api/nfc/tag`) and writes or erases it (`POST /api/nfc/write`, `POST /api/nfc/erase`).

## Without the phone

The hats keep working when no phone is connected: the conversation app on the robot reads them itself. Start a conversation by touching Reachy's antennas (enable **Talk when the antennas are touched** in the settings), and put a hat on to switch personality.
