# Troubleshooting & FAQ

Welcome to the Reachy Mini support page. Click on the questions below to reveal the answers.

## 🛠️ Troubleshooting - Frequent issues

**Essential troubleshooting - Please read this first, it solves all well-known issues!**


<details><summary><strong>Before anything else and for any issue: update & restart</strong></summary>

**Make sure you are using up-to-date software and that you have restarted both your robot and your computer.**  
To restart your robot, press OFF, wait 5 seconds, then press ON. This simple procedure fixes several common and well-known issues.

**How to update the software:**

- **If you are using the mobile app** (Wireless)
  The app asks you to update when you connect to a robot with older software. If the robot isn't reachable, use **Update software** in the [Bluetooth tools](./platforms/mobile_app/bluetooth_tools.md).
- **If you are using Reachy Mini Control**
  From the "⚙️" settings tab, "Check for updates". If an update is available, click on "Update now".
- **If you are using a cloned repository**  
  Make sure you are either:
  - On the latest tagged release, or
  - Up to date with the `main` branch (`git pull`).

**Wireless Reachy Mini**: run `reachyminios_check` to make sure everything is fine (see [Get Started](./platforms/reachy_mini/get_started.md))  

</details>


<details><summary><strong>Bootstrap or update fails / Python environment issues (Lite & Simulation)</strong></summary>

If Reachy Mini Control fails during the initial bootstrap, gets stuck while creating the virtual environment, or an update leaves the Python environment in a broken state, you can reset the virtual environments directly from the desktop app.

Two reset options are available:

- **Reset apps environment** — recreates only the `apps_venv` (the environment used by installed apps). Installed apps will need to be reinstalled. Use this first if only apps fail to start or install.
- **Full Environment Reset** — deletes all Python files and re-downloads everything (interpreter + both venvs). Use this if the bootstrap itself fails or if "Reset apps environment" didn't help. This may take a few minutes.

**Where to find these buttons:**

- **Before connecting** (Finding Robot screen): click the ⚙️ icon in the top-right corner. A menu appears under "Local environment (USB & Sim)" with "Reset apps environment" and the full reset option.
- **Once connected** (USB / Simulation mode): open the Settings overlay and go to the "Environment" section, which contains the "Reset Apps Environment" and "Full Environment Reset" buttons.

After a full reset, the desktop app will re-run the bootstrap on next launch.

</details>


<details><summary><strong>Motors related issues</strong></summary>

This concerns issues like:  
- Motors blinking red or not responding/moving.
- Motors showing errors like "Overload Error"
- Missing motors: "No motor found on port", "Missing motor", etc.  

If you have any of the following symptoms, please refer to the [Motors diagnosis and troubleshooting guide](./troubleshooting/motors_diagnosis.md) for detailed steps to diagnose and fix motor-related issues.  

Using the Reachy Mini Testbench app will help you identify and resolve these problems effectively.

</details>

<details>
<summary><strong>Electrical Shock Error </strong></summary>

An electrical shock error on Dynamixel motors means there is either an issue with the power supply, or a short circuit somewhere.
Please check if any cable is damaged, from the foot PCB to the head. Especially the followings cables:  
- Power Cable (black & red) 
- 3-wires cables for motors (300mm, 200mm, 100mm and 40mm)

It can also be the same issue as "Motor blinking red or Overload Error" described above.

</details>

<details>
<summary><strong>Microphone not working</strong></summary>

If you have one of the following symptoms:
- Audio recording not working / returns silence
- Audio recording returning zeros

You may have plugged the microphone cable upside down.
- If your cable is white and blue, please check again the assembly instruction to be sure the blue side is up.
- If your cable is black, check that the side with the writing "Main Board" is up (see picture below).
![mic_cable](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/black_fpc_cable.png)


If your cable is plugged properly and you still have issues, it is likely that the FPC cable of the microphone is damaged. Please refer to the tutorial [How to change the FPC cable of the microphone of Reachy Mini?](./troubleshooting/change_mic_fpc_cable.md) to fix this issue.

</details>


<details>

<summary><strong>Low audio volume</strong></summary>

- Update your robot to version 1.2.3 or later

For more details, see the documentation:  
[Getting Started](./platforms/reachy_mini/get_started.md)

- Update the firmware to version 2.1.4 or later. Run the [update script](https://github.com/pollen-robotics/reachy_mini/tree/main/src/reachy_mini/assets/firmware/update.sh).

</details>

<details>
<summary><strong>Permission errors</strong></summary>

- Update your robot to version 1.2.3 or later  
- Reboot the robot

</details>

<details>
<summary><strong>An antenna appears rotated by 90° or 180°</strong></summary>

This is a manufacturing issue.

It is easy to fix by following this guide:  
[Antenna repositioning guide](https://drive.google.com/file/d/1FsmNpwELuXUbdhGHDMjG_CNpYXOMtR7A/view?usp=drive_link)

</details>

<details>
<summary><strong>A motor is shaky</strong></summary>

**Antennas shaking**

This is the most common case. The antennas (motors 17 and 18) tend to shake when set to their vertical position (0°). At this angle, the gearbox backlash puts the motor in an unstable equilibrium — like an inverted pendulum. The motor constantly tries to correct its position around a point where friction is very low, which causes the oscillation.

The simplest fix is to offset the antennas by a few degrees (typically 10° is enough). This lets gravity apply a small bias that takes up the mechanical play in one direction, eliminating the shaking.

This is now the default behavior in Reachy Mini — see [PR #952](https://github.com/pollen-robotics/reachy_mini/pull/952) for details.

**Tuning PID values**

Another option is to [tune PID Control values](https://github.com/pollen-robotics/reachy_mini/tree/main/src/reachy_mini/assets/config/hardware_config.yaml#L66C1-L67C1). The optimal values may vary between robot units, as tiny differences in friction from manufacturing are enough to change the behavior.

You can try first to reduce P to 180 on motors 10 (foot), 17 and 18 (antennas).
If it doesn't help, you can also try to increase D to 10 on the same motors.

</details>

<details>
<summary><strong>Head makes squeaking or friction noises during movement</strong></summary>

If you hear high-pitched squeaking or friction noises when the robot's head moves, the spherical joints (ball joints) on the Stewart platform rods likely need maintenance. You may also notice dark dust or residue around the connecting rods.

This is normal wear over time. Follow the [Spherical Joints Maintenance guide](./troubleshooting/spherical_joints_maintenance.md) to clean and re-grease the joints.

</details>

<details>
<summary><strong>Image is dark on the Lite version</strong></summary>

**➡️ Quick Fix: Adjust Exposure Time in Camera Settings**

To fix a dark image, enable auto-exposure or manually increase the exposure time using a camera control application. These applications provide an intuitive interface for adjusting exposure and other camera parameters.

**Recommended Applications:**

- **macOS:** [CameraController](https://github.com/itaybre/CameraController) - Open-source GUI application for USB camera control
- **Linux:** qv4l2 - Qt-based GUI application for V4L2 camera control
  - Install: `sudo apt install qv4l2`
- **Windows:** [Webcam Settings](https://www.softpedia.com/get/Internet/WebCam/Webcam-Settings-Tool.shtml) or [ManyCam](https://manycam.com/) for advanced camera control

These applications allow you to adjust exposure time, brightness, and other camera parameters through an intuitive graphical interface.

---

**➡️ Advanced: Using libuvc for In-Depth Camera Control**

For advanced users who want precise control over camera parameters, you can use libuvc-based command-line utilities. These tools provide low-level access to all UVC camera controls. 

To fix the darkness issue specifically, set `auto-exposure-priority=1` using these command-line tools.

**Command-Line Tools by Platform:**

- **macOS:** [uvc-util](https://github.com/jtfrey/uvc-util)

- **Linux:** [v4l2-ctl](https://manpages.debian.org/testing/v4l-utils/v4l2-ctl.1.en.html)
  - Install: `sudo apt install v4l-utils`

- **Windows:** Windows does not have a direct equivalent.

**Note:** These command-line tools require technical knowledge and access to the camera parameters may vary depending on the selected tool. Use `--help` and list available controls before making any changes.

</details>

<details>
<summary><strong>A part is missing in my package</strong></summary>

Be sure to unpack everything first. Some parts are pre-assembled (e.g the bottom head part is already placed in the back head part).

![head_parts](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/head_parts.jpg)

Then, check the assembly guide's parts list to see if you really miss a part:
If you are 100% sure you miss a part, please contact sales@pollen-robotics.com with a picture of all the parts you have and order number or invoice number.  
You can also find [stl files](https://github.com/pollen-robotics/reachy_mini/tree/main/src/reachy_mini/descriptions/reachy_mini/mjcf/assets) to print it by yourself in the meantime.
</details>


<details>
<summary><strong>Can't connect to my Wireless Reachy Mini using a USB-C cable</strong></summary>

Wireless units do not expose the robot over USB the way the Lite version does, so plugging a USB-C cable into your laptop will not give you a working connection.  
Instead:

- Join the robot to your Wi-Fi network and use the SDK client on your laptop to control it remotely.
- If you want to run code directly on the embedded Raspberry Pi, SSH in and execute your scripts there (this is what Reachy Mini Control does after you publish/install an app).
- For a tethered link, use a USB-C-to-Ethernet adapter plus an Ethernet cable—this simply replaces Wi-Fi with wired Ethernet.

</details>

<details>
<summary><strong>Wireless Acces point doesn't show up - RPI doesn't boot (no hotspot, no Bluetooth, no motor sound)</strong></summary>
This can happen even when the light on the base is on. First, make sure the 7V-5A power supply is plugged in.

There is a switch on the board in the head that needs to be in a given position. And if it's not, the AP doesn't show. It's possible that this switch was moved during assembly or maybe even a factory mistake.
Please check that the switch is on the "debug" and not on "download" position. See the picture below:

![switch_position](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/wireless_switch.png)

If this switch is in the right position and you still can't see the AP, look at the board in the head: are any of its LEDs lit?

- **No LED lit:** the head board gets no power. Check the power cable running from the base up to the head: it can come loose in the base if the cables are routed too tightly. Reseat it.
- **An LED is lit:** the board is powered, but the Raspberry Pi doesn't boot. You may need to re-flash the Raspberry Pi's iso, following the [reflash the RPI Iso tutorial](./platforms/reachy_mini/reflash_the_rpi_ISO.md).

</details>

## 🚀 Getting Started & Assembly

<details>
<summary><strong>How long does assembly usually take?</strong></summary>

Most testers report between **1.5 and 2 hours**. It can take up to 4 hours depending on your experience level.

</details>

<details>
<summary><strong>Are there any difficult steps during assembly?</strong></summary>

Not really, testers describe it as **fun, simple, and satisfying**. Basic tools and patience are enough. C**able routing** and **torqueing parts correctly** are the trickiest elements. When you buy a Reachy Mini Lite or Wireless, it comes with a printed user guide, and you also have access to a video and the Digital guide.
Video for Reachy Mini [BETA](https://www.youtube.com/watch?v=_r0cHySFbeY), LITE, WIRELESS

Digital Assembly Guide for Reachy Mini [BETA](https://huggingface.co/spaces/pollen-robotics/Reachy_Mini_Assembly_Guide), LITE, WIRELESS

</details>

<details>
<summary><strong>I have 2 cables and a few screws left after finishing the assembly. Is this normal?</strong></summary>

Yes, this is completely normal.  
We intentionally include spare cables and screws in the kit in case some parts are damaged or lost during assembly.

You do not need to install them.

</details>

<details>
<summary><strong>My Reachy Mini doesn’t move on first startup. What should I check?</strong></summary>

* **Power Supply:** Ensure the 7V-5A power supply is plugged in. The USB connection is not enough to power the motors.
* **Cables:** Check that all cables are fully inserted. Loose power cables are a common cause of "motor not responding" errors.
* **Troubleshooting Section:** See the Essential Troubleshooting section at the top of this page.

</details>

<details>
<summary><strong>The app can't finish the setup or connect, but my Reachy Mini Wireless is on Wi-Fi</strong></summary>

A setup that fails in the app ("Can't reach", "Something went wrong", no robot in the list) is not always a network problem: the robot software (the daemon) may be running but in an error state, for example because it can't find the motors. The app's daemon logs may not show this error.

Check the daemon status from a computer or phone on the same network: open `http://<robot IP>:8000/api/daemon/status` (the IP address works when `reachy-mini.local` doesn't resolve).

If `"state"` is `"error"` and the `"error"` field says that no motors were detected (for example "No motors detected. Check if the power supply is connected and turned on!"), the problem is the motors, not the network:

* **Power supply:** check that it is plugged in and the robot is switched on.
* **Motor LEDs:** at power-on, look through the gap between the head and the body, where the rods are visible. Each motor's LED blinks red once. This only means the motors get power, not that the robot can talk to them.
* **Cables:** check the connections in the head and in the foot (remove the black base to reach them). Cables often come loose after the first assembly when they are routed too tightly.

Then restart the robot and check the status again. If some motors are still missing, see the [Motors diagnosis and troubleshooting guide](./troubleshooting/motors_diagnosis.md).

</details>

<details>
<summary><strong>Do I need to start the daemon manually?</strong></summary>

**NO** 

- With Reachy Mini (Wireless), the daemon is already running on the embedded Raspberry Pi.
- With Reachy Mini Lite, you can use [the desktop app](./platforms/reachy_mini_lite/get_started.md).
- If the desktop app doesn't work on your system (e.g., ARM64, unusual distributions), you can [install and use the Python SDK](./SDK/installation.md) directly - it's a fully supported alternative!

</details>



## 🔌 Connection & Reachy Mini Control

<details>
<summary><strong>Can I use the mobile app with a Reachy Mini Lite?</strong></summary>

Yes, through **Reachy Mini Control** running on the computer the Lite is plugged into. See [Using Reachy Mini Lite: from your phone](./platforms/reachy_mini_lite/usage.md#3-from-your-phone).

If the Lite doesn't show up in the app, check that Reachy Mini Control is still running and connected to the robot, and that both apps are signed in with the same Hugging Face account.

</details>

<details>
<summary><strong>How do I connect the robot to Wi-Fi?</strong></summary>

The easiest way is the mobile app: tap **Set up a new Reachy**, it connects the robot to Wi-Fi over Bluetooth. See [Mobile app: getting started](./platforms/mobile_app/get_started.md). To move an already set up robot to another network, use **Change Wi-Fi network** in the [Bluetooth tools](./platforms/mobile_app/bluetooth_tools.md).

Without a phone, see the [Reachy Mini Wireless guide](./platforms/reachy_mini/get_started.md).

</details>

<details>
<summary><strong>How do I reset the Wi-Fi hotspot?</strong></summary>

If you need to reset the robot's Wi-Fi hotspot (for example, if you can't connect or want to change the network), the easiest way is the mobile app's [Bluetooth tools](./platforms/mobile_app/bluetooth_tools.md): **Switch to hotspot mode**, or **Forget all Wi-Fi networks** to make the robot drop every saved network.

Without the mobile app, follow the [Wi-Fi Reset Guide](./platforms/reachy_mini/reset.md).

</details>

<details>
<summary><strong>The Bluetooth PIN from the serial number label doesn't work</strong></summary>

The PIN is the last 5 digits of the serial number. If hardware was replaced, the label may no longer match. Read the real serial number on the robot over SSH:

```bash
dfu-util -l
```

Use the `serial` field of the `Reachy Mini Audio DFU` lines, e.g. `serial="xxxxxxxx12345"` gives the PIN `12345`. Enter it in the mobile app's [Bluetooth tools](./platforms/mobile_app/bluetooth_tools.md), or see the [Wi-Fi Reset Guide](./platforms/reachy_mini/reset.md) for the other Bluetooth tools.

</details>

<details>
<summary><strong>Does the robot have a Web API?</strong></summary>

Yes. The daemon provides a REST API (FastAPI) and WebSocket support. The daemon host is `localhost:8000` on Lite (daemon on your machine) and `reachy-mini.local:8000` (or the robot's IP) on Wireless.
* **Docs:** `http://<host>:8000/docs` (available when daemon is running).
* **Features:** Get state, Move joints, Control daemon.

You can use the API to control the robot and get its state and even control the daemon itself. The API is implemented using [FastAPI](https://fastapi.tiangolo.com/) and [pydantic](https://docs.pydantic.dev/latest/) models.

It should provide you all the necessary endpoints to interact with the robot, including:

- Getting the state of the robot (joints positions, motor status, etc.)
- Moving the robot's joints or setting specific poses

The API is documented using OpenAPI, and you can access all available routes and test them at `http://<host>:8000/docs` (`localhost` on Lite, `reachy-mini.local` or the robot's IP on Wireless) when the daemon is running. You can also access the raw OpenAPI schema at `http://<host>:8000/openapi.json`.

This can be useful if you want to generate client code for your preferred programming language or framework, connect it to your AI application, or even to create your MCP server.

**WebSocket support**

The API also supports WebSocket connections for real-time updates. For instance, you can subscribe to joint state updates:

```
// Daemon host: "localhost:8000" on Lite, "reachy-mini.local:8000" on Wireless.
const HOST = "localhost:8000";
let ws = new WebSocket(`ws://${HOST}/api/state/ws/full`);

ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    console.log(data);
};
```

</details>

<details>
<summary><strong>Why do I need a virtual environment (.venv)?</strong></summary>

Helps prevent package conflicts during SDK installation.

</details>

<details>
<summary><strong>reachy-mini.local doesn't resolve</strong></summary>

A wireless unit advertises itself as `reachy-mini.local` via mDNS. This works on most home and office networks, but may fail on some enterprise, conference, or hotel networks.

If `reachy-mini.local` doesn't resolve:
- Check your router's DHCP client list for the robot's IP address.
- Use the Reachy Mini Control app — it can discover the robot on the local network.
- As a last resort, scan the subnet:
```bash
for i in $(seq 1 254); do
  curl -sf --connect-timeout 0.3 "http://192.168.1.${i}:8000/api/daemon/status" > /dev/null 2>&1 && echo "Found: 192.168.1.${i}"
done
```
Adjust the `192.168.1.` prefix to match your network.

</details>

<details>
<summary><strong>Robot and computer can't communicate on conference/hotel WiFi</strong></summary>

Many conference and hotel WiFi networks enable **client isolation**, which prevents devices on the same network from communicating with each other. Symptoms: both devices are connected to WiFi, both have IP addresses on the same subnet, but they cannot reach each other's HTTP endpoints.

**Workaround:** Use a mobile phone hotspot. Connect both the robot and your computer to the hotspot. This provides a simple network where devices can see each other.

Alternatively, use a USB-C-to-Ethernet adapter and an Ethernet cable to connect directly to the robot (Wireless version).

**The robot joined such a network and is now unreachable** (it rejoins it at every boot and the `reachy-mini-ap` hotspot never comes back): use **Forget all Wi-Fi networks** in the mobile app's [Bluetooth tools](./platforms/mobile_app/bluetooth_tools.md), then set it up again on another network.

</details>

<details>
<summary><strong>How to access to HuggingFace services from China?</strong></summary>

You can use this mirror : https://hf-mirror.com/

You will need to set the following environment variable :
```bash
export HF_ENDPOINT=https://hf-mirror.com/
```

Note that you may also need to use mirrors to reach services like PyPI and GitHub.

</details>

<details>
<summary><strong>How to use Reachy Mini behind an HTTP proxy?</strong></summary>

Reachy Mini honours the standard proxy environment variables for all of its
outgoing HTTP(S) traffic — Hugging Face authentication, the app store listing,
app installs and updates, and the WebRTC signaling server:

```bash
export HTTP_PROXY=http://proxy.example.com:3128
export HTTPS_PROXY=http://proxy.example.com:3128
export NO_PROXY=localhost,127.0.0.1,reachy-mini.local
```

Keep local addresses in `NO_PROXY` so the daemon API (used by Reachy Mini
Control) and mDNS discovery stay reachable without going through the proxy.

For the Wireless version the variables must be visible to the daemon service,
not just to your shell. Add them to the unit and restart it:

```bash
sudo systemctl edit reachy-mini-daemon
```

Add the following, then save:

```
[Service]
Environment="HTTP_PROXY=http://proxy.example.com:3128"
Environment="HTTPS_PROXY=http://proxy.example.com:3128"
Environment="NO_PROXY=localhost,127.0.0.1,reachy-mini.local"
```

```bash
sudo systemctl restart reachy-mini-daemon
```

Known limitations:

- Only unauthenticated HTTP proxies are covered by our tests. A proxy needing
  credentials (`http://user:password@host:port`) is passed straight through to
  the underlying client and is not exercised in CI.
- SOCKS proxies are not supported, and proxy URLs must be plain
  `http://` (HTTPS is tunnelled through them); an `https://` proxy URL is
  ignored with a warning.
- `ALL_PROXY` is not honoured — set `HTTP_PROXY` and `HTTPS_PROXY`
  explicitly. (`requests`-based calls would fall back to `ALL_PROXY`, the
  daemon's aiohttp calls never have.)
- `~/.netrc` is never consulted for these calls: the proxy is resolved
  explicitly per request, so a developer netrc cannot break or alter the
  daemon's authenticated Hugging Face / central requests.
- Apps run in their own processes and inherit the daemon environment, but an
  app making its own network calls is responsible for honouring the proxy
  itself.

</details>

<details>
<summary><strong>How to make the conversation app work in China?</strong></summary>

Reachy Mini conversation app relies on OpenAI gpt-realtime API, which might be inaccessible from China.

The best workaround at the moment is to set up a VPN on your machine (Lite version), on the robot (Wireless version), or directly on your router.

When configuring the VPN routing rules:

1) Route traffic through the VPN except for local network traffic, so the device remains accessible from your local network.

You should whitelist:
- Your local LAN IP range (for example 192.168.0.0/16, 192.168.1.0/24, etc., depending on your network setup).
- The following ports:
  - 22 (SSH)
  - 8000 (Reachy Mini daemon)
  - 5353 TCP/UDP (mDNS / local discovery)

This ensures the robot remains reachable and discoverable locally, and mDNS (`reachy-mini.local`) should continue to work on the network.

2) If your VPN supports selective routing, a better approach is to route only the required external services through the VPN, instead of tunneling all HTTPS traffic.

If possible, configure the VPN to be used only for `huggingface.co` and `api.openai.com`.

This minimizes network side effects and keeps local services functioning normally.

For the Wireless version, once the VPN is configured on the robot, restart the daemon for the changes to take effect:
```
sudo systemctl restart reachy-mini-daemon
```
To verify the robot is reachable from a device on the same network, you can run:
```
ping reachy-mini.local
```

_Approaches based on open weight models are in the works, stay tuned!_

</details>


## 🤖 Hardware, Motors & Limits

<details>
<summary><strong>Where can I find more information about hardware?</strong></summary>

Refer to the [Reachy Mini Hardware page](./platforms/reachy_mini/hardware.md) for detailed information about the robot's hardware components.

</details>

<details>
<summary><strong>What are the safety limits (Head & Body)?</strong></summary>

If you command a pose outside these limits, the robot will automatically clamp to the nearest safe pose.

* **Body Yaw:** [-180°, 180°].
* **Head Pitch/Roll:** [-40°, 40°].
* **Head Yaw:** [-180°, 180°].
* **Combined Limit:** The difference between `body_yaw` and `head_yaw` must be within **[-65°, 65°]**.

</details>

<details>
<summary><strong>Why are the motors "limp" or "stiff"? (Compliancy)</strong></summary>

* **`enable_motors()`**: Motors **ON** (Stiff). Robot holds position.
* **`disable_motors()`**: Motors **OFF** (Limp). You can move it by hand.
* **`make_motors_compliant()`**: Motors **ON but Soft**. Useful for teaching-by-demonstration.

</details>

<details>
<summary><strong>How do I access to motors' parameters?</strong></summary>

1. You can refer scanning the motors using the [scan_motors.py script](https://github.com/pollen-robotics/reachy_mini/tree/main/src/reachy_mini/tools/scan_motors.py).

- If your robot is Lite, you can run the script directly on your computer:
```bash
python -m reachy_mini.tools.scan_motors
```
- If your robot is Wireless, ssh into the robot:
```bash
ssh pollen@reachy-mini.local
```
- Activate the venv:
```bash
source /venvs/mini_daemon/bin/activate
```
- And run the script (motors must be powered on for this!):
```bash
python -m reachy_mini.tools.scan_motors --wireless
```
- It should print the list of detected motors. You should have all motors on baudrate 1000000, with the following IDs: 10,11, 12, 13, 14, 15,17, 18. If some are missing, check the cables again. If there is a motor with a different ID or baudrate, please contact support.

Example of the right output:
```
Trying baudrate: 9600
No motors found at baudrate 9600
Trying baudrate: 57600
No motors found at baudrate 57600
Trying baudrate: 115200
No motors found at baudrate 115200
Trying baudrate: 1000000
Found motors at baudrate 1000000: [10, 11,12,13, 14, 15, 16, 17, 18]
```
2. Lite: You can also use the Dynamixel Wizard to read motors parameters. Follow the guide [here](./platforms/reachy_mini_lite/wizard.md). 

</details>

<details>
<summary><strong>Motors stop responding after a while.</strong></summary>

* Check the power supply connection.
* Motors might have entered thermal protection mode (overheating). Turn off and on again.
* Updating the SDK (`pip install -U reachy-mini`) has solved this for some users.
* If the motor's led blinks red, see the "Motor blinking red or Overload Error" section in the Essential Troubleshooting above.

</details>

<details>
<summary><strong>Does the battery has safety features?</strong></summary>
Wireless includes a proper battery charger.  
The battery integrates a BMS with a temperature sensor too.

</details>

<details>
<summary><strong>How do I see the battery left?</strong></summary>
We do not have the possibility to check the battery status, that's a known limitation of the design.  

We only have the led indication for "low battery" when it's time to charge it. (green -> orange -> red)

</details>

<details>
<summary><strong>How to remove the battery</strong></summary>

- Check that the green led is not on first.
- Remove the 3x screws at the bottom and take out the foot a little bit.
![remove_foot](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/remove_foot.png)
- Unplug the indicated connector (red arrow) to be able to remove the battery. There should be some double-sided tape that maintain the battery in place, so it can be a bit hard to remove.
![battery_location](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/battery_connector.png)
- When you'll re-assemble it, do these step again in reverse order. Just be careful not to pinch any cable.

</details>

<details>
<summary><strong>The head may touch the body during some official motions</strong></summary>

This behavior is expected and not a hardware or software bug.  
However, since it can be confusing, we will update those motions to avoid this contact.

</details>

<details>
<summary><strong>Can I modify the appearance (Skins/CAD)?</strong></summary>

* **CAD:** The full STEP files havenot been released yet, but we plan to release them in the future. In the meantime, you can find some STL files in the [assets folder](https://github.com/pollen-robotics/reachy_mini/tree/main/src/reachy_mini/descriptions/reachy_mini/mjcf/assets) of the repository.
* **Skins:** Yes, the community has created custom builds. Some "skin" STEP files have been shared on discord, on the channel ["Pimp my Reachy Mini"](https://discord.com/channels/519098054377340948/1453340883775651861).

</details>

<details> <summary><strong>My mic flat cable is broken</strong></summary> 

The specifications of the microphone's cable are as follows:  
- FFC/FPC flat flexible cable
- 12 pins
- 0.5mm spacing
- Type A (connectors on the same side)
- 15mm length

Here are a few references if you are looking for a replacement for your microphone cable:  
- [Amazon](https://www.amazon.fr/dp/B09TR4X1BP?ref=cm_sw_r_cso_cp_apan_dp_1NV8C5T7V97Z78X6J80Z&ref_=cm_sw_r_cso_cp_apan_dp_1NV8C5T7V97Z78X6J80Z&social_share=cm_sw_r_cso_cp_apan_dp_1NV8C5T7V97Z78X6J80Z)
- [Farnell](https://fr.farnell.com/molex/15020-0127/cordon-ffc-12-cond-152mm-blanc/dp/3862090)

</details>


## 🐍 SDK, Apps & Programming

<details>
<summary><strong>How do I connect from Python?</strong></summary>

Use the `ReachyMini` class.

```python
from reachy_mini import ReachyMini

with ReachyMini() as mini:
    # Your code here
    print(mini.state)
```

</details>

<details>
<summary><strong>How do I create a new App?</strong></summary>

Use the app assistant CLI:

```bash
reachy-mini-app-assistant create my_app_name /path/to/destination --publish
```

See the full guide: [Building & Publishing Apps](./SDK/apps.md) — covers app structure, testing, publishing, debugging, and deployment.

</details>

<details>
<summary><strong>My app crashes silently or doesn't start</strong></summary>

If your app depends on a package not installed in the environment, it will crash on import with no visible error. Test imports manually:

```bash
# On Wireless
ssh pollen@reachy-mini.local "/venvs/apps_venv/bin/python3 -c 'from my_app.main import MyApp'"

# On Lite / local
python -c "from my_app.main import MyApp"
```

For more debugging tips (viewing logs, common pitfalls), see [Debugging Apps](./SDK/apps.md#debugging-apps).

If *every* app fails the same way while head movements still work, check the camera rather than the app: see "The camera is not detected" below.

</details>

<details><summary><strong>Is installing apps directly from Reachy Mini Control supported?</strong></summary>

Sure! You can install apps directly from Reachy Mini Control if they’re native, or add them to your favourites if they’re web-based.

</details>

<details>
<summary><strong>All apps installations fail on Windows !</strong></summary>

It might be related to unsufficient rights to create symlinks in Windows. You can set the environment variable `HF_HUB_DISABLE_SYMLINKS_WARNING` to 1 to remove the warnings that cause the failure.

In a terminal, run :
```powershell
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
```

</details>

<details>
<summary><strong>Installing apps from Hugging Face fails.</strong></summary>

Update your SDK. Early versions had a bug with Space installation.

```bash
pip install -U reachy-mini
```

</details>

<details>
<summary><strong>Is there a Simulation mode?</strong></summary>

Yes, via MuJoCo. It is still a work in progress, but you can run code with the `--sim` flag or `ReachyMini(media_backend="no_media")` if just testing logic without physics.

</details>

<details>
<summary><strong>How do I debug an app on the Wireless?</strong></summary>

SSH into the embedded computer, clone (or copy) your app, and run it manually. This reproduces what Reachy Mini Control does when launching your app.

```bash
ssh pollen@reachy-mini.local
# password: root
cd your_app_name
python your_app_name/main.py
```

Your GUI will open at the usual address (for example, `http://reachy-mini.local:8042`).

</details>

<details>
<summary><strong>The Web App can't connect to my Reachy</strong></summary>

Make sure that your Reachy is logged in to your HF account using the desktop app. Make sure there is no other web app connected to it. You may want to restart your browser or clear your cache.

</details>


## 🕹️ Moving the Robot

<details>
<summary><strong>How do I move the head?</strong></summary>

Use `goto_target` with `create_head_pose`:

```python
from reachy_mini.utils import create_head_pose

# ... inside with ReachyMini() as mini:
mini.goto_target(head=create_head_pose(yaw=-10, pitch=20))
```

</details>

<details>
<summary><strong>What is the difference between `goto_target` and `set_target`?</strong></summary>

* **`goto_target`**: **Smooth**. Interpolates motion over time (default 0.5s). Best for gestures.
* **`set_target`**: **Instant**. Sets the target immediately. Best for high-frequency control (teleoperation, mathematical trajectories).

</details>

<details>
<summary><strong>How do I record and replay moves?</strong></summary>

**Recording:**
Call `start_recording()` and `stop_recording()` around your control loop.

```python
mini.start_recording()
# ... move robot ...
move = mini.stop_recording()
```

**Replaying:**
Use the `RecordedMoves` class to load moves from the [Hugging Face library](https://github.com/pollen-robotics/reachy_mini_dances_library).

```python
mini.play_move(recorded_moves.get("dance_1"))
```

</details>

<details>
<summary><strong>My robot's move look shaky. Is the control loop running correctly?</strong></summary>

You can check that the motor control loop runs correctly by checking the daemon status:
- via the SDK
```python
mini = ReachyMini()
print(mini.client.get_status())
```
- via the REST API at `http://localhost:8000/docs` on a Lite and `http://reachy-mini.local:8000/docs` for the Wireless (look for `/api/daemon/status` endpoint)

You should see values around 50Hz (~20ms period): 
```python
{
  ...
"motor_controller": "ControlLoopStats(period=~19.99ms, read_dt=~1.94 ms, write_dt=~0.19 ms)"
  ...
}
```

If the period is much higher than 20ms, it means the control loop is not running fast enough. This can be due to:
- Heavy CPU load on the computer (eg. other apps using too much CPU).
- (only for lite) high USB latency (try configuring your serial port).

</details>

<details>
<summary><strong>My robot doesn't move and no error is reported</strong></summary>

If motion commands are accepted but nothing happens, the motors are most likely disabled. With torque off the daemon still accepts every command, reports success, and keeps its control loop running at 50Hz with no errors, so nothing indicates that the robot is not moving.

Two common situations leave the motors disabled:
- The robot is asleep and limp after an app has stopped, or after the daemon has just started.
- `wake_up()` was called on its own. It plays the wake up pose, emote and sound, but it does not enable torque.

Check the current mode:
- via the SDK
```python
mini = ReachyMini()
print(mini.client.get_status().backend_status.motor_control_mode)
```
- via the REST API, in the `backend_status` field of the `/api/daemon/status` endpoint

If it reads `MotorControlMode.Disabled`, enable the motors before moving the robot:

```python
mini.enable_motors()
mini.wake_up()
```

Note that a limp robot keeps its head down in the sleep position, close to the body. The camera then faces the inside of the shell and returns a dark, almost uniform image with exposure and gain at their maximum, which is easy to mistake for a broken camera. Check that the head is really up before investigating the camera.

The **Why are the motors "limp" or "stiff"? (Compliancy)** entry above describes the different motor modes.

</details>



## 👁️ Vision & Audio

<details>
<summary><strong>Volume is too low (Linux)</strong></summary>

1.  Run `alsamixer`.
2.  Set **PCM1** to 100%.
3.  Use **PCM,0** to adjust the global volume.

To make it permanent:
```bash
CARD=$(aplay -l | grep -i "Reachy Mini Audio" | head -n1 | sed -n 's/^card \([0-9]*\):.*/\1/p')
amixer -c "$CARD" set PCM,1 100%
sudo alsactl store "$CARD"
```

This is a [known issue](https://www.xmos.com/documentation/XM-014888-PC/html/modules/fwk_xvf/doc/user_guide/02_setting_up_the_hardware.html#low-volume-of-playback-audio-on-linux-for-project-ua) of the XVF3800 based sound card.

</details>

<details>
<summary><strong>The sound quality is not great / the speaker sounds "boxy".</strong></summary>

The daemon already applies a default equalizer to compensate for the head shell's acoustic coloration. If the sound still isn't to your liking, the per-band gains can be tuned — or the EQ disabled — via the `speaker_eq_gains` entry in the daemon config file. See [Advanced Media Controls → Speaker equalization](platforms/reachy_mini/media_advanced_controls.md#speaker-equalization).

</details>

<details>
<summary><strong>How do I get camera frames?</strong></summary>

Use the `media` object.

```python
with ReachyMini() as mini:
    frame = mini.media.get_frame()
    # Returns a numpy array (BGR format, compatible with OpenCV)
```

</details>

<details>
<summary><strong>How do I use the Microphone / Speaker?</strong></summary>

```python
# Get audio 
sample = mini.media.get_audio_sample()

# Play audio
mini.media.push_audio_sample(numpy_chunk)
```

</details>

<details>
<summary><strong>Can I get the raw microphone output?</strong></summary>

Yes — install the [6-channel firmware](https://github.com/pollen-robotics/reachy_mini/tree/main/src/reachy_mini/assets/firmware).

</details>

<details>
<summary><strong>How do I make Reachy look at something?</strong></summary>

* **2D (Image):** `mini.look_at_image(x, y)` - (0,0 is top-left).
* **3D (World):** `mini.look_at_world(x, y, z)` - Coordinates in robot frame.

</details>

<details>
<summary><strong>Face tracking feels slow.</strong></summary>

Performance relies heavily on lighting conditions. Ensure the face is well-lit. The LOCAL backend (GStreamer IPC) provides the lowest latency for on-device applications.

</details>

<details>
<summary><strong>The camera can't focus.</strong></summary>

When running the [look_at example](https://huggingface.co/docs/reachy_mini/examples/look_at), it's easy to see whether the camera is focusing by putting your hand in front of it. If it isn't, the camera may be physically blocked. It is held to the black part by 4 screws — loosen them very slightly, about 1/8 of a turn.

![camera_focus](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/troubleshooting_screw_focus_camera.png)

</details>

<details>
<summary><strong>The camera is not detected (and every app fails to start)</strong></summary>

Head and body movements work, but every app fails to start, often with a refused connection rather than any error mentioning the camera. On a Wireless, the mobile app and the web apps also stay at "Establishing the WebRTC session", then show "Connection interrupted". In the daemon log (`journalctl -u reachy-mini-daemon`), each attempt shows `Received session request`, then `Session ended from central` a few seconds later, and never `Starting local session`: the robot only accepts a session once its camera and audio stream is running. The daemon needs the camera at startup, so a camera that is not seen takes the whole media stack down with it.

Check the camera ribbon cable first: that it is fully seated at both ends, and that it is the right way up. Same rule as the microphone cable — the blue side up, or the side with "Main Board" written on it up. Power the robot off before reseating it, then power it back on.

To confirm on a Wireless:

```bash
rpicam-hello --list-cameras     # lists imx708_wide when the camera is seen
dmesg | grep "camera module ID" # one line per detected sensor
```

A healthy robot prints something like `imx708 0-001a: camera module ID 0x0302`. If neither command reports a sensor, the camera is really not seen and the cable is the first suspect.

> **💡 Note:** a `failed to read chip id 708, with error -5` line in `dmesg` is **normal** and not a symptom. The CM4 exposes two CSI ports and Reachy Mini only uses one, so the unused port always fails to probe at boot. Only the absence of a `camera module ID` line means the camera is missing.

</details>

<details>
<summary><strong>How do I check that the sound system is working?</strong></summary>

### Reachy Mini Lite Version

The easiest way to test the Lite version is to directly use the *Pollen Robotics Reachy Mini Audio* device from your computer to verify proper functionality.

### Reachy Mini Wireless Version

For the Wireless version, you can use the following GStreamer commands to test audio recording and playback:

In the case of the wireless version, you may use the following commands:
```bash
# record a sound
gst-launch-1.0 -e alsasrc device="reachymini_audio_src" ! audioconvert ! audioresample ! wavenc ! filesink location="test.wav"
# playback the recording
gst-launch-1.0 filesrc location=test.wav ! wavparse ! audioconvert ! alsasink device=reachymini_audio_sink
#playback a test sound (pink noise)
gst-launch-1.0 audiotestsrc wave="pink-noise" ! audioconvert ! audioresample ! alsasink device="reachymini_audio_sink"
```

**Advanced Testing:**
You can play back a sound while recording simultaneously to test the echo cancellation performance. This helps verify that the microphone array is properly processing audio and canceling echo from the speakers.

**Troubleshooting Tips:**
- Ensure the `.asoundrc` file exists in the home directory
- Check that the microphone is detected: `arecord -l`
- Check that the speaker is detected: `aplay -l`
- If audio-board configuration fails with `No Reachy Mini Audio USB device found!`,
  run the SDK code on the machine that has the ReSpeaker audio board connected.
  For Lite this is your computer; for Wireless this is the robot itself.

</details>



## 🔧 Specific Error Messages & Fixes

<details>
<summary><strong>Motor '<name>' hardware errors: ['Input Voltage Error']</strong></summary>
We are using a higher voltage on Reachy Mini, it's on purpose :)

</details>

<details>
<summary><strong>Warning: "Circular buffer overrun" (Simulation/Mujoco)</strong></summary>

This appears if you connect to the robot but don't consume the video frames, causing the buffer to fill up.
* **Fix:** If you don't need video, initialize with `ReachyMini(media_backend="no_media")`.

</details>

<details>
<summary><strong>Conversation app crashes on launch after update (custom profile)</strong></summary>

If you created a custom profile for the Conversation app on an older version and the app now exits immediately after updating, the app is looking for the profile at a path that no longer exists — the default profile location changed in a recent release.

**Symptoms** — the logs end with a `SystemExit: 1` raised from `prompts.py`, e.g.:
```
File ".../reachy_mini_conversation_app/prompts.py", line 88, in get_session_instructions
    sys.exit(1)
SystemExit: 1
```

**Fix (recommended):** From the Reachy Mini Control desktop app, click **Reset apps environment** (see "Bootstrap or update fails / Python environment issues" above). Apps will need to be reinstalled afterwards.

**Alternative (advanced):** SSH into the robot (Wireless: `ssh pollen@reachy-mini.local`) and delete the apps venv directly, then reinstall the Conversation app:
```bash
rm -rf /venvs/apps_venv
```

</details>


<details>
<summary><strong>No Microphone Input / Direction of Arrival (Beta Units)</strong></summary>

* **No Input:** Requires firmware 2.1.3. Run the [update script](https://github.com/pollen-robotics/reachy_mini/tree/main/src/reachy_mini/assets/firmware/update.sh).
* **No Direction:** Requires firmware 2.1.0+.
* Check that the flat flexible cable is intalled the right way (Slides 45-47 of assembly guide).

</details>



## 📦 Shipping & Warranty

<details>
<summary><strong>My package is damaged or missing.</strong></summary>

Contact **Pollen Robotics** team immediately. You can send us an email to sales@pollen-robotics.com with photos of the package, receipt number or invoice number and your full name. We will then check with the transport company and keep you updated.

</details>

<details>
<summary><strong>Refund Policy</strong></summary>

* **Before shipping:** Contact `sales@pollen-robotics.com` for a 100% refund.
* **After shipping:** You have 30 days to return your package. Contact sales (sales@pollen-robotics.com) with proof of delivery and invoice or receipt number. If you have comments / feedback, please let us know, our focus is building a robot the open-source community enjoys building. 

</details>

<details>
<summary><strong>Warranty</strong></summary>

If a part is broken/malfunctioning, Pollen's after-sales team will determine if it is a hardware defect covered by warranty. Then, our manufacturer will provide repair or replacement parts. You can send us an email to sales@pollen-robotics.com with photos of the issue, receipt number or invoice number and your full name.

</details>


## 💬 Still stuck?

If you couldn't find the answer to your issue in this guide, please reach out to us directly!
The Pollen Robotics team and the community are active on Discord to help you troubleshoot specific problems.

👉 **[Join the Pollen Robotics Discord](https://discord.gg/Y7FgMqHsub)**
