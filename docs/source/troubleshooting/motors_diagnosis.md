# Motors diagnosis and troubleshooting guide

This document provides a guide to diagnose and troubleshoot common issues related to the motors of the Reachy Mini robot.

## Reachy Mini Testbench app
To help diagnose motor issues, we have developed the [Reachy Mini Testbench app](https://huggingface.co/spaces/pollen-robotics/reachy_mini_testbench). This app allows you to test individual motors, check their status, and identify potential problems.

You need to install this app using Reachy Mini Control before using it (refer to the [installation guide](https://huggingface.co/docs/reachy_mini/platforms/reachy_mini/usage#2-installation)).

![Reachy Mini Testbench app](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/control-app-testbench.png)

## Motors typical troubleshooting process
If you have any of the following symptoms, please follow the diagnosis steps below.
- Motors blinking red and not responding/moving.
- No error but motors don't respond to commands.
- Motors showing errors like "Overload Error"
- Missing motors: "No motor found on port", "Missing motor", etc.

### Diagnosis
- Power on the robot.
- Open the Reachy Mini Testbench app.
- Do a motor scan by clicking on the "Scan Motors" button.

> Note: the testbench app has two different interfaces depending on the daemon is running or not.  
> To scan and debug the motors, you need to stop the daemon first.
> To turn off the daemon, go in the settings of the desktop app and turn off "motor backend" before running the testbench app.
> ![daemon_off](/docs/assets/daemon_off.png)  

### Possible outcomes

**1. All motors are detected:**  
Then all the motors are physically connected and working.

![All_motors_detected](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/all_motors_found.png) 

If you still have issues, they are maybe not in the right order or with the right configuration.
Please click the "Check all motors" to verify all motor configurations match expected values.

![Check_all_motors](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/check_motor_configuration.png)

=> If anything is not correct, the daemon will reflash all the motors when you restart it.
If everything is correct, but you still have issues, please refer to the verifications below.

**Motors inversion:** If you get "Motor hardware errors: ['Overload Error']" and blinking leds a few seconds after starting the robot **for the first time** and have two motors arm pointing upward.  
It can also look like a crash: on its first wake-up after assembly, the head moves in a burst, then falls limp, and the robot may even drop off the network until it is restarted. The swapped motors push against each other, overload and cut their torque. Run the Testbench before looking at the power supply or the network.

It is VERY likely there are motors not placed in the correct slot, e.g. motor 1 on slot 2.

To confirm it with the Testbench app (daemon off): fold the head by hand into its sleep position, then click "Read Positions". With every motor in its slot, it reads about: Stewart 1 -23°, Stewart 2 58°, Stewart 3 -10°, Stewart 4 9°, Stewart 5 -57°, Stewart 6 13°. The Stewart motors work in pairs (1-2, 3-4, 5-6), so a motor mounted in its partner's slot reads about the partner's value plus or minus 180°. For example, Stewart 1 reading about 238° and Stewart 2 about -203° means motors 1 and 2 are swapped.

![Motors inversion symptom](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/motors_upward.png)

**Check the arm orientation on the motor's horn**:
Remove the faulty motor, then place the arm upward like in the attached picture. Then check if you can see the two line marks aligned as represented:

![Marks_aligned](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/marks_aligned.png)

If they are not, please remove the two screws securing the arm and put it back with the two lines matching.  


**Check the extra length of the usb cable inside the head:**  
If it's too long inside the head, there might be insufficient slack underneath and the head cannot move freely.  
So the motors force too much and can be damaged.

![usb_cable_length](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/usb_cable_length.jpg)

Please let some slack to the usb cable to allow the head to move freely, even to its maximal height position.  



**The body turns about 160° at wake-up and hits the end stop:**

If, at wake-up, the body rotates by a large angle (about 160°) into its end stop, the black body-turning plate may be mounted 180° off relative to the base foot motor (ID 10).

To confirm it with the Testbench app (daemon off), turn the body by hand so it faces forward, then click "Read Positions". Motor 10 should read about 0°. If it reads about ±180°, the plate is 180° off.

To fix it, unfasten the black body-turning plate, turn it 180° relative to the base foot motor (ID 10), and fasten it again. Motor 10 should then read about 0° facing forward, and the body should move smoothly to ±90°.

**A motor feels broken:**

If one of your motors, **blinks red and feels unusually hard to move when turned off** [(example video here)](https://drive.google.com/file/d/1UHTqUcb21aFThqlr2Qcx23VWqvj_y-ly/view?usp=sharing), and you are 100% sure the motor was in the correct slot.

It's probably a broken motor.

First, try to update your robot to the latest software version, then reboot it. This will reflash your motors.
If the issue persists, please contact support.

**The body does not turn over its full range (resistance or blocking):**

If, with torque off, the body (base rotation, motor 10) feels gritty or blocks at certain angles with no visible obstacle:

1. Check whether the cable running from the foot into servo 10 binds at those angles. Turn the body slowly and watch the cable, and give it more slack if it is pulled or pinched.
2. If the cable is not the cause, the only reliable test for mechanical damage is to remove the servo and turn it by hand, without any cable attached. If it still feels gritty or blocks, the servo (gearbox) is damaged.
3. In that case, please contact support.

**2. Some motors are not detected:**.

![Some_motors_missing](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/missing_motors.png)

- Only one motor is missing: Check the physical connection of that motor according to the assembly instructions.  
If you are 100% sure the connection is okay, it can also be a motor not flashed properly. Please refer to the **Flashing issue** section below.

- If motors with successive IDs are missing (e.g., motors 1-2-3, or 4-5-6, or 17-18 are missing), check the physical connections between the power board in the foot and the motors 3 and 4. If the problem occurs on 17-18, check the connexion between "R" motor and the pcb board in the head.

- If **two motors are missing** but the connection is okay, then maybe you got two same motors ID in your kit. Three is very unlikely. Check the "Flashing issue" section below.

- If **all motors are missing**, check the connection of the "F" central motor (ID10). This motor is the first of the chain and if it's not detected, then all the following motors will not be detected too.
This motor must be connected to the foot with a 100mm cable and to the head with a 300mm cable. Be sure these cables are well connected on each side and not damaged.

## Replacing a damaged motor
If a motor is physically damaged (for example after a fall: ratcheting, jerky motion, jams), you can replace it.

- **Which motor to buy:** the motor models are listed in the hardware pages ([Reachy Mini](../platforms/reachy_mini/hardware.md), [Reachy Mini Lite](../platforms/reachy_mini_lite/hardware.md)). They are Dynamixel motors that you can buy from third-party suppliers. Note that the base motor is a custom XC330-M288-PG (an XC330-M288-T with a plastic gear).
- **Physical replacement:** follow the assembly guide ([Reachy Mini](../platforms/reachy_mini/get_started.md), [Reachy Mini Lite](../platforms/reachy_mini_lite/get_started.md)) backward to remove the damaged motor, then forward to install the new one.
- **ID and baudrate:** a new motor must be flashed with the ID of the slot it goes into. Follow the [Flashing issue](#flashing-issue) section below.

### Flashing issue
If one or more motors are not detected, it can be due to a flashing issue affecting the motor IDs or baudrate. 

To solve this, you will need:  
1. Click the "Scan all baudrates" button in the Testbench app.
The motors must be detected at baudrate 1000000.
The motors IDs must be from 10 to 18 without duplicates or missing numbers.

2. If there is a motor with a wrong baudrate or/and ID, you will need to reflash it with the correct parameters.
To do so, please follow the flashing procedure below:
- In the motor reflash section, choose the motor with the wrong ID or baudrate.
- Choose the preset of what the motor should be (e.g., motor 10 for the base rotation).
- Click on "Reflash motor".

![Reflash_motor](https://github.com/pollen-robotics/reachy_mini/raw/main/docs/assets/reflash_motors.png)

3. If you have multiple motors missing and are sure the connections are okay, you will need to reflash all the faulty/missing motors one by one, following the same procedure as above but unplugging all the other faulty motors to avoid ID conflicts.
