# Your first app, from A to Z

This page follows one person from the robot in its box to an app that any Reachy Mini owner can install. Each step says what you do and links to the page with the details. Read it once from top to bottom, then come back to it at each step.

Is your robot already up and running? Start at [step 3](#3-learn-what-an-app-is).

## The journey at a glance

1. Assemble the robot
2. Start it up
3. Learn what an app is
4. Choose the kind of app: JavaScript or Python
5. Set up your computer
6. Create the app
7. Write the code
8. Test it without a robot
9. Test it on your robot
10. Publish it on Hugging Face
11. Get it into the app store

## 1. Assemble the robot

Reachy Mini comes as a kit that takes 2 to 3 hours to build. Follow the guide for your robot: [Wireless](./platforms/reachy_mini/get_started.md) or [Lite](./platforms/reachy_mini_lite/get_started.md). No robot yet? You can do almost everything below with the [simulation](./platforms/simulation/get_started.md).

## 2. Start it up

- **Wireless:** set it up and update it with the [mobile app](./platforms/mobile_app/get_started.md) (the easiest way) or with [Reachy Mini Control](./platforms/reachy_mini/get_started.md) on your computer.
- **Lite:** plug it into your computer and use [Reachy Mini Control](./platforms/reachy_mini_lite/get_started.md).

Try one or two apps from the store before writing your own: you'll see what an app feels like.

## 3. Learn what an app is

An app gives the robot a behaviour. It is published as a Space on Hugging Face, and owners find it in the mobile app or in Reachy Mini Control. They install a Python app, and open or pin a JavaScript app. The two kinds are compared in the next step.

## 4. Choose the kind of app

There are two kinds of apps. The main difference is **where your code runs**.

| | JavaScript app | Python app |
|---|---|---|
| **Where your code runs** | In a web page, on a phone or computer | On the robot (Wireless) or on the computer it's plugged into (Lite) |
| **How people use it** | They open a link or the mobile app, and pick their robot | They install it, then start and stop it from Reachy Mini Control, or from the mobile app on a Wireless |
| **When it runs** | While the page is open | From start to stop, even with no page open |
| **Internet** | Always needed, with a Hugging Face account | Needed to install it, then only if your app uses online services |

**JavaScript is the recommended choice for a first app.** There is nothing to install, it works from a phone, and you share it with a link. It can use the robot's camera, microphone and speaker, follow faces, and hold a voice conversation with an AI model. Examples: [Minimal Conversation](https://huggingface.co/spaces/tfrere/minimal-conversation), [Telepresence](https://huggingface.co/spaces/pollen-robotics/telepresence), [Emotions](https://huggingface.co/spaces/pollen-robotics/emotions).

**Python is how Reachy Mini apps started**, and it's still the right choice when your app needs to:

- keep running with no page open, like a desk companion;
- use Python libraries, for example for machine learning or computer vision;
- react quickly to the sensors, in a control loop close to the robot;
- work without internet, or talk to devices at home (Home Assistant).

Examples: [Conversation app](https://huggingface.co/spaces/pollen-robotics/reachy_mini_conversation_app), [Hand Tracker](https://huggingface.co/spaces/pollen-robotics/hand_tracker_v2).

**Not sure?** Start with JavaScript. A Python app can also have its own web page, so wanting a screen is not a reason to choose.

In the mobile app, JavaScript apps appear as **Phone apps** and Python apps as **Robot apps**. More in [Using the mobile app](./platforms/mobile_app/using.md#apps).

Where the two differ, the steps below have a **JavaScript** and a **Python** part. Read only yours.

## 5. Set up your computer

First, choose how you want to code:

- **With an AI coding agent:** go to [Vibe code with your agent](./vibe-code-with-your-agent.md). Your agent follows the steps below with you. Keep this page open: it tells you what your agent is doing and what to check at each step.
- **By hand:** follow the steps below one by one.

Then set up your computer for your kind of app:

- **Python app:** follow the [installation guide](./SDK/installation.md). On Linux, don't skip the GStreamer step.
- **JavaScript app:** to start with the no-build template (step 6), there is nothing to install: you can edit it on the Hugging Face website. For any other starting point, install:
  1. **Git:** see the Git part of the [installation guide](./SDK/installation.md).
  2. **Node.js:** get the LTS version from the [Node.js download page](https://nodejs.org/en/download).

  The rest, including the Reachy Mini SDK, installs with `npm install` in your app's folder (step 6).

**To test in simulation** (step 8), follow the [installation guide](./SDK/installation.md) with the `mujoco` extra, even for a JavaScript app: the simulation runs on Python.

## 6. Create the app

- **Python app:** create it with `reachy-mini-app-assistant create`, see [Creating an App](./SDK/apps.md#creating-an-app). Create it on your computer first: you can publish it later (step 10), once it works. There are two templates, see [Choose a Template](./SDK/apps.md#choose-a-template).
- **JavaScript app:** start from an existing app:
  - **Simplest:** duplicate the [no-build template](https://huggingface.co/spaces/pollen-robotics/reachy-mini-js-template), a single HTML page with short recipes. No Node.js needed.
  - **For an app that talks:** clone [Minimal Conversation](https://huggingface.co/spaces/tfrere/minimal-conversation), then run `npm install`.
  - **For a bigger app** (TypeScript, npm packages): clone the closest [reference app](https://github.com/pollen-robotics/reachy_mini/blob/main/ts/APP_CREATION_GUIDE.md#2-quickstart-clone-a-reference-app), then run `npm install`.

## 7. Write the code

Learn the SDK in this order:

- **Python app:** the [Quickstart](./SDK/quickstart.md), the [notebooks](./sdk-tutorials.md), then the [examples](https://github.com/pollen-robotics/reachy_mini/tree/main/examples). Reference: [Python SDK](./SDK/python-sdk.md).
- **JavaScript app:** the recipes in the [no-build template](https://huggingface.co/spaces/pollen-robotics/reachy-mini-js-template), then the [App Creation Guide](https://github.com/pollen-robotics/reachy_mini/blob/main/ts/APP_CREATION_GUIDE.md). Reference: [JavaScript SDK](./SDK/javascript-sdk.md).

## 8. Test it without a robot

Run your app against the [simulation](./platforms/simulation/get_started.md): it checks the motion and the app's logic. Sound goes through your computer's microphone and speakers. The simulated camera shows the 3D scene, not your room: test anything that needs real people or objects on the real robot.

- **Python app:** see [Testing Your App](./SDK/apps.md#testing-your-app).
- **JavaScript app:** start the simulation, then open `http://localhost:8000/api/hf-auth/oauth/begin` to sign it in to Hugging Face. Open your app with the same account: the simulated robot appears in the robot list.

## 9. Test it on your robot

- **JavaScript app:** run it locally and open it in your browser, connected to your robot: see [Local dev](https://github.com/pollen-robotics/reachy_mini/blob/main/ts/APP_CREATION_GUIDE.md#9-local-dev).
- **Python app on a Lite:** the robot's daemon runs on your computer, so the app runs there too.
- **Python app on a Wireless:** the daemon runs inside the robot. To run your app the way owners will, its code has to be on the robot: see [Development Workflow](./platforms/reachy_mini/development_workflow.md).

## 10. Publish it on Hugging Face

Publishing creates your app's Space. You choose whether it is public or private.

- **Python app:** see [Publishing to Hugging Face](./SDK/apps.md#publishing-to-hugging-face).
- **JavaScript app:** see [Deploying to Hugging Face Spaces](https://github.com/pollen-robotics/reachy_mini/blob/main/ts/APP_CREATION_GUIDE.md#11-deploying-to-hugging-face-spaces). Keep the Space public: a private one may not load.

## 11. Get it into the app store

A tag in your app's `README.md` lists it in the store, once the Space is public. The tag depends on the kind of app:

- **Python app:** `reachy_mini_python_app`, see [Discoverability](./SDK/apps.md#3-discoverability).
- **JavaScript app:** `reachy_mini_js_app`, see [Deploying to Hugging Face Spaces](https://github.com/pollen-robotics/reachy_mini/blob/main/ts/APP_CREATION_GUIDE.md#11-deploying-to-hugging-face-spaces).

---

Older tutorial: the blog post [Make and Publish Your Reachy Mini Apps](https://huggingface.co/blog/pollen-robotics/make-and-publish-your-reachy-mini-apps) (December 2025) has screenshots, but it predates the mobile app and JavaScript apps. When it and this page disagree, follow this page.
