# Windows quickstart

This guide takes you from a fresh download to a webcam preview, then to a
virtual camera for meetings. Commands are for **PowerShell**, not Command
Prompt. You will need a webcam, internet access for installation, and
permission to install software.

## 1. Install Python and get the project

1. 1. Install **64-bit Python 3.12** from the
   [Python 3.12.10 release page](https://www.python.org/downloads/release/python-31210/).
   Under **Files**, choose **Windows installer (64-bit)**. The project also
   supports Python 3.11. Keep the Python launcher enabled if the installer
   offers it.

   Use Python 3.11 or 3.12 for the project's current dependencies. Newer Python
   versions may not have a compatible installer for the pinned MediaPipe version.
2. Download this repository using GitHub's **Code → Download ZIP**, then extract
   the ZIP. Alternatively, if you already have Git installed:

   ```powershell
   git clone https://github.com/gazijarin/itsgiving.git
   ```

3. Open PowerShell in the extracted or cloned project folder. For example, in
   File Explorer, open that folder, click its address bar, type `powershell`,
   and press Enter. Check that you are in the right place:

   ```powershell
   dir its_giving_v2.py, requirements.txt
   py -3.12 --version
   ```

   If you installed Python 3.11 instead, use `py -3.11` in the environment
   creation command below. If `py` or the requested version is not found,
   check your Python installation and reopen PowerShell.

## 2. Create an environment and install dependencies

Run these commands from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The commands below use the environment's Python directly, so you don't need to
activate it or change PowerShell's execution policy. Installation may take a
few minutes. Keep the dependency pins in `requirements.txt`: they are there for
MediaPipe, NumPy and OpenCV compatibility.

## 3. Calibrate and try the preview

Make sure your webcam isn't being used by another application, then run:

```powershell
.\.venv\Scripts\python.exe its_giving_v2.py --calibrate
```

Look at the camera with a relaxed, neutral face for about seven seconds. Don't
talk or smile; blinking is fine. The window shows the frame count. Wait for
`Saved calibration.json` in PowerShell. If calibration fails, improve the
lighting and try again. You can press `q` in the preview window to cancel.

Calibration matters: the repository currently contains a `calibration.json`,
so a fresh checkout can otherwise load someone else's baseline. Calibrating
replaces it locally with yours. It is a tracked file in the current repository;
**don't include your personal calibration in a pull request**. Also avoid adding
`.venv` to your commits.

Now test without a virtual camera:

```powershell
.\.venv\Scripts\python.exe its_giving_v2.py --no-vcam
```

A preview window should appear. Click it to give it focus. Press `1` to force a
reaction for two seconds, `d` to toggle the debug display, or `q` to quit.
The [reaction table and full key list](../README.md#running-it) are in the
README. If the models aren't already present, the program downloads them on
first run.

## 4. Use it in a meeting

1. Install [OBS Studio](https://obsproject.com/) and its virtual-camera
   component. Close other apps using the camera while setting up.
2. Quit the preview with `q`, then start the program **without** `--no-vcam`:

   ```powershell
   .\.venv\Scripts\python.exe its_giving_v2.py
   ```

3. Look for `Virtual camera: '...'` in PowerShell. If it instead says
   `Virtual camera unavailable` and `Preview-only`, the preview is running but
   it is **not** publishing to a meeting app.
4. Open your meeting app after the program starts and select the virtual camera
   named in PowerShell in the app's video settings. Check the meeting app's
   preview before joining. Keep the program running during the call.

Reactions fire automatically and other participants can see them. Try it in a
private test call first. Press `q` in the preview to quit when finished.

## Troubleshooting

- **`py` or Python 3.12 not found:** Install Python 3.12 with the launcher,
  reopen PowerShell, and run `py -3.12 --version`. If you installed 3.11, use
  `py -3.11 -m venv .venv` instead.
- **Installation fails:** Confirm the environment uses a supported version with
  `.\.venv\Scripts\python.exe --version`, check your internet connection, and
  retry the install command. If needed, recreate `.venv` with Python 3.11 or
  3.12. Don't remove the dependency pins as a first fix.
- **Camera won't open:** Close other programs using it, check Windows camera
  privacy settings (including access for desktop apps), and try
  `.\.venv\Scripts\python.exe its_giving_v2.py --no-vcam --camera 1`.
- **Calibration says too few frames:** Face the camera, improve front lighting,
  stay in frame, and rerun `--calibrate`. Try `--camera 1` if it picked the
  wrong camera.
- **Preview works but no virtual camera appears:** Check the message printed in
  PowerShell, confirm OBS and its virtual-camera component are installed,
  restart the program, then restart your meeting app. Test the local preview
  independently using `--no-vcam`.
- **The meeting app shows a black image:** Confirm the program is still running
  and the meeting app has selected the virtual camera reported in PowerShell.
  Restart the meeting app after starting the program.

If you're still stuck, open an issue and include your Windows and Python
versions, the command you ran, and the error text. Remove personal information
before sharing logs; don't upload your calibration file.
