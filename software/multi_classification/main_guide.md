# How to use the main program (multi classification)
To run the multi classification main program, copy in terminal
```bash
python software/multi_classification/main.py
```
This follows about the same as the [other main guide](../../docs/main_guide.md).The differences are below.

## Gestures
closed, open, thumb_up, peace, ok, point, None

## How to use
1. Set the right `COM_PORT` at the top of main.py (ESP32 must be connected)
2. Make a gesture in front of the camera. The predicted gesture shows on the top left
3. Press C to send it to the robotic hand
4. Press Q to quit (resets hand to open)

There is no mirroring toggle, the hand only moves when you press C!
The firmware for this program is [multi_classification.ino](../../firmware/multi_classification/multi_classification.ino)
