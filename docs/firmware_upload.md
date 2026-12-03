# How to upload firmware

### To get started
1. Install the [Arduino IDE](https://www.arduino.cc/en/software).
2. Plug the ESP32-S3 into your computer with a USB cable. It should light up red.
3. Open Device Manager, look under **Ports** and note down the COM number (f. e. COM9).
4. Open *firmware/gesture_mirror/gesture_mirror.ino* in the Arduino IDE.

### Uploading the firmware
**Install the ESP32 board package (first time only)**
Go to Tools → Board → Boards Manager, search "esp32" and install "esp32 by Espressif Systems". Without it "ESP32S3 Dev Module" won't show up in the board list.

**Select the right board type**
![Firmware upload 1](images/firmware_upload_1.png)

**Select the noted down COM**
![Firmware upload 2](images/firmware_upload_2.png)

**Upload it**
![Firmware upload 3](images/firmware_upload_3.png)

If you get errors, a library is probably missing. Install these in the Library Manager:
- ESP32Servo
- Adafruit PWM Servo Driver Library

**You're done when the IDE says "Done uploading"**
