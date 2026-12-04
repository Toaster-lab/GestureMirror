# How to assemble my robotic hand

Build time: about 4-5 hours not including printing

Tools: glue, tweezers, side cutters

## Parts
* 5 fingers: thumb, index, middle, ring, pinky: 3 Segments each
* hinge pins (3D printed )
* 1 long pin (3D printed)
* palm (3D printed)
* forearm with servo case (3D printed)
* 5 spools (3D printed)
* 2 small servo attachments (3D printed )
* 3 big servo attachments (3D printed)
* 5 servos
* PCA9685 servo driver
* ESP32 board
* Nylonthread 
* Elastic string 
* Glue

## Servo order
* Servo 1 (channel 0): pinky
* Servo 2 (channel 1): ring
* Servo 3 (channel 2): middle
* Servo 4 (channel 3): index
* Servo 5 (channel 4): thumb

## Fingers

### Step 1: Put the finger together
**Lay out the three segments and push one pin through each hole**

![Finger parts](images/finger_parts.jpg)

Do that for all fingers!

## Palm

### Step 2: Connect the thumb
![Connect thumb](images/connect_thumb.jpg)

### Step 3: Connect the other fingers
**Push the long pin through the hinges**

![Connect fingers](images/finger_hand_connection.jpg)

### Step 4: Glue the pin in place
![Gluing the pins](images/finger_glue.jpg)

## Strings

### Step 5: Thread the string
**Thread the string through the finger and tie a knot in the palm slot. Tweezers help a lot**

![Tying the knot](images/finger_string_knot.jpg)

### Step 6: Trim the string
You need to fine tune how strong the elastic string pulls!!

**Cut off the extra string**

![string](images/finger_string_trim.jpg)

## Forearm

### Step 7: Glue the palm to the forearm
![glue the palm](images/glue_forearm.jpg)

## Servos

### Step 8: Clip the servo into the mount
**Clip servo into mount inside the case**

![Servo to base](images/servo_to_base.png)

### Step 9: Clip the attachment onto the servo
**Clip the right attachment onto the servo**

* Small ones are for the top and bottom servo
* Bigger ones are for the three in the middle

![Servo to attachment](images/servo_to_attachment.png)

### Step 10: Connect the string at the finger tip
![Thread string](images/thread_string.png)


**How it should look overall right now**

![Whole hand](images/whole_hand.png)

## Wiring

### Step 11: Place the electronics
* ESP32 goes into the base
* PCA9685 goes into the forearm at the bottom
* Cables for ESP32 and power supply have a hole in the back to put through

### Step 12: Wire everything up
**Plug the servos into ports 0, 1, 2, 3, 4 on the PCA**

0 is the pinky finger and 4 the thumb

![wiring diagram](images/wiring_diagram.png)

**How it should look when you are done connecting everything**

![cable management](images/wiring_cable_management.png)

**You are done!!**