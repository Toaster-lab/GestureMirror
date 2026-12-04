#include <ESP32Servo.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

Adafruit_PWMServoDriver pca(0x40);
/// I2C pins
const int SDA_PIN = 8;
const int SCL_PIN = 9;
// Initialize servo
const uint8_t SERVO1_CH = 0;   // pinky
const uint8_t SERVO2_CH = 1;   // ring
const uint8_t SERVO3_CH = 2;   // middle
const uint8_t SERVO4_CH = 3;   // index
const uint8_t SERVO5_CH = 4;   // thumb

// Angel fine tuning
const int OPEN_ANGLE = 180;
const int CLOSED_ANGLE = 0;
// Initializing functions
void open_hand();
void closed_hand();
void setAngle(uint8_t channel, int angle);

void setup() {
  Serial.begin(115200); // baud rate
  Wire.begin(SDA_PIN, SCL_PIN);
  pca.begin();
  pca.setOscillatorFrequency(27000000); // 27mhz using in adafruit example: internal clock
  pca.setPWMFreq(50);   // servos want a pulse every 20 ms
}

void loop() {
  String message = Serial.readStringUntil('\n');
  message.trim();
  if (message == "OPEN") {
      open_hand();
      }
    else if (message == "CLOSED") {
      closed_hand();
    }
}

void open_hand() {
  setAngle(SERVO1_CH, OPEN_ANGLE);
  setAngle(SERVO2_CH, OPEN_ANGLE);
  setAngle(SERVO3_CH, OPEN_ANGLE);
  setAngle(SERVO4_CH, OPEN_ANGLE);
  setAngle(SERVO5_CH, OPEN_ANGLE);
}

void closed_hand() {
  setAngle(SERVO1_CH, CLOSED_ANGLE);
  setAngle(SERVO2_CH, CLOSED_ANGLE);
  setAngle(SERVO3_CH, CLOSED_ANGLE);
  setAngle(SERVO4_CH, CLOSED_ANGLE);
  setAngle(SERVO5_CH, CLOSED_ANGLE);
}

// angel -> pulse length: 0.5 - 2.5 ms
// My measured MG90S range was 450 to 2550 us. If a servo buzzes at the end,
// lower the upper value (2650).
void setAngle(uint8_t channel, int angle) {
  int us = map(angle, 0, 180, 550, 2650);
  pca.writeMicroseconds(channel, us);
}