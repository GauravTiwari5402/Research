/*
 * Smart Multi-Sensor Embedded Framework for Real-Time Confined Space Safety Monitoring
 * Hardware: Arduino Nano + NodeMCU ESP8266 + MQ2, MQ4, MQ135, DHT11, HC-SR04, GPS
 * Author: Gaurav Tiwari | Dept. of CSE, PSIT Kanpur
 */

#include <DHT.h>
#include <SoftwareSerial.h>

#define DHTPIN 2
#define DHTTYPE DHT11
#define TRIG_PIN 9
#define ECHO_PIN 10

#define MQ2_PIN A0
#define MQ4_PIN A1
#define MQ135_PIN A2

#define LED_SAFE 4
#define LED_WARN 5
#define LED_HAZARD 6
#define BUZZER_PIN 7

DHT dht(DHTPIN, DHTTYPE);

void setup() {
  Serial.begin(9600);
  dht.begin();
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  pinMode(LED_SAFE, OUTPUT);
  pinMode(LED_WARN, OUTPUT);
  pinMode(LED_HAZARD, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
}

float readUltrasonicCM() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  long duration = pulseIn(ECHO_PIN, HIGH, 30000);
  if (duration == 0) return -1.0;
  return duration * 0.034 / 2.0;
}

void triggerLocalAlert(int hazardLevel) {
  digitalWrite(LED_SAFE, hazardLevel == 0 ? HIGH : LOW);
  digitalWrite(LED_WARN, hazardLevel == 1 ? HIGH : LOW);
  digitalWrite(LED_HAZARD, hazardLevel >= 2 ? HIGH : LOW);
  if (hazardLevel >= 2) {
    tone(BUZZER_PIN, hazardLevel == 3 ? 2500 : 1500);
  } else if (hazardLevel == 1) {
    tone(BUZZER_PIN, 1000, 200);
  } else {
    noTone(BUZZER_PIN);
  }
}

void loop() {
  float temp = dht.readTemperature();
  float hum = dht.readHumidity();
  int mq2 = analogRead(MQ2_PIN);
  int mq4 = analogRead(MQ4_PIN);
  int mq135 = analogRead(MQ135_PIN);
  float dist = readUltrasonicCM();

  bool dhtFault = isnan(temp) || isnan(hum) || (temp == 0 && hum == 0);
  if (dhtFault) {
    temp = 0.0;
    hum = 0.0;
  }

  // Local fail-safe classification (mirrors trained embedded decision rules when offline)
  int hazardLevel = 0; // 0: Safe, 1: Warning, 2: Hazardous, 3: Critical
  if (mq2 >= 600 || mq4 >= 550 || mq135 >= 500) {
    hazardLevel = 3;
  } else if (mq2 >= 400 || mq4 >= 380 || mq135 >= 350) {
    hazardLevel = 2;
  } else if (mq2 >= 250 || mq4 >= 240 || mq135 >= 200 || hum >= 88.0) {
    hazardLevel = 1;
  }

  triggerLocalAlert(hazardLevel);

  // Transmit CSV telemetry frame to ESP8266 / ThingSpeak gateway
  Serial.print(temp); Serial.print(",");
  Serial.print(hum); Serial.print(",");
  Serial.print(mq135); Serial.print(",");
  Serial.print(mq4); Serial.print(",");
  Serial.print(dist); Serial.print(",");
  Serial.print(mq2); Serial.print(",");
  Serial.println(hazardLevel);

  delay(2000);
}
