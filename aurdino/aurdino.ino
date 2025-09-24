#include <Wire.h>
#include "Adafruit_TCS34725.h"
#include "DHT.h"

// --- DHT11 ---
#define DHTPIN 2        // DHT11 connected to digital pin 2
#define DHTTYPE DHT11
DHT dht(DHTPIN, DHTTYPE);

// --- MQ-6 ---
#define MQ6_PIN A0      // MQ-6 analog output to A0

// --- TCS34725 (7-pin RGB sensor) ---
Adafruit_TCS34725 tcs = Adafruit_TCS34725(
  TCS34725_INTEGRATIONTIME_600MS,
  TCS34725_GAIN_1X
);



void setup() {
  Serial.begin(9600);

  // DHT11
  dht.begin();

  // MQ-6
  pinMode(MQ6_PIN, INPUT);

  // TCS34725
  if (tcs.begin()) {
    Serial.println("TCS34725 found!");
  } else {
    Serial.println("No TCS34725 found ... check wiring!");
    while (1); // stop
  }
}

void loop() {
  // --- DHT11 ---
  float humidity = dht.readHumidity();
  float tempC = dht.readTemperature();

  // --- MQ-6 ---
  int mq6Value = analogRead(MQ6_PIN);

  // --- TCS34725 ---
  uint16_t r, g, b, c;
  tcs.getRawData(&r, &g, &b, &c);

  // --- Print Results ---
  Serial.println("------ Sensor Readings ------");
  Serial.print("Temperature (C): ");
  Serial.println(tempC);
  Serial.print("Humidity (%): ");
  Serial.println(humidity);

  Serial.print("MQ-6 Gas Value: ");
  Serial.println(mq6Value);

  Serial.print("Color Sensor - R: "); Serial.print(r);
  Serial.print(" G: "); Serial.print(g);
  Serial.print(" B: "); Serial.print(b);
  Serial.print(" C: "); Serial.println(c);

  delay(2000); // wait 2 sec between reads
}