// Wrist IMU streamer for the M5StickS3 (triSIGHT wrist band). Research prototype, not a medical device.
//
// Samples the 6-axis IMU at 100 Hz (what the PADS-trained wrist model expects) and sends the
// samples over Wi-Fi as UDP text to the laptop, where `python -m pdml.wrist_stream` records them.
// Raw samples never go to /api/ingest: the laptop turns them into summary measurements first
// (`python -m pdml.wrist_batch`).
//
// Packet = lines of text:
//   S,<wrist>,<seq>,<device_ms>,<ax>,<ay>,<az>,<gx>,<gy>,<gz>   accel in g, gyro in deg/s (M5Unified units)
//   E,<wrist>,<seq>,<device_ms>,button                          button A pressed (task marker / sync)
// <seq> counts samples so the laptop can detect dropped packets.
//
// Build: Arduino IDE, board "M5StickS3" (M5Stack board package), library M5Unified >= 0.2.12.
//   arduino-cli compile --fqbn m5stack:esp32:m5stack_sticks3 firmware/m5stick_wrist   (m5stack:esp32 3.3.7, M5Unified 0.3.1)
// Copy secrets.example.h to secrets.h first. UNTESTED ON HARDWARE (written before the stick arrived).

#include <M5Unified.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include "secrets.h"

static const uint32_t PERIOD_US = 10000;   // 100 Hz
static const int PER_PACKET = 10;          // 10 samples per packet = 10 packets/s

WiFiUDP udp;
String buf;
uint32_t seq = 0, nextUs = 0, sent = 0;
int inBuf = 0;

void flush() {
  if (!inBuf) return;
  udp.beginPacket(HOST_IP, HOST_PORT);
  udp.print(buf);
  udp.endPacket();
  buf = "";
  inBuf = 0;
  sent++;
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  M5.Display.setRotation(1);
  M5.Display.setTextSize(2);
  M5.Display.println("triSIGHT wrist");
  M5.Display.println(WRIST);
  if (!M5.Imu.isEnabled()) {
    M5.Display.println("NO IMU");
    while (true) delay(1000);
  }
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);              // Wi-Fi power save adds 100+ ms bursts of delay
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) delay(200);
  M5.Display.println(WiFi.localIP().toString());
  buf.reserve(PER_PACKET * 80);
  nextUs = micros();
}

void loop() {
  M5.update();
  if (M5.BtnA.wasPressed()) {
    buf += "E," WRIST "," + String(seq) + "," + String(millis()) + ",button\n";
    M5.Display.fillRect(0, 100, 240, 20, TFT_GREEN);
  }
  // Fixed-rate sampling on the device clock; device_ms is the sample time, not the send time,
  // so Wi-Fi delay does not distort the signal.
  if ((int32_t)(micros() - nextUs) < 0) return;
  nextUs += PERIOD_US;
  float ax, ay, az, gx, gy, gz;
  M5.Imu.getAccel(&ax, &ay, &az);   // g
  M5.Imu.getGyro(&gx, &gy, &gz);    // deg/s (converted to rad/s on the laptop)
  char line[96];
  snprintf(line, sizeof line, "S," WRIST ",%lu,%lu,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f\n",
           (unsigned long)seq++, (unsigned long)millis(), ax, ay, az, gx, gy, gz);
  buf += line;
  if (++inBuf >= PER_PACKET) flush();
  if (seq % 100 == 0) {
    M5.Display.fillRect(0, 70, 240, 20, TFT_BLACK);
    M5.Display.setCursor(0, 70);
    M5.Display.printf("%lus pk %lu", (unsigned long)(seq / 100), (unsigned long)sent);
  }
}
