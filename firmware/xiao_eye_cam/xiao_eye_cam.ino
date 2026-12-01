// Glasses eye camera for the XIAO ESP32S3 Sense + OV2640 (75 mm ribbon, IR-cut filter removed).
// Research prototype, not a medical device. UNTESTED ON HARDWARE (written before the parts arrived).
//
// Serves the camera as an MJPEG stream that the laptop software reads directly:
//   eyetrack check-camera --camera http://<ip>:81/stream --camera-type ir --ir-method fast
// The IP is printed on the serial monitor (115200 baud) after Wi-Fi connects.
//
// Why custom firmware instead of a generic camera server: the eye tracker needs FIXED exposure and gain
// (auto-exposure changes brightness and frame rate mid-recording) and the highest frame rate the OV2640
// allows, in greyscale. Tune exposure/gain live without reflashing:
//   http://<ip>/control?exposure=300&gain=4       (exposure 0-1200, gain 0-30)
//   http://<ip>/status                             (current settings and measured fps)
//
// Build: Arduino IDE / arduino-cli, board "XIAO_ESP32S3" (esp32 core >= 3.0), Tools > PSRAM: "OPI PSRAM".
//   arduino-cli compile --fqbn esp32:esp32:XIAO_ESP32S3:PSRAM=opi firmware/xiao_eye_cam   (compiles with core 4.0.0)
// Copy secrets.example.h to secrets.h first.

#include "esp_camera.h"
#include "esp_http_server.h"
#include <WiFi.h>
#include "secrets.h"

// FRAMESIZE_CIF = 400x296 (OV2640 up to ~60 fps on the sensor), FRAMESIZE_VGA = 640x480, FRAMESIZE_SVGA = 800x600 (~30).
// Smaller = faster. Simulation (docs/SHEET1_HARDWARE.md): the pupil must be >= ~23 px wide and fps >= 30.
// CIF needs the camera ~16 mm from the eye; if the mount sits ~24 mm away, switch to FRAMESIZE_VGA.
// `eyetrack check-camera` reports pupil_diameter_px_median and effective_fps.
#define FRAME_SIZE FRAMESIZE_CIF
#define JPEG_QUALITY 12          // 0-63, lower = better image, bigger frames
#define DEFAULT_EXPOSURE 300     // aec_value, 0-1200
#define DEFAULT_GAIN 4           // agc_gain, 0-30

// XIAO ESP32S3 Sense camera pins (Seeed's CAMERA_MODEL_XIAO_ESP32S3)
#define PWDN_GPIO_NUM -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 10
#define SIOD_GPIO_NUM 40
#define SIOC_GPIO_NUM 39
#define Y9_GPIO_NUM 48
#define Y8_GPIO_NUM 11
#define Y7_GPIO_NUM 12
#define Y6_GPIO_NUM 14
#define Y5_GPIO_NUM 16
#define Y4_GPIO_NUM 18
#define Y3_GPIO_NUM 17
#define Y2_GPIO_NUM 15
#define VSYNC_GPIO_NUM 38
#define HREF_GPIO_NUM 47
#define PCLK_GPIO_NUM 13

static int exposure = DEFAULT_EXPOSURE, gain = DEFAULT_GAIN;
static volatile float fps = 0;

static void apply_manual_settings() {
  sensor_t *s = esp_camera_sensor_get();
  s->set_special_effect(s, 2);        // greyscale: IR images have no useful colour
  s->set_whitebal(s, 0);
  s->set_awb_gain(s, 0);
  s->set_exposure_ctrl(s, 0);         // auto-exposure OFF
  s->set_aec2(s, 0);
  s->set_aec_value(s, exposure);
  s->set_gain_ctrl(s, 0);             // auto-gain OFF
  s->set_agc_gain(s, gain);
  s->set_lenc(s, 1);                  // lens shading correction (wide 130 deg lens darkens the corners)
}

static esp_err_t stream_handler(httpd_req_t *req) {
  static const char *BOUNDARY = "\r\n--frame\r\n";
  httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  char head[96];
  uint32_t n = 0, t0 = millis();
  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) return ESP_FAIL;
    // X-Timestamp = capture time on the XIAO clock (ms); OpenCV ignores it, kept for debugging.
    size_t hl = snprintf(head, sizeof head, "Content-Type: image/jpeg\r\nContent-Length: %u\r\nX-Timestamp: %lu\r\n\r\n",
                         (unsigned)fb->len, (unsigned long)(fb->timestamp.tv_sec * 1000 + fb->timestamp.tv_usec / 1000));
    esp_err_t r = httpd_resp_send_chunk(req, BOUNDARY, strlen(BOUNDARY));
    if (r == ESP_OK) r = httpd_resp_send_chunk(req, head, hl);
    if (r == ESP_OK) r = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    if (r != ESP_OK) return r;        // laptop disconnected
    if (++n % 60 == 0) {
      fps = 60000.0f / (millis() - t0);
      t0 = millis();
    }
  }
}

static esp_err_t control_handler(httpd_req_t *req) {
  char q[64], v[16];
  if (httpd_req_get_url_query_str(req, q, sizeof q) == ESP_OK) {
    if (httpd_query_key_value(q, "exposure", v, sizeof v) == ESP_OK) exposure = constrain(atoi(v), 0, 1200);
    if (httpd_query_key_value(q, "gain", v, sizeof v) == ESP_OK) gain = constrain(atoi(v), 0, 30);
    apply_manual_settings();
  }
  return httpd_resp_sendstr(req, "ok");
}

static esp_err_t status_handler(httpd_req_t *req) {
  char b[128];
  snprintf(b, sizeof b, "{\"exposure\":%d,\"gain\":%d,\"fps\":%.1f,\"framesize\":%d}", exposure, gain, fps, (int)FRAME_SIZE);
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_sendstr(req, b);
}

static void start_servers() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  httpd_handle_t ctl = NULL, stream = NULL;
  httpd_uri_t control = {"/control", HTTP_GET, control_handler, NULL};
  httpd_uri_t status = {"/status", HTTP_GET, status_handler, NULL};
  if (httpd_start(&ctl, &cfg) == ESP_OK) {
    httpd_register_uri_handler(ctl, &control);
    httpd_register_uri_handler(ctl, &status);
  }
  // The stream blocks its server forever, so it gets its own server on port 81.
  cfg.server_port = 81;
  cfg.ctrl_port += 1;
  httpd_uri_t s = {"/stream", HTTP_GET, stream_handler, NULL};
  if (httpd_start(&stream, &cfg) == ESP_OK) httpd_register_uri_handler(stream, &s);
}

void setup() {
  Serial.begin(115200);
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM; c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAME_SIZE;
  c.jpeg_quality = JPEG_QUALITY;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;   // always send the newest frame (lowest delay)
  if (esp_camera_init(&c) != ESP_OK) {
    Serial.println("Camera init failed: check the ribbon is seated and PSRAM is enabled");
    while (true) delay(1000);
  }
  apply_manual_settings();
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);               // Wi-Fi power save adds delay bursts
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) delay(200);
  start_servers();
  Serial.printf("Stream: http://%s:81/stream   Controls: http://%s/control?exposure=300&gain=4\n",
                WiFi.localIP().toString().c_str(), WiFi.localIP().toString().c_str());
}

void loop() {
  delay(1000);
}
