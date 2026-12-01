/*
 * ESP32-CAM (AI-Thinker) en el tablero:
 *   - Transmite video MJPEG en  http://<ip>:81/stream
 *   - Foto única en             http://<ip>/capture
 *   - Activa el buzzer con      http://<ip>/buzz?p=microsueno|somnolencia|distraccion|bostezo|cabeza_caida|rostro_perdido
 *   - Estado en                 http://<ip>/status
 *
 * El procesamiento (MediaPipe + IA) corre en la Raspberry Pi / laptop, que lee el
 * stream y llama a /buzz cuando detecta riesgo. Además hay un "watchdog": si la Pi
 * deja de comunicarse > 10 s, la ESP32 emite 1 pitido de aviso (sistema caído).
 *
 * Placa en Arduino IDE: "AI Thinker ESP32-CAM", PSRAM habilitada.
 * Buzzer: GPIO 13 -> resistencia 1kΩ -> base de 2N2222; buzzer activo 5V entre 5V y colector;
 *         emisor a GND; diodo 1N4148 en paralelo al buzzer (opcional).
 * Iluminación nocturna: LEDs IR 850 nm + módulo OV2640 sin filtro IR.
 */
#include "esp_camera.h"
#include <WiFi.h>
#include "esp_http_server.h"

// ======== CONFIGURA AQUÍ ========
const char* WIFI_SSID = "TU_RED";
const char* WIFI_PASS = "TU_PASSWORD";
#define BUZZER_PIN 13
#define WATCHDOG_MS 10000
// ================================

// Pines AI-Thinker
#define PWDN_GPIO_NUM 32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 0
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27
#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 21
#define Y4_GPIO_NUM 19
#define Y3_GPIO_NUM 18
#define Y2_GPIO_NUM 5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22

httpd_handle_t ctrl_httpd = NULL;
httpd_handle_t stream_httpd = NULL;
QueueHandle_t buzzQueue;
volatile uint32_t lastContact = 0;

struct BuzzPattern { uint16_t on_ms; uint16_t off_ms; uint8_t rep; };

BuzzPattern patternFor(const char* p) {
  if (!strcmp(p, "microsueno") || !strcmp(p, "cabeza_caida")) return {2000, 0, 1};
  if (!strcmp(p, "somnolencia"))   return {400, 200, 3};
  if (!strcmp(p, "distraccion") || !strcmp(p, "rostro_perdido")) return {150, 150, 2};
  if (!strcmp(p, "bostezo"))       return {150, 0, 1};
  return {300, 200, 1};
}

// Tarea independiente: el pitido nunca bloquea el stream de video
void buzzerTask(void*) {
  BuzzPattern bp;
  for (;;) {
    if (xQueueReceive(buzzQueue, &bp, pdMS_TO_TICKS(500))) {
      for (int i = 0; i < bp.rep; i++) {
        digitalWrite(BUZZER_PIN, HIGH); vTaskDelay(pdMS_TO_TICKS(bp.on_ms));
        digitalWrite(BUZZER_PIN, LOW);  vTaskDelay(pdMS_TO_TICKS(bp.off_ms));
      }
    }
    static bool warned = false;
    if (lastContact && millis() - lastContact > WATCHDOG_MS) {
      if (!warned) { BuzzPattern w = {80, 80, 1}; xQueueSend(buzzQueue, &w, 0); warned = true; }
    } else warned = false;
  }
}

static esp_err_t buzz_handler(httpd_req_t* req) {
  char q[64] = {0}, p[32] = "default";
  if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK) httpd_query_key_value(q, "p", p, sizeof(p));
  BuzzPattern bp = patternFor(p);
  xQueueSend(buzzQueue, &bp, 0);
  lastContact = millis();
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_sendstr(req, "ok");
}

static esp_err_t status_handler(httpd_req_t* req) {
  lastContact = millis();
  char buf[96];
  snprintf(buf, sizeof(buf), "{\"rssi\":%d,\"heap\":%u,\"uptime_s\":%lu}",
           WiFi.RSSI(), ESP.getFreeHeap(), millis() / 1000);
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_sendstr(req, buf);
}

static esp_err_t capture_handler(httpd_req_t* req) {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { httpd_resp_send_500(req); return ESP_FAIL; }
  httpd_resp_set_type(req, "image/jpeg");
  esp_err_t r = httpd_resp_send(req, (const char*)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  return r;
}

#define PART_BOUNDARY "123456789000000000000987654321"
static const char* STREAM_CT = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char* STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static esp_err_t stream_handler(httpd_req_t* req) {
  char part[64];
  esp_err_t res = httpd_resp_set_type(req, STREAM_CT);
  while (res == ESP_OK) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) { res = ESP_FAIL; break; }
    lastContact = millis();
    size_t hlen = snprintf(part, sizeof(part), STREAM_PART, fb->len);
    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, part, hlen);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
    esp_camera_fb_return(fb);
  }
  return res;
}

void startServers() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  httpd_uri_t buzz = {"/buzz", HTTP_GET, buzz_handler, NULL};
  httpd_uri_t stat = {"/status", HTTP_GET, status_handler, NULL};
  httpd_uri_t cap = {"/capture", HTTP_GET, capture_handler, NULL};
  if (httpd_start(&ctrl_httpd, &cfg) == ESP_OK) {
    httpd_register_uri_handler(ctrl_httpd, &buzz);
    httpd_register_uri_handler(ctrl_httpd, &stat);
    httpd_register_uri_handler(ctrl_httpd, &cap);
  }
  cfg.server_port = 81;
  cfg.ctrl_port += 1;
  httpd_uri_t stream = {"/stream", HTTP_GET, stream_handler, NULL};
  if (httpd_start(&stream_httpd, &cfg) == ESP_OK) httpd_register_uri_handler(stream_httpd, &stream);
}

void setup() {
  Serial.begin(115200);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);

  camera_config_t c;
  c.ledc_channel = LEDC_CHANNEL_0; c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM; c.pin_vsync = VSYNC_GPIO_NUM;
  c.pin_href = HREF_GPIO_NUM; c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_VGA;      // 640x480; usa FRAMESIZE_QVGA si el FPS es bajo
  c.jpeg_quality = 12;
  c.fb_count = 2;
  c.grab_mode = CAMERA_GRAB_LATEST;  // siempre el frame más reciente
  c.fb_location = CAMERA_FB_IN_PSRAM;
  if (esp_camera_init(&c) != ESP_OK) { Serial.println("Error camara"); delay(2000); ESP.restart(); }
  sensor_t* s = esp_camera_sensor_get();
  s->set_vflip(s, 0);                // ajusta según el montaje en el tablero
  s->set_gain_ctrl(s, 1);
  s->set_exposure_ctrl(s, 1);

  WiFi.begin(WIFI_SSID, WIFI_PASS);
  WiFi.setSleep(false);
  while (WiFi.status() != WL_CONNECTED) { delay(300); Serial.print("."); }
  Serial.printf("\nStream: http://%s:81/stream\n", WiFi.localIP().toString().c_str());

  buzzQueue = xQueueCreate(8, sizeof(BuzzPattern));
  xTaskCreatePinnedToCore(buzzerTask, "buzzer", 2048, NULL, 1, NULL, 0);
  startServers();
  BuzzPattern hello = {100, 100, 2};            // 2 pitidos = listo
  xQueueSend(buzzQueue, &hello, 0);
}

void loop() { delay(1000); }
