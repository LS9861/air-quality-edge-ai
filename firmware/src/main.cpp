// ============================================================
// AIR QUALITY EDGE AI - DEV / INFERENCE FIRMWARE
// ============================================================
// Sensors -> on-device 1D-CNN (TFLite Micro, int8) -> OLED + status LED.
// WiFi/weather is still linked (net.h) but optional; comment out
// net_init()/net_update() for the leanest build.
//
// FILE-MODE SWITCHING (exactly ONE of these must end in .cpp):
//   Inference / dev :  main.cpp active
//                      raw_data_collection.cpp.disabled
//                      sensor_test.cpp.disabled
//   Data collection :  main.cpp.disabled
//                      raw_data_collection.cpp active   <- use this to
//                      record more training data
//   Sensor bring-up :  sensor_test.cpp active, others .disabled
//
// PlatformIO compiles .cpp/.c/.ino only, so the .disabled suffix is the
// switch. It is a plain rename; nothing else changes.
// ============================================================

#include <Arduino.h>
#include "config.h"
#include "display.h"
#include "net.h"
#include "status_led.h"
#include "aq_model.h"

// Declarations from other .cpp files
bool pms5003_poll();
void sensors_init();
int sensors_read_mq135();
bool sensors_read_dht(float &temp_c, float &humidity_pct);

extern uint32_t pms_bytes_rx;
extern uint32_t pms_frames_ok;
extern uint32_t pms_frames_bad;

extern uint16_t pms_pm1_cf1, pms_pm25_cf1, pms_pm10_cf1;
extern uint16_t pms_pm1_atm, pms_pm25_atm, pms_pm10_atm;
extern uint16_t pms_n03, pms_n05, pms_n10, pms_n25, pms_n50, pms_n100;

static unsigned long lastRead = 0;
static unsigned long lastDiag = 0;
static unsigned long lastDisplay = 0;

// Cached latest readings so the display can refresh (clock) faster than the
// 2 s sensor cadence without re-reading sensors.
static int s_mq135 = 0;
static float s_temp = DHT_ERROR_VALUE;
static float s_hum = 0.0f;

// Most recent CNN verdict. Until a full window exists this comes from the
// interim threshold heuristic, so the LED means something from boot.
static AirStatus s_status = AIR_GOOD;
static float s_confidence = 0.0f;
static bool s_ml_ok = false;

void setup()
{
    Serial.begin(SERIAL_BAUD);
    // Do NOT block on !Serial: on ESP32-C3 native USB this makes output
    // timing erratic (device waits for a host that resets it on connect).
    delay(1500);

    Serial.println();
    Serial.println("# ===== Air Quality Edge AI (inference) =====");

    // PMS5003 UART
    Serial1.begin(PMS_BAUD, SERIAL_8N1, PIN_PMS_RX, PIN_PMS_TX);

    // MQ-135 + DHT22
    sensors_init();

    // Status LED (single pin, blink-rate encodes air quality)
    status_led_init();

    // OLED display
    display_init();

    // Network: WiFi + SNTP + weather (non-blocking). Optional.
    net_init();

    // CNN. Failure is not fatal: fall back to the threshold heuristic and
    // say so, so a broken model is obvious rather than confidently wrong.
    s_ml_ok = aq_model_init();
    if (!s_ml_ok)
    {
        Serial.println("# [ml] unavailable - using threshold fallback");
    }
    Serial.println("# =========================================");

    // CSV header
    Serial.println(CSV_HEADER);
}

void loop()
{
    // 0. Drive the status LED blink pattern (non-blocking, every loop)
    status_led_update();

    // 1. Poll PMS5003 continuously (non-blocking)
    pms5003_poll();

    // 2. Service the network (WiFi / SNTP / weather) - non-blocking
    net_update();

    // 3. Read MQ-135 and DHT22 at fixed interval
    if (millis() - lastRead >= READ_INTERVAL_MS)
    {
        lastRead = millis();

        s_mq135 = sensors_read_mq135();

        sensors_read_dht(s_temp, s_hum);

        // Print full raw CSV line (must match CSV_HEADER order)
        Serial.print(millis());          // timestamp_ms
        Serial.print(','); Serial.print(pms_pm1_cf1);
        Serial.print(','); Serial.print(pms_pm25_cf1);
        Serial.print(','); Serial.print(pms_pm10_cf1);
        Serial.print(','); Serial.print(pms_pm1_atm);
        Serial.print(','); Serial.print(pms_pm25_atm);
        Serial.print(','); Serial.print(pms_pm10_atm);
        Serial.print(','); Serial.print(pms_n03);
        Serial.print(','); Serial.print(pms_n05);
        Serial.print(','); Serial.print(pms_n10);
        Serial.print(','); Serial.print(pms_n25);
        Serial.print(','); Serial.print(pms_n50);
        Serial.print(','); Serial.print(pms_n100);
        Serial.print(','); Serial.print(s_mq135);
        Serial.print(','); Serial.print(s_temp, 2);
        Serial.print(','); Serial.println(s_hum, 2);

        if (s_ml_ok)
        {
            // Feed the CNN one timestep. Channel order must match
            // AQ_NORM_* / the training pipeline exactly.
            aq_model_push(pms_pm1_cf1, pms_pm25_cf1, pms_pm10_cf1,
                          pms_pm1_atm, pms_pm25_atm, pms_pm10_atm,
                          pms_n03, pms_n05, pms_n10,
                          pms_n25, pms_n50, pms_n100,
                          s_mq135, s_temp, s_hum);

            if (aq_model_ready())
            {
                float probs[NUM_CLASSES];
                s_status = aq_model_predict(probs);
                s_confidence = aq_model_last_confidence();

                // '#'-prefixed so a CSV logger skips these lines.
                Serial.print("# ML ");
                Serial.print(display_status_text(s_status));
                Serial.print(" conf=");
                Serial.print((int)lroundf(s_confidence * 100.0f));
                Serial.print("% probs=");
                for (int i = 0; i < NUM_CLASSES; i++)
                {
                    if (i) Serial.print('/');
                    Serial.print((int)lroundf(probs[i] * 100.0f));
                }
                // Stage-2 input, logged so the threshold decision can be
                // checked against the raw CSV without re-flashing.
                Serial.print(" med_n03=");
                Serial.print((int)lroundf(aq_model_last_median_n03()));
                Serial.println();
            }
            else
            {
                // Warm-up: not enough samples yet. Fall back so the LED is
                // not dead for the first 100 s.
                s_status = display_compute_status(s_mq135, pms_pm25_atm, pms_n03);
                s_confidence = 0.0f;
            }
        }
        else
        {
            s_status = display_compute_status(s_mq135, pms_pm25_atm, pms_n03);
        }

        status_led_set(s_status);
    }

    // 4. Refresh OLED (~1 s, so the clock stays live)
    if (millis() - lastDisplay >= NET_UPDATE_INTERVAL_MS)
    {
        lastDisplay = millis();

        // Pull the clock and weather into the layout. Non-blocking: if the
        // network has not synced yet these stay invalid and render as "--".
        DisplayEnv env;
        NetTime nt = net_get_time();
        if (nt.valid)
        {
            env.time_valid = true;
            env.weekday = net_weekday_short(nt.weekday);
            env.day = nt.day;
            env.month = nt.month;
            env.hour = nt.hour;
            env.minute = nt.minute;
        }
        NetWeather wx = net_get_weather();
        if (wx.valid)
        {
            env.weather_valid = true;
            env.weather_temp = wx.temp_c;
            env.condition = wx.condition;   // copy, do not point into a temporary
        }

        display_update_env_ml(s_temp, s_hum, s_status,
                              (int)lroundf(s_confidence * 100.0f),
                              (s_ml_ok && aq_model_ready()),
                              pms_n03, s_mq135, env);
    }

    // 5. Periodic PMS5003 + ML diagnostic (every 10 s).
    // Prefixed with '#' so the logger ignores these lines.
    if (millis() - lastDiag >= 10000UL)
    {
        lastDiag = millis();
        Serial.print("# PMS diag frames_ok=");
        Serial.print(pms_frames_ok);
        Serial.print(" bad=");
        Serial.print(pms_frames_bad);
        Serial.print(" | CNT[0.3/0.5/1/2.5/5/10]=");
        Serial.print(pms_n03);  Serial.print('/');
        Serial.print(pms_n05);  Serial.print('/');
        Serial.print(pms_n10);  Serial.print('/');
        Serial.print(pms_n25);  Serial.print('/');
        Serial.print(pms_n50);  Serial.print('/');
        Serial.print(pms_n100);
        Serial.print(" | win=");
        Serial.print(aq_model_fill());
        Serial.print("/");
        Serial.println(WINDOW_SIZE);
    }
}
