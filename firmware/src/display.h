#pragma once

#include <Arduino.h>

// Air quality status used by display / LEDs (interim heuristic until ML).
enum AirStatus
{
    AIR_GOOD = 0,
    AIR_MODERATE = 1,
    AIR_POOR = 2
};

// Connection snapshot passed to the display (dev firmware only).
// Valid=false fields render as "--" so the layout still works offline.
struct DisplayEnv
{
    bool time_valid = false;
    const char *weekday = "--";  // "Mon"
    int day = 0;
    int month = 0;               // 0 = Jan .. 11 = Dec
    int hour = 0;
    int minute = 0;
    bool weather_valid = false;
    float weather_temp = 0.0f;
    String condition = "--";   // String, not const char*: the source
                               // buffer is a temporary in net.cpp
    const char *city = "Stuttgart";
};

// Initialize I2C + SSD1306. Safe to call even if no display is attached
// (the library reports false; we just log it).
bool display_init();

// Refresh the screen with the latest readings (sensor-only layout).
void display_update(float temp_c, float hum_pct, int mq135_raw,
                    uint16_t pm25_atm, uint16_t pm10_atm, uint16_t n03,
                    AirStatus status);

// Connected weather-station layout for the dev firmware:
//   Temp:23.3C Hum:58%
//   AQ: MOD 83%
//   Mon 14 Apr 10:42
//   Dust(n0.3):412
//   Gas(MQ):650 Out:6C
// The AQ line comes from the CNN (plus a confidence %) when `ml_ready` is
// true; otherwise it shows the class alone, which is what the threshold
// fallback produces during the first window.
void display_update_env_ml(float temp_c, float hum_pct, AirStatus status,
                           int confidence_pct, bool ml_ready,
                           uint16_t n03, int mq135_raw,
                           const DisplayEnv &env);

// Refresh the screen with the connected-weather-station layout (dev firmware):
//   yellow: 23.3C 58%
//   blue:   AIR: GOOD
//           Mon 14 Apr 10:42
//           18C Cloudy
void display_update_env(float temp_c, float hum_pct, AirStatus status,
                        const DisplayEnv &env);

// Compute an interim air-quality status from raw signals.
// Thresholds are placeholders, to be tuned after real data collection.
// Superseded by the CNN (aq_model.h) when a full window is available; kept as
// the fallback for the first 100 s after boot and when inference is disabled.
AirStatus display_compute_status(int mq135_raw, uint16_t pm25_atm, uint16_t n03);

// Sensor-only layout, with the CNN's verdict and confidence.
//   Temp:23.3C Hum:58%
//   AQ: MODERATE  87%
//   PM2.5:12 PM10:19
//   n0.3:421 MQ:391
//   Win:50/50
void display_update_ml(float temp_c, float hum_pct, int mq135_raw,
                       uint16_t pm25_atm, uint16_t pm10_atm, uint16_t n03,
                       AirStatus status, int confidence_pct, int window_fill,
                       int window_size);

const char *display_status_text(AirStatus status);
