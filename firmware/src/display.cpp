#include "config.h"
#include "display.h"
#include "i2c_scan.h"
#include "aq_norm_params.h"   // AQ_POOR_N03_THRESHOLD (stage-2 cutoff)
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

static Adafruit_SSD1306 oled(OLED_WIDTH, OLED_HEIGHT, &Wire, -1);
static bool oled_ok = false;

bool display_init()
{
    Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL);

    // Diagnostic: report what's actually on the I2C bus before init.
    i2c_scan();

    // SSD1306_SWITCHCAPVCC: generate 3.3V internally from 3V3 supply.
    if (!oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR))
    {
        oled_ok = false;
        Serial.println("# OLED init failed (check wiring / address 0x3C vs 0x3D)");
        return false;
    }

    oled_ok = true;
    oled.clearDisplay();
    oled.setTextColor(SSD1306_WHITE);
    oled.setTextSize(1);
    // Yellow band: title
    oled.setCursor(0, 0);
    oled.println("Air Quality Edge AI");
    // Blue area: status
    oled.setCursor(0, 20);
    oled.println("Booting...");
    oled.display();
    Serial.println("# OLED init OK");
    return true;
}

const char *display_status_text(AirStatus status)
{
    switch (status)
    {
    case AIR_GOOD:
        return "GOOD";
    case AIR_MODERATE:
        return "MOD";
    case AIR_POOR:
        return "POOR";
    default:
        return "???";
    }
}

// Fallback heuristic, used only for the first ~100 s after boot while the CNN
// window fills, and when inference is disabled.
//
// These numbers are measured, not guessed (ml/src/training/class_ranges.py over
// every recording in data/raw):
//
//   n03   good  p05 157  med  273  p95   448  max    624
//         mod   p05 675  med 1367  p95  3276  max   3900
//         poor  p05 5797 med 9624  p95 16081  max  24926
//
// The moderate/poor boundary is a wide empty gap; AQ_POOR_N03_THRESHOLD is its
// midpoint and is the same constant the stage-2 decision uses. The
// good/moderate boundary is genuinely narrow and overlapping, which is exactly
// why the CNN decides that one and this function is only a fallback.
AirStatus display_compute_status(int mq135_raw, uint16_t pm25_atm, uint16_t n03)
{
    (void)mq135_raw; // kept for API compatibility; cannot separate the classes
    (void)pm25_atm;

    // POOR: the same cutoff stage 2 applies. Do NOT fold pm25_atm or mq135_raw
    // into this test: both overlap good with moderate/moderate (mq135_raw good
    // p95 686 > moderate p05 435), so they would report POOR on clean air.
    if (n03 >= AQ_POOR_N03_THRESHOLD)
        return AIR_POOR;
    // MODERATE: above every `good` window measured (good max 624). Set
    // permissively because this is a fallback, not the classifier.
    if (n03 > 550)
        return AIR_MODERATE;
    return AIR_GOOD;
}

void display_update(float temp_c, float hum_pct, int mq135_raw,
                    uint16_t pm25_atm, uint16_t pm10_atm, uint16_t n03,
                    AirStatus status)
{
    if (!oled_ok)
        return;

    oled.clearDisplay();
    oled.setTextSize(1);
    oled.setTextColor(SSD1306_WHITE);

    // ---- YELLOW band (top 16 px, page 0): temperature + humidity ----
    oled.setCursor(0, 0);
    if (temp_c <= DHT_ERROR_VALUE / 2)
    {
        oled.print("Temp: --.-C  Hum: --%");
    }
    else
    {
        oled.print("Temp:");
        oled.print(temp_c, 1);
        oled.print("C Hum:");
        oled.print(hum_pct, 0);
        oled.print("%");
    }

    // ---- BLUE area (y >= 16): uniform size-1 lines, fixed spacing ----
    // Uniform size 1 guarantees no overlap regardless of status word length.
    oled.setCursor(0, 18);
    oled.print("AQ: ");
    oled.print(display_status_text(status));

    oled.setCursor(0, 30);
    oled.print("PM2.5:");
    oled.print(pm25_atm);
    oled.print(" PM10:");
    oled.print(pm10_atm);

    oled.setCursor(0, 42);
    oled.print("n0.3:");
    oled.print(n03);
    oled.print(" MQ:");
    oled.print(mq135_raw);

    // 4th line: uptime (s) as a liveness indicator.
    oled.setCursor(0, 54);
    oled.print("Up:");
    oled.print(millis() / 1000);
    oled.print("s");

    oled.display();
}

// Sensor-only layout driven by the CNN verdict.
// Confidence is shown next to the label so a low-confidence guess is visibly
// different from a certain one - important while the model is still weak.
void display_update_ml(float temp_c, float hum_pct, int mq135_raw,
                       uint16_t pm25_atm, uint16_t pm10_atm, uint16_t n03,
                       AirStatus status, int confidence_pct, int window_fill,
                       int window_size)
{
    if (!oled_ok)
        return;

    oled.clearDisplay();
    oled.setTextSize(1);
    oled.setTextColor(SSD1306_WHITE);

    // ---- YELLOW band: temperature + humidity ----
    oled.setCursor(0, 0);
    if (temp_c <= DHT_ERROR_VALUE / 2)
    {
        oled.print("Temp: --.-C  Hum: --%");
    }
    else
    {
        oled.print("Temp:");
        oled.print(temp_c, 1);
        oled.print("C Hum:");
        oled.print(hum_pct, 0);
        oled.print("%");
    }

    // ---- BLUE area ----
    bool ready = (window_fill >= window_size);

    oled.setCursor(0, 18);
    oled.print("AQ: ");
    oled.print(display_status_text(status));
    if (ready)
    {
        // "AQ: MODERATE 87%" - keep it on one 21-char line.
        oled.print(" ");
        oled.print(confidence_pct);
        oled.print("%");
    }

    oled.setCursor(0, 30);
    oled.print("PM2.5:");
    oled.print(pm25_atm);
    oled.print(" PM10:");
    oled.print(pm10_atm);

    oled.setCursor(0, 42);
    oled.print("n0.3:");
    oled.print(n03);
    oled.print(" MQ:");
    oled.print(mq135_raw);

    // Progress through the window while filling, then a liveness counter.
    oled.setCursor(0, 54);
    if (!ready)
    {
        oled.print("Warming ");
        oled.print(window_fill);
        oled.print("/");
        oled.print(window_size);
    }
    else
    {
        oled.print("Up:");
        oled.print(millis() / 1000);
        oled.print("s");
    }

    oled.display();
}

// Connected weather-station layout with the CNN verdict in the AQ line.
// Five rows into 64 px: 0 (yellow), 16, 28, 40, 52 - 12-px pitch, size 1.
void display_update_env_ml(float temp_c, float hum_pct, AirStatus status,
                           int confidence_pct, bool ml_ready,
                           uint16_t n03, int mq135_raw,
                           const DisplayEnv &env)
{
    if (!oled_ok)
        return;

    oled.clearDisplay();
    oled.setTextColor(SSD1306_WHITE);
    oled.setTextSize(1);

    // ---- YELLOW band (top 16 px): Temp + Hum on one line ----
    oled.setCursor(0, 0);
    if (temp_c <= DHT_ERROR_VALUE / 2)
    {
        oled.print("Temp:--.-C Hum:--%");
    }
    else
    {
        oled.print("Temp:");
        oled.print(temp_c, 1);
        oled.print("C Hum:");
        oled.print(hum_pct, 0);
        oled.print("%");
    }

    // ---- BLUE area: 4 lines at 12-px pitch ----

    // Line 1: air quality from the CNN. Confidence only once a full window
    // has been through the model - before that the number would be fake.
    oled.setCursor(0, 16);
    oled.print("AQ: ");
    oled.print(display_status_text(status));
    if (ml_ready)
    {
        oled.print(' ');
        oled.print(confidence_pct);
        oled.print('%');
    }

    // Line 2: local date + time
    oled.setCursor(0, 28);
    if (env.time_valid)
    {
        static const char *MONTHS[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
        int m = (env.month >= 0 && env.month <= 11) ? env.month : 0;
        oled.print(env.weekday);
        oled.print(' ');
        oled.print(env.day);
        oled.print(' ');
        oled.print(MONTHS[m]);
        oled.print(' ');
        if (env.hour < 10) oled.print('0');
        oled.print(env.hour);
        oled.print(':');
        if (env.minute < 10) oled.print('0');
        oled.print(env.minute);
    }
    else
    {
        oled.print("-- -- --- --:--");
    }

    // Line 3: named clearly, since the raw field names mean nothing on a
    // device screen. Dust = PMS5003 count of particles >= 0.3 um per 0.1 L;
    // this is the channel that separates the classes best.
    // "Dust(n0.3):412" = 15 chars of the 21 that fit.
    oled.setCursor(0, 40);
    oled.print("Dust(n0.3):");
    oled.print(n03);

    // Line 4: gas (MQ-135 raw ADC 0-4095) followed by the outdoor weather.
    // Bidirectional gas sources (breath, cleaning products, cooking) make this
    // the volatile reading; dust is the stable one.
    // "Gas(MQ):650 Out:6C" = 19 chars, fits.
    oled.setCursor(0, 52);
    oled.print("Gas(MQ):");
    oled.print(mq135_raw);
    if (env.weather_valid)
    {
        oled.print(" Out:");
        oled.print(env.weather_temp, 0);
        oled.print("C");
    }
    else
    {
        // Still draw the field when the fetch has not succeeded, so a
        // missing reading is visible instead of silently shortening the
        // line. "Gas(MQ):4095 Out:--C" = 20 of the 21 chars that fit.
        oled.print(" Out:--C");
    }

    oled.display();
}

// Connected weather-station layout for the dev firmware.
// Yellow band (pages 0-1): big temp + humidity.
// Blue area: air status, local date/time, outdoor weather.
void display_update_env(float temp_c, float hum_pct, AirStatus status,
                        const DisplayEnv &env)
{
    if (!oled_ok)
        return;

    oled.clearDisplay();
    oled.setTextColor(SSD1306_WHITE);

    // ---- YELLOW band (top 16 px): one size-1 line, Temp + Hum together ----
    // Keep <= 21 chars (6px each) so it fits 128px. Compact spacing.
    oled.setTextSize(1);
    oled.setCursor(0, 0);
    if (temp_c <= DHT_ERROR_VALUE / 2)
    {
        oled.print("Temp:--.-C Hum:--%");
    }
    else
    {
        oled.print("Temp:");
        oled.print(temp_c, 1);
        oled.print("C Hum:");
        oled.print(hum_pct, 0);
        oled.print("%");
    }

    // ---- BLUE area (y >= 16): 4 lines at 12-px pitch (y=18,30,42,54) ----

    oled.setCursor(0, 18);
    oled.print("Room Air: ");
    oled.print(display_status_text(status));

    oled.setCursor(0, 30);
    if (env.time_valid)
    {
        static const char *MONTHS[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
        int m = (env.month >= 0 && env.month <= 11) ? env.month : 0;
        oled.print(env.weekday);
        oled.print(' ');
        oled.print(env.day);
        oled.print(' ');
        oled.print(MONTHS[m]);
        oled.print(' ');
        if (env.hour < 10) oled.print('0');
        oled.print(env.hour);
        oled.print(':');
        if (env.minute < 10) oled.print('0');
        oled.print(env.minute);
    }
    else
    {
        oled.print("-- -- --- --:--");
    }

    oled.setCursor(0, 42);
    oled.print("City: ");
    oled.print(env.city);

    oled.setCursor(0, 54);
    if (env.weather_valid)
    {
        oled.print("Out: ");
        oled.print(env.weather_temp, 0);
        oled.print("C, ");
        oled.print(env.condition);
    }
    else
    {
        oled.print("Out: --C, --");
    }

    oled.display();
}

