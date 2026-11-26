#include "aq_model.h"

#include <Arduino.h>
#include <math.h>

#include "config.h"          // DHT_ERROR_VALUE_HALF
#include "aq_model_data.h"   // g_air_quality_model[], g_air_quality_model_len
#include "aq_norm_params.h"  // AQ_NORM_MEAN/STD, AQ_INPUT_SCALE/ZERO_POINT, ...

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace
{

// Tensor arena: the working memory for the interpreter (activations, not the
// weights - those live in flash). This model measures 3,004 bytes in use, so
// 8 KB leaves ample headroom for future growth while saving ~24 KB of RAM
// versus a blind 32 KB guess. If aq_model_init() ever fails it reports the
// size actually required; raise this only to that number plus a small margin.
constexpr int kTensorArenaSize = 8 * 1024;
alignas(16) uint8_t g_tensor_arena[kTensorArenaSize];

const tflite::Model *g_model = nullptr;
tflite::MicroInterpreter *g_interpreter = nullptr;
TfLiteTensor *g_input = nullptr;
TfLiteTensor *g_output = nullptr;

// Ring buffer of raw (un-normalised) samples, laid out [timestep][channel].
float g_raw[AQ_WINDOW_SIZE][AQ_N_CHANNELS];
int g_head = 0;   // next write position
int g_fill = 0;   // how many valid samples (0..AQ_WINDOW_SIZE)

float g_last_conf = 0.0f;
bool g_ready = false;

// Clamp a normalised z-score into the int8 range. Without this, a single
// out-of-range reading (a sensor spike) wraps around and makes the model
// confidently wrong.
inline int8_t quantize(float x_norm)
{
    float q = roundf(x_norm / AQ_INPUT_SCALE) + (float)AQ_INPUT_ZERO_POINT;
    if (q < -128.0f) q = -128.0f;
    if (q > 127.0f) q = 127.0f;
    return (int8_t)q;
}

} // namespace

bool aq_model_init()
{
    g_model = tflite::GetModel(g_air_quality_model);
    if (g_model->version() != TFLITE_SCHEMA_VERSION)
    {
        Serial.print("# [ml] schema mismatch: model=");
        Serial.print(g_model->version());
        Serial.print(" runtime=");
        Serial.println(TFLITE_SCHEMA_VERSION);
        return false;
    }

    // Exactly the ops in this graph. Adding an unused one costs flash, so the
    // list is kept in step with inspect_tflite.py's output:
    //   TRANSPOSE, RESHAPE, CONV_2D, MAX_POOL_2D, AVERAGE_POOL_2D, FULLY_CONNECTED
    static tflite::MicroMutableOpResolver<6> resolver;
    resolver.AddTranspose();
    resolver.AddReshape();
    resolver.AddConv2D();
    resolver.AddMaxPool2D();
    resolver.AddAveragePool2D();
    resolver.AddFullyConnected();

    static tflite::MicroInterpreter static_interpreter(
        g_model, resolver, g_tensor_arena, kTensorArenaSize);

    g_interpreter = &static_interpreter;

    if (g_interpreter->AllocateTensors() != kTfLiteOk)
    {
        Serial.print("# [ml] AllocateTensors failed. Arena=");
        Serial.print(kTensorArenaSize);
        Serial.print(" bytes, used=");
        Serial.println(g_interpreter->arena_used_bytes());
        g_interpreter = nullptr;
        return false;
    }

    g_input = g_interpreter->input(0);
    g_output = g_interpreter->output(0);

    if (g_input == nullptr || g_output == nullptr)
    {
        Serial.println("# [ml] null input/output tensor");
        g_interpreter = nullptr;
        return false;
    }

    // The header and the model must agree, otherwise every prediction is
    // silently garbage. Fail loudly at boot instead.
    const int expected_in = AQ_N_CHANNELS * AQ_WINDOW_SIZE;
    if ((int)g_input->bytes != expected_in)
    {
        Serial.print("# [ml] input tensor is ");
        Serial.print(g_input->bytes);
        Serial.print(" bytes, header expects ");
        Serial.println(expected_in);
        g_interpreter = nullptr;
        return false;
    }

    Serial.print("# [ml] model loaded: ");
    Serial.print(g_air_quality_model_len);
    Serial.print(" bytes, arena ");
    Serial.print(g_interpreter->arena_used_bytes());
    Serial.print("/");
    Serial.print(kTensorArenaSize);
    Serial.print(" B, input ");
    Serial.print(g_input->dims->data[1]);
    Serial.print("x");
    Serial.println(g_input->dims->data[2]);

    aq_model_reset();
    return true;
}

void aq_model_reset()
{
    g_head = 0;
    g_fill = 0;
    g_ready = false;
    g_last_conf = 0.0f;
}

void aq_model_push(uint16_t pm1_cf1, uint16_t pm25_cf1, uint16_t pm10_cf1,
                   uint16_t pm1_atm, uint16_t pm25_atm, uint16_t pm10_atm,
                   uint16_t n03, uint16_t n05, uint16_t n10,
                   uint16_t n25, uint16_t n50, uint16_t n100,
                   int mq135_raw, float temp_c, float hum_pct)
{
    float *row = g_raw[g_head];

    row[0] = (float)pm1_cf1;
    row[1] = (float)pm25_cf1;
    row[2] = (float)pm10_cf1;
    row[3] = (float)pm1_atm;
    row[4] = (float)pm25_atm;
    row[5] = (float)pm10_atm;
    row[6] = (float)n03;
    row[7] = (float)n05;
    row[8] = (float)n10;
    row[9] = (float)n25;
    row[10] = (float)n50;
    row[11] = (float)n100;
    row[12] = (float)mq135_raw;

    // A failed DHT read gives -999. Substitute the training mean so the
    // channel is neutral instead of an extreme outlier that would blow the
    // z-score past the int8 range.
    row[13] = (temp_c <= DHT_ERROR_VALUE_HALF) ? AQ_NORM_MEAN[13] : temp_c;
    row[14] = (hum_pct <= DHT_ERROR_VALUE_HALF) ? AQ_NORM_MEAN[14] : hum_pct;

    g_head = (g_head + 1) % AQ_WINDOW_SIZE;
    if (g_fill < AQ_WINDOW_SIZE)
    {
        g_fill++;
    }
    g_ready = (g_fill == AQ_WINDOW_SIZE);
}

int aq_model_fill() { return g_fill; }

bool aq_model_ready() { return g_ready; }

float aq_model_last_confidence() { return g_last_conf; }

AirStatus aq_model_predict(float *probs)
{
    if (!g_ready || g_interpreter == nullptr || g_input == nullptr)
    {
        if (probs)
            for (int i = 0; i < AQ_N_CLASSES; i++)
                probs[i] = 1.0f / AQ_N_CLASSES;
        return AIR_GOOD;
    }

    // The buffer is a ring: oldest sample sits at g_head once it is full.
    // Write channel-first into the input tensor: index = c*WINDOW + t.
    int8_t *dst = g_input->data.int8;
    for (int t = 0; t < AQ_WINDOW_SIZE; t++)
    {
        int src = (g_head + t) % AQ_WINDOW_SIZE;
        for (int c = 0; c < AQ_N_CHANNELS; c++)
        {
            float z = (g_raw[src][c] - AQ_NORM_MEAN[c]) / AQ_NORM_STD[c];
            dst[c * AQ_WINDOW_SIZE + t] = quantize(z);
        }
    }

    if (g_interpreter->Invoke() != kTfLiteOk)
    {
        Serial.println("# [ml] Invoke failed");
        return AIR_GOOD;
    }

    // Dequantise logits, then softmax so the numbers mean "probability".
    int8_t *out = g_output->data.int8;
    float logits[AQ_N_CLASSES];
    float maxlogit = -1e9f;
    for (int i = 0; i < AQ_N_CLASSES; i++)
    {
        logits[i] = ((float)out[i] - (float)AQ_OUTPUT_ZERO_POINT) * AQ_OUTPUT_SCALE;
        if (logits[i] > maxlogit)
            maxlogit = logits[i];
    }

    float sum = 0.0f;
    float p[AQ_N_CLASSES];
    for (int i = 0; i < AQ_N_CLASSES; i++)
    {
        p[i] = expf(logits[i] - maxlogit); // subtract max for stability
        sum += p[i];
    }

    int best = 0;
    float best_p = 0.0f;
    for (int i = 0; i < AQ_N_CLASSES; i++)
    {
        p[i] /= sum;
        if (probs)
            probs[i] = p[i];
        if (p[i] > best_p)
        {
            best_p = p[i];
            best = i;
        }
    }

    g_last_conf = best_p;

    switch (best)
    {
    case 0:
        return AIR_GOOD;
    case 1:
        return AIR_MODERATE;
    default:
        return AIR_POOR;
    }
}
