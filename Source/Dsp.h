#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
// All modules are zero latency: no FFT, no lookahead.
namespace af {
constexpr float pi = 3.14159265f;
inline float db (float x)  { return 20.f * std::log10 (std::max (x, 1.0e-6f)); }
inline float lin (float d) { return std::pow (10.f, d / 20.f); }
inline float coef (float sec, float sr) { return 1.f - std::exp (-1.f / (sec * sr)); }

struct Biquad {
    float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1[2] {}, z2[2] {};
    enum Type { peak, highpass, lowpass, highpass1, none, bandpass };
    void set (Type t, float f, float q, float gainDb, float sr) {
        f = std::min (f, sr * 0.45f);
        if (t == none) { b0 = 1; b1 = b2 = a1 = a2 = 0; return; }
        if (t == highpass1) { float k = std::tan (pi * f / sr); b0 = 1 / (1 + k); b1 = -b0; b2 = a2 = 0; a1 = (k - 1) / (k + 1); return; }
        float w = 2 * pi * f / sr, c = std::cos (w), al = std::sin (w) / (2 * q), A = std::pow (10.f, gainDb / 40.f), a0;
        if (t == bandpass) { a0 = 1 + al; b0 = al / a0; b1 = 0; b2 = -al / a0; a1 = -2 * c / a0; a2 = (1 - al) / a0; return; }
        if (t == peak)          { a0 = 1 + al / A; b0 = 1 + al * A; b1 = -2 * c;  b2 = 1 - al * A; a2 = 1 - al / A; }
        else if (t == highpass) { a0 = 1 + al;     b0 = (1 + c) / 2; b1 = -(1 + c); b2 = b0;       a2 = 1 - al; }
        else                    { a0 = 1 + al;     b0 = (1 - c) / 2; b1 = 1 - c;    b2 = b0;       a2 = 1 - al; }
        b0 /= a0; b1 /= a0; b2 /= a0; a2 /= a0; a1 = -2 * c / a0;
    }
    float run (float x, int ch) {
        float y = b0 * x + z1[ch];
        z1[ch] = b1 * x - a1 * y + z2[ch];
        z2[ch] = b2 * x - a2 * y;
        return y;
    }
    float magDb (float f, float sr) const {
        auto z = std::polar (1.f, -2 * pi * f / sr);
        return db (std::abs ((b0 + b1 * z + b2 * z * z) / (1.f + a1 * z + a2 * z * z)));
    }
};

// 8-band downward expander with hold (perfect-reconstruction split)
struct Denoiser {
    float lp[7][2] {}, env[8] {}, g[8] { 1, 1, 1, 1, 1, 1, 1, 1 };
    int hold[8] {};
    int hist[8][241] {}, seen = 0; // level histogram for Learn, 0.5 dB steps
    void forget() { for (auto& h : hist) for (auto& x : h) x = 0; seen = 0; }
    void collect() { ++seen; for (int i = 0; i < 8; ++i) ++hist[i][std::min (240, std::max (0, (int) (-2 * db (env[i]))))]; }
    float noiseTop (int i) const { // level exceeded only 2 % of the time
        int c = 0;
        for (int k = 0; k <= 240; ++k) if ((c += hist[i][k]) > seen / 50) return -0.5f * k;
        return -120;
    }
    void run (float* s, const float* thr, float red, float relMs, float sr) {
        const float freq[7] { 100.f, 250.f, 500.f, 1000.f, 2000.f, 4000.f, 8000.f };
        float band[8][2];
        for (int c = 0; c < 2; ++c) {
            float rest = s[c];
            for (int i = 0; i < 7; ++i) {
                lp[i][c] += (1 - std::exp (-2 * pi * freq[i] / sr)) * (rest - lp[i][c]);
                band[i][c] = lp[i][c]; rest -= lp[i][c];
            }
            band[7][c] = rest;
        }
        s[0] = s[1] = 0;
        for (int i = 0; i < 8; ++i) {
            float p = std::max (std::abs (band[i][0]), std::abs (band[i][1]));
            env[i] += coef (p > env[i] ? 0.001f : 0.015f, sr) * (p - env[i]);
            float level = db (env[i]), target = 1;
            if (level >= thr[i]) hold[i] = (int) (0.02f * sr); // keeps word tails open
            if (hold[i] > 0) --hold[i];
            else target = lin (-std::min (red, std::max (0.f, thr[i] - level) * 2.f));
            g[i] += coef (target > g[i] ? 0.002f : relMs * 0.001f, sr) * (target - g[i]);
            for (int c = 0; c < 2; ++c) s[c] += band[i][c] * g[i];
        }
    }
};

inline float curve (float x, float thr, float ratio, float knee) { // returns gain reduction (<= 0 dB)
    float over = x - thr, slope = 1.f / ratio - 1.f;
    if (2 * over <= -knee) return 0;
    if (2 * over < knee) return slope * (over + knee / 2) * (over + knee / 2) / (2 * knee);
    return slope * over;
}

struct Comp {
    float gr = 0;
    float run (float* s, float thr, float ratio, float atk, float rel, float knee, float makeup, float mix, float sr) {
        float t = curve (db (std::max (std::abs (s[0]), std::abs (s[1]))), thr, ratio, knee);
        gr += coef ((t < gr ? atk : rel) * 0.001f, sr) * (t - gr);
        float g = 1 - mix + mix * lin (gr + makeup);
        s[0] *= g; s[1] *= g;
        return -gr;
    }
};

struct DeEsser {
    Biquad hp; float env = 0;
    float run (float* s, float thr, float range, float sr) {
        float h[2] { hp.run (s[0], 0), hp.run (s[1], 1) };
        float p = std::max (std::abs (h[0]), std::abs (h[1]));
        env += coef (p > env ? 0.0005f : 0.05f, sr) * (p - env);
        float red = std::min (range, std::max (0.f, db (env) - thr) * 0.75f);
        for (int c = 0; c < 2; ++c) s[c] -= h[c] * (1 - lin (-red));
        return red;
    }
};

// Opto style: ~10 ms attack, two-stage, program-dependent release
struct Opto {
    Biquad sc, warm, air; float env = 0, gr = 0, memory = 0, dcIn[2] {}, dcOut[2] {};
    float run (float* s, float peakRed, bool limit, float gain, float color, float sr) {
        float p = std::max (std::abs (sc.run (s[0], 0)), std::abs (sc.run (s[1], 1)));
        env += coef (p > env ? 0.001f : 0.02f, sr) * (p - env);
        float t = peakRed > 0 ? -curve (db (env), -0.4f * peakRed, limit ? 20.f : 3.f, 10.f) : 0.f;
        float tau = t > gr ? 0.01f : (gr > 0.5f * memory ? 0.06f : std::min (5.f, 0.5f + 0.3f * memory));
        gr += coef (tau, sr) * (t - gr);
        memory += coef (2.f, sr) * (gr - memory);
        float g = lin (gain - gr);
        warm.set (Biquad::peak, 180.f, 0.5f, 2.f * color, sr);
        air.set (Biquad::peak, 3000.f, 0.5f, 1.2f * color, sr);
        // asymmetric triode-like curve: mostly 2nd harmonic, unity gain for small signals
        const float k = 3.f, bias = 0.25f, t0 = std::tanh (k * bias), norm = k * (1 - t0 * t0);
        for (int c = 0; c < 2; ++c) {
            float x = s[c] * g;
            float tube = (std::tanh (k * (x + bias)) - t0) / norm;
            float y = x + color * (tube - x);
            dcOut[c] = y - dcIn[c] + 0.9995f * dcOut[c]; dcIn[c] = y; // removes DC offset
            s[c] = air.run (warm.run (dcOut[c], c), c);
        }
        return gr;
    }
};

// Collects 10 s of voice. Bands: 0-3 = style EQ bands, 4 = 1 kHz reference, 5 = sibilance
struct Listener {
    Biquad bp[6]; int done = 0, n = 0, frames = 0, hist[61] {}, shist[61] {};
    double band[6] {}, sum[6] {}, energy = 0; float pk = 0, spk = 0;
    void start (const float* f, float sr) {
        *this = {};
        for (int i = 0; i < 4; ++i) bp[i].set (Biquad::bandpass, f[i], 1.4f, 0, sr);
        bp[4].set (Biquad::bandpass, 1000.f, 1.4f, 0, sr); bp[5].set (Biquad::bandpass, 7000.f, 1.4f, 0, sr);
    }
    bool push (float x, float sr) {
        energy += x * x; pk = std::max (pk, std::abs (x));
        for (int i = 0; i < 6; ++i) { float y = bp[i].run (x, 0); band[i] += y * y; if (i == 5) spk = std::max (spk, std::abs (y)); }
        if (++n >= (int) (sr / 20)) {
            if (db ((float) std::sqrt (energy / n)) > -45) { // voiced frames only
                ++frames;
                for (int i = 0; i < 6; ++i) sum[i] += band[i] / n;
                ++hist[std::min (60, std::max (0, (int) -db (pk)))]; ++shist[std::min (60, std::max (0, (int) -db (spk)))];
            }
            for (auto& b : band) b = 0;
            energy = 0; pk = spk = 0; n = 0;
        }
        return ++done >= (int) (10 * sr);
    }
    float loud (const int* h) const { // level exceeded by 5 % of voiced frames
        int c = 0;
        for (int i = 0; i <= 60; ++i) if ((c += h[i]) > frames / 20) return (float) -i;
        return -60;
    }
    float bandDb (int i) const { return 10 * std::log10 ((float) (sum[i] / std::max (1, frames)) + 1.0e-12f); }
};

// Instant-attack sample-peak limiter
struct Limiter {
    float g = 1;
    float run (float* s, float drive, float ceiling, float rel, float sr) {
        s[0] *= lin (drive); s[1] *= lin (drive);
        float p = std::max (std::abs (s[0]), std::abs (s[1])), c = lin (ceiling);
        g = std::min (p > c ? c / p : 1.f, g + coef (rel * 0.001f, sr) * (1 - g));
        s[0] *= g; s[1] *= g;
        return -db (g);
    }
};
}
