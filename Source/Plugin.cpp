#include <juce_audio_utils/juce_audio_utils.h>
#include "Dsp.h"
using namespace juce;

constexpr int numMods = 7;
static const char* modNames[numMods] { "Denoiser", "EQ", "Comp", "De-esser", "AF-2A", "Air", "Limiter" };
struct P { const char *id, *name; int mod; float lo, hi, def, skew; const char* unit; };
enum { dnThr, dnRed, dnRel, hpf, lpf, f1, g1, q1, f2, g2, q2, f3, g3, q3, f4, g4, q4, hpS, hpOn, lpOn,
       cThr, cRat, cAtk, cRel, cKnee, cMake, cMix, dsF, dsThr, dsRange, oPeak, oGain, oLim, oSc, oCol, airMid, airHigh, airTrim, airLink,
       lDrive, lCeil, lRel, on0, numP = on0 + numMods };
#define BAND(n, f) {"f" #n, "B" #n " Freq", 1, 20, 20000, f, 1000, " Hz"}, {"g" #n, "B" #n " Gain", 1, -18, 18, 0, 0, " dB"}, {"q" #n, "B" #n " Q", 1, 0.2f, 10, 1, 1, ""}
static const P params[on0] {
    {"dnThr","Threshold",0,-90,-20,-55,0," dB"}, {"dnRed","Reduction",0,0,30,18,0," dB"}, {"dnRel","Release",0,5,200,25,40," ms"},
    {"hpf","Low cut",1,20,1000,80,120," Hz"}, {"lpf","High cut",1,1000,20000,20000,6000," Hz"},
    BAND(1, 100), BAND(2, 400), BAND(3, 2500), BAND(4, 8000), {"hpS","Low cut slope",1,0,2,0,0,""}, {"hpOn","Low cut On",1,0,1,1,0,""}, {"lpOn","High cut On",1,0,1,1,0,""},
    {"cThr","Threshold",2,-60,0,-18,0," dB"}, {"cRat","Ratio",2,1,20,3,4,":1"}, {"cAtk","Attack",2,0.1f,100,10,10," ms"},
    {"cRel","Release",2,10,1000,100,150," ms"}, {"cKnee","Knee",2,0.1f,18,3,0," dB"}, {"cMake","Make-up",2,0,24,0,0," dB"}, {"cMix","Mix",2,0,100,100,0," %"},
    {"dsF","Frequency",3,2000,12000,6000,0," Hz"}, {"dsThr","Threshold",3,-60,0,-30,0," dB"}, {"dsRange","Range",3,0,18,8,0," dB"},
    {"oPeak","Peak reduction",4,0,100,35,0,""}, {"oGain","Gain",4,0,30,0,0," dB"}, {"oLim","Limit mode",4,0,1,0,0,""}, {"oSc","SC filter",4,20,500,60,100," Hz"}, {"oCol","Color",4,0,100,40,0," %"},
    {"airMid","Mid Air",5,0,100,0,0," %"}, {"airHigh","High Air",5,0,100,0,0," %"}, {"airTrim","Trim",5,-12,12,0,0," dB"}, {"airLink","Air Link",5,0,1,0,0,""},
    {"lDrive","Input",6,0,18,0,0," dB"}, {"lCeil","Ceiling",6,-12,0,-1,0," dB"}, {"lRel","Release",6,10,500,80,100," ms"} };

static const float presets[6][15] {
    { 85, 1, 15500, 190, -2.5, 1.4, 125, 2, 1.2, 3200, 2.5, 1.5, 7200, -2, 2.5 },
    { 115, 1, 16500, 260, -2.5, 1.5, 180, 1.5, 1.2, 3800, 2, 1.6, 6800, -3, 3 },
    { 80, 0, 18000, 310, -2, 1.4, 140, 2, 1.1, 2800, 2.5, 1.3, 11500, 2.5, 0.9 },
    { 105, 0, 19000, 290, -2, 1.5, 3400, 2, 1.4, 5800, -2, 2.4, 12500, 3, 0.8 },
    { 75, 0, 18500, 130, 2.5, 1, 380, -2.5, 1.6, 2400, 1.5, 1.2, 12000, 3.5, 0.8 },
    { 95, 2, 17500, 150, 2, 1.3, 340, -3, 1.7, 4200, 3.5, 1.6, 9500, 2, 1.2 },
};

// thr, ratio, attack, release, knee, make-up, mix
static const float compSet[6][7] {
    { -20, 3, 10, 120, 6, 3, 100 }, { -20, 3, 8, 110, 6, 3, 100 }, { -18, 2.5f, 20, 180, 8, 3, 100 },
    { -18, 2.2f, 18, 160, 8, 3, 100 }, { -20, 3, 15, 100, 6, 4, 100 }, { -22, 4, 5, 70, 4, 5, 100 } };
// peak reduction, gain, color, SC filter
static const float optoSet[6][4] { { 40, 3, 35, 100 }, { 38, 3, 30, 140 }, { 35, 3, 50, 90 }, { 32, 3, 40, 120 }, { 42, 4, 60, 90 }, { 50, 5, 50, 110 } };

static bool noKnob (int i) { return i == oLim || i == hpS || i == hpOn || i == lpOn || i == airLink; }

struct Strip : AudioProcessor {
    AudioProcessorValueTreeState state;
    std::atomic<float>* v[numP] {};
    std::atomic<float> inPk[numMods] {}, outPk[numMods] {}, grPk[numMods] {};
    af::Denoiser dn; af::Biquad eq[7]; af::Comp comp; af::DeEsser ds; af::Opto opto; af::Limiter limiter;
    float sr = 48000;
    af::Biquad airHp[2];
    std::atomic<float> airIn { -100.f }, airOut { -100.f }; float airE[2] {};
    std::atomic<float> ring[2048] {}; // post-EQ signal, for the display only
    std::atomic<int> ringPos { 0 };
    std::atomic<float> noise[8] { -999.f, -999.f, -999.f, -999.f, -999.f, -999.f, -999.f, -999.f };
    af::Listener lis; float lisFreq[4] {};
    std::atomic<int> listenState { 0 }; std::atomic<float> heard { 0 };
    std::atomic<bool> learnRequest { false }, learning { false };
    int learnLeft = 0, learnCount = 0; double learnSum[8] {};

    static AudioProcessorValueTreeState::ParameterLayout layout() {
        AudioProcessorValueTreeState::ParameterLayout l;
        for (int i = 0; i < on0; ++i) {
            auto& p = params[i];
            if (i == oLim || i == airLink || i == hpOn || i == lpOn) { l.add (std::make_unique<AudioParameterBool> (ParameterID { p.id, 1 }, p.name, p.def > 0.5f)); continue; }
            if (i == hpS) { l.add (std::make_unique<AudioParameterChoice> (ParameterID { p.id, 1 }, p.name, StringArray { "12 dB/oct", "18 dB/oct", "24 dB/oct" }, 0)); continue; }
            NormalisableRange<float> r (p.lo, p.hi, 0.1f);
            if (p.skew != 0) r.setSkewForCentre (p.skew);
            l.add (std::make_unique<AudioParameterFloat> (ParameterID { p.id, 1 }, p.name, r, p.def));
        }
        for (int m = 0; m < numMods; ++m)
            l.add (std::make_unique<AudioParameterBool> (ParameterID { "on" + String (m), 1 }, String (modNames[m]) + " On", true));
        return l;
    }
    Strip() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo()).withOutput ("Out", AudioChannelSet::stereo())),
              state (*this, nullptr, "s", layout()) {
        for (int i = 0; i < numP; ++i) v[i] = state.getRawParameterValue (i < on0 ? String (params[i].id) : "on" + String (i - on0));
    }
    float get (int i) const { return v[i]->load(); }
    bool isBusesLayoutSupported (const BusesLayout& l) const override {
        auto o = l.getMainOutputChannelSet();
        return o == l.getMainInputChannelSet() && (o == AudioChannelSet::mono() || o == AudioChannelSet::stereo());
    }
    void prepareToPlay (double rate, int) override {
        sr = (float) rate; dn = {}; comp = {}; ds = {}; opto = {}; limiter = {};
        for (auto& b : eq) b = {};
        setLatencySamples (0); learnLeft = 0; learning = false; listenState = 0;
    }
    void releaseResources() override {}
    void updateEq (af::Biquad* b, float rate) const {
        const int slope = (int) get (hpS); // Butterworth 12 / 18 / 24 dB per octave
        b[0].set (slope == 1 ? af::Biquad::highpass1 : af::Biquad::highpass, get (hpf), slope == 2 ? 0.541f : 0.707f, 0, rate);
        b[1].set (slope == 0 ? af::Biquad::none : af::Biquad::highpass, get (hpf), slope == 2 ? 1.307f : 1.0f, 0, rate);
        b[2].set (af::Biquad::lowpass, get (lpf), 0.707f, 0, rate);
        if (get (hpOn) < 0.5f) { b[0].set (af::Biquad::none, 100, 1, 0, rate); b[1].set (af::Biquad::none, 100, 1, 0, rate); }
        if (get (lpOn) < 0.5f) b[2].set (af::Biquad::none, 100, 1, 0, rate);
        for (int i = 0; i < 4; ++i) b[3 + i].set (af::Biquad::peak, get (f1 + 3 * i), get (q1 + 3 * i), get (g1 + 3 * i), rate);
    }
    void processBlock (AudioBuffer<float>& buf, MidiBuffer&) override {
        ScopedNoDenormals nd;
        updateEq (eq, sr);
        airHp[0].set (af::Biquad::highpass1, 2700.f, 1, 0, sr); airHp[1].set (af::Biquad::highpass1, 8000.f, 1, 0, sr);
        const float airM = get (airMid) * 0.01f * 1.5f, airH = get (airHigh) * 0.01f * 2.2f, airG = af::lin (get (airTrim));
        const float airC = af::coef (0.4f, sr);
        ds.hp.set (af::Biquad::highpass, get (dsF), 0.707f, 0, sr);
        opto.sc.set (af::Biquad::highpass, get (oSc), 0.707f, 0, sr);
        float in[numMods] {}, out[numMods] {}, gr[numMods] {};
        if (learnRequest.exchange (false)) {
            learnLeft = (int) (3 * sr); learnCount = 0; learning = true;
            dn.forget();
        }
        if (listenState == 1) { lis.start (lisFreq, sr); listenState = 2; }
        bool hearing = listenState == 2;
        float dnT[8]; // learned floor + 6 dB; the Threshold knob then trims around it
        for (int i = 0; i < 8; ++i) dnT[i] = noise[i] > -900.f ? noise[i] + 10 + get (dnThr) + 55 : get (dnThr);
        auto* L = buf.getWritePointer (0);
        auto* R = buf.getWritePointer (buf.getNumChannels() > 1 ? 1 : 0);
        for (int n = 0; n < buf.getNumSamples(); ++n) {
            float s[2] { L[n], R[n] };
            for (int m = 0; m < numMods; ++m) {
                in[m] = jmax (in[m], std::abs (s[0]), std::abs (s[1]));
                if (m == 1 && hearing && lis.push (0.5f * (s[0] + s[1]), sr)) { hearing = false; listenState = 3; }
                const float before = 0.5f * (s[0] + s[1]);
                if (get (on0 + m) > 0.5f) {
                    float r = 0;
                    if (m == 0) { float x = std::abs (s[0]) + 1.0e-6f; dn.run (s, dnT, get (dnRed), get (dnRel), sr);
                        if (learnLeft > 0) {
                            if (learnLeft < (int) (2.7f * sr)) dn.collect();
                            if (--learnLeft == 0) { for (int i = 0; i < 8; ++i) noise[i] = dn.noiseTop (i); learning = false; }
                        }
                        float sum = 0; for (float q : dn.g) sum += q; r = jmax (0.f, -af::db (sum / 8)); ignoreUnused (x); }
                    if (m == 1) for (auto& b : eq) { s[0] = b.run (s[0], 0); s[1] = b.run (s[1], 1); }
                    if (m == 2) r = comp.run (s, get (cThr), get (cRat), get (cAtk), get (cRel), get (cKnee), get (cMake), get (cMix) * 0.01f, sr);
                    if (m == 3) r = ds.run (s, get (dsThr), get (dsRange), sr);
                    if (m == 4) r = opto.run (s, get (oPeak), get (oLim) > 0.5f, get (oGain), get (oCol) * 0.01f, sr);
                    if (m == 5) for (int c = 0; c < 2; ++c) s[c] = (s[c] + airM * airHp[0].run (s[c], c) + airH * airHp[1].run (s[c], c)) * airG;
                    if (m == 6) r = limiter.run (s, get (lDrive), get (lCeil), get (lRel), sr);
                    gr[m] = jmax (gr[m], r);
                }
                if (m == 5) {
                    const float after = 0.5f * (s[0] + s[1]);
                    airE[0] += airC * (before * before - airE[0]); airE[1] += airC * (after * after - airE[1]);
                }
                if (m == 1) {
                    int w = ringPos.load();
                    ring[w] = 0.5f * (s[0] + s[1]); ringPos = (w + 1) & 2047;
                }
                out[m] = jmax (out[m], std::abs (s[0]), std::abs (s[1]));
            }
            L[n] = s[0]; if (R != L) R[n] = s[1];
        }
        airIn = 0.5f * af::db (airE[0]); airOut = 0.5f * af::db (airE[1]);
        if (hearing) heard = lis.done / (10 * sr);
        for (int m = 0; m < numMods; ++m) { inPk[m] = in[m]; outPk[m] = out[m]; grPk[m] = gr[m]; }
    }
    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "AF Strip"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    void getStateInformation (MemoryBlock& d) override { auto t = state.copyState();
        for (int i = 0; i < 8; ++i) t.setProperty ("nz98_" + String (i), noise[i].load(), nullptr);
        if (auto x = t.createXml()) copyXmlToBinary (*x, d);
    }
    void setStateInformation (const void* d, int n) override { if (auto x = getXmlFromBinary (d, n)) {
            auto t = ValueTree::fromXml (*x);
            for (int i = 0; i < 8; ++i) noise[i] = (float) t.getProperty ("nz98_" + String (i), -999.0);
            state.replaceState (t);
        }
    }
};

const Colour bg (0xff0a0f1c), panel (0xff172033), line (0xff2b3a58), blue (0xff2f9bff), text (0xffc3d0ee);

const Colour bandCol[4] { Colour (0xffff6b6b), Colour (0xff19e0c8), Colour (0xffffd23f), Colour (0xffa97bff) };

struct Look : LookAndFeel_V4 {
    Look() {
        setColour (Slider::textBoxTextColourId, text); setColour (Slider::textBoxOutlineColourId, line);
        setColour (Label::textColourId, text); setColour (ToggleButton::tickColourId, blue);
        setColour (ComboBox::backgroundColourId, panel); setColour (ComboBox::textColourId, text);
        setColour (ComboBox::outlineColourId, line); setColour (PopupMenu::backgroundColourId, panel);
        setColour (Slider::rotarySliderFillColourId, blue);
        setColour (TextButton::buttonOnColourId, blue); setColour (TextButton::textColourOnId, Colours::white);
        setColour (TextButton::buttonColourId, panel); setColour (TextButton::textColourOffId, text);
    }
    void drawRotarySlider (Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider& s) override {
        const auto col = s.findColour (Slider::rotarySliderFillColourId);
        auto b = Rectangle<int> (x, y, w, h).toFloat(); auto c = b.getCentre();
        float r = jmin (b.getWidth(), b.getHeight()) / 2 - 4, a = a0 + pos * (a1 - a0);
        Path back, val;
        back.addCentredArc (c.x, c.y, r, r, 0, a0, a1, true); val.addCentredArc (c.x, c.y, r, r, 0, a0, a, true);
        g.setColour (line); g.strokePath (back, PathStrokeType (4));
        g.setColour (col); g.strokePath (val, PathStrokeType (4));
        g.setGradientFill (ColourGradient (Colour (0xff2a3652), c.x, c.y - r, bg, c.x, c.y + r, false));
        g.fillEllipse (c.x - r + 6, c.y - r + 6, 2 * r - 12, 2 * r - 12);
        g.setColour (col); g.drawLine ({ c.getPointOnCircumference (r * 0.4f, a), c.getPointOnCircumference (r - 8, a) }, 2.5f);
    }
};

struct MicButton : Button {
    MicButton() : Button ("mic") {}
    void paintButton (Graphics& g, bool over, bool) override {
        g.setColour (over ? Colours::white : blue);
        g.drawEllipse (getLocalBounds().toFloat().reduced (1), 2);
        g.fillRoundedRectangle (13, 6, 8, 14, 4);
        Path u; u.addCentredArc (17, 16, 8, 8, 0, 1.57f, 4.71f, true); g.strokePath (u, PathStrokeType (2));
        g.drawLine (17, 24, 17, 28, 2); g.drawLine (12, 28, 22, 28, 2);
    }
};
struct Overlay : Component {
    String message; float progress = 0;
    ComboBox style; TextButton start { String::fromUTF8 ("\xec\x8b\x9c\xec\x9e\x91") }, cancel { String::fromUTF8 ("\xeb\x8b\xab\xea\xb8\xb0") };
    Overlay() { for (auto* c : { (Component*) &style, (Component*) &start, (Component*) &cancel }) addAndMakeVisible (c); }
    void resized() override { style.setBounds (380, 270, 240, 30); start.setBounds (380, 380, 115, 34); cancel.setBounds (505, 380, 115, 34); }
    void paint (Graphics& g) override {
        g.fillAll (bg.withAlpha (0.9f));
        g.setColour (panel); g.fillRoundedRectangle (240, 160, 520, 280, 12);
        g.setColour (text); g.setFont (20.f);
        g.drawFittedText (message, 260, 180, 480, 70, Justification::centred, 2);
        g.setColour (line); g.fillRect (300, 325, 400, 12);
        g.setColour (blue); g.fillRect (300.f, 325.f, 400 * progress, 12.f);
    }
};

struct Editor : AudioProcessorEditor, Timer {
    Strip& p; Look look; int open = -1;
    Slider knob[on0]; Label label[on0];
    ToggleButton limit { "Limit mode" }; ComboBox preset, slope, cPre, oPre;
    MicButton mic; Overlay overlay;
    TextButton hp { "ON" }, lp { "ON" }, undo { "Undo" }, link { "Link" };
    using Snap = std::array<float, lpOn - hpf + 2>; // EQ params + preset id
    std::vector<Snap> history; Snap committed {}, pending {}; int still = 0;
    Snap snapshot() {
        Snap v {};
        for (int i = hpf; i <= lpOn; ++i) v[(size_t) (i - hpf)] = p.get (i);
        v.back() = (float) preset.getSelectedId();
        return v;
    }
    void trackUndo() { // one step per finished drag, wheel move or preset
        auto now = snapshot();
        still = now == pending ? still + 1 : 0; pending = now;
        if (now != committed && still > 8 && ! ModifierKeys::getCurrentModifiers().isAnyMouseButtonDown()) {
            history.push_back (committed); committed = now;
            if (history.size() > 50) history.erase (history.begin());
        }
    }
    void undoEq() {
        auto now = snapshot();
        if (now == committed) { if (history.empty()) return; committed = history.back(); history.pop_back(); }
        for (int i = hpf; i <= lpOn; ++i) setP (i, committed[(size_t) (i - hpf)]);
        preset.setSelectedId ((int) committed.back(), dontSendNotification);
        p.state.state.setProperty ("preset", (int) committed.back(), nullptr);
        committed = pending = snapshot(); still = 0;
    }
    std::unique_ptr<ComboBoxParameterAttachment> slopeLink; TextButton power[numMods], learn { "Learn noise" };
    float compGr = 0, spec[151] {};
    void analyse() {
        constexpr int N = 2048;
        std::complex<float> x[N];
        int start = p.ringPos;
        for (int i = 0; i < N; ++i) x[i] = p.ring[(start + i) & (N - 1)].load() * (0.5f - 0.5f * std::cos (2 * af::pi * i / N));
        for (int i = 1, j = 0; i < N; ++i) {
            int bit = N >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap (x[i], x[j]);
        }
        for (int len = 2; len <= N; len <<= 1) {
            auto step = std::polar (1.f, -2 * af::pi / len);
            for (int i = 0; i < N; i += len) {
                std::complex<float> w (1, 0);
                for (int k = 0; k < len / 2; ++k, w *= step) {
                    auto u = x[i + k], v = x[i + k + len / 2] * w;
                    x[i + k] = u + v; x[i + k + len / 2] = u - v;
                }
            }
        }
        for (int i = 0; i <= 150; ++i) {
            float lo = 20 * std::pow (1000.f, i / 150.f) * N / p.sr, hi = 20 * std::pow (1000.f, (i + 1) / 150.f) * N / p.sr;
            int a = jlimit (1, N / 2 - 1, (int) lo), z = jlimit (a, N / 2 - 1, (int) hi);
            float mag = 0;
            for (int k = a; k <= z; ++k) mag = jmax (mag, std::abs (x[k]));
            float d = jmax (-80.f, af::db (mag * 4 / N));
            spec[i] = d > spec[i] ? d : spec[i] + 0.25f * (d - spec[i]);
        }
    }
    std::unique_ptr<ShapeButton> expand[numMods]; TextButton back { "< All modules" };
    std::vector<std::unique_ptr<SliderParameterAttachment>> sa;
    std::vector<std::unique_ptr<ButtonParameterAttachment>> ba;
    float hist[numMods][120] {}, inM[numMods] {}, outM[numMods] {};

    Editor (Strip& s) : AudioProcessorEditor (s), p (s) {
        std::fill (std::begin (spec), std::end (spec), -80.f);
        setLookAndFeel (&look);
        auto param = [&] (const String& id) -> RangedAudioParameter& { return *p.state.getParameter (id); };
        for (int i = 0; i < on0; ++i) {
            if (noKnob (i)) continue;
            knob[i].setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            knob[i].setTextBoxStyle (Slider::TextBoxBelow, false, 76, 20);
            sa.push_back (std::make_unique<SliderParameterAttachment> (param (params[i].id), knob[i]));
            knob[i].textFromValueFunction = [i] (double x) { return String (x, 1) + params[i].unit; };
            knob[i].updateText();
            label[i].setText (params[i].name, dontSendNotification); label[i].setJustificationType (Justification::centred);
            addChildComponent (knob[i]); addChildComponent (label[i]);
            if (i >= f1 && i <= q4) {
                knob[i].setColour (Slider::rotarySliderFillColourId, bandCol[(i - f1) / 3]);
                label[i].setColour (Label::textColourId, bandCol[(i - f1) / 3]);
            }
        }
        addChildComponent (limit); ba.push_back (std::make_unique<ButtonParameterAttachment> (param ("oLim"), limit));
        for (int m = 0; m < numMods; ++m) {
            power[m].setClickingTogglesState (true); addAndMakeVisible (power[m]);
            ba.push_back (std::make_unique<ButtonParameterAttachment> (param ("on" + String (m)), power[m]));
            expand[m] = std::make_unique<ShapeButton> ("open", Colours::transparentBlack, blue.withAlpha (0.4f), blue);
            Path sq; sq.addRectangle (0, 0, 12, 12);
            expand[m]->setShape (sq, false, true, false); expand[m]->setOutline (blue, 2);
            expand[m]->onClick = [this, m] { show (m); };
            addAndMakeVisible (*expand[m]);
        }
        learn.onClick = [this] {
            auto set = [this] (const String& id, float val) { auto* q = p.state.getParameter (id); q->setValueNotifyingHost (q->convertTo0to1 (val)); };
            set ("on0", 1.f); set ("dnThr", -55.f); p.learnRequest = true;
        };
        addAndMakeVisible (learn);
        setupPreset (preset, "preset", 0); setupPreset (cPre, "compPreset", 1); setupPreset (oPre, "optoPreset", 2);
        overlay.style.addItemList (styles(), 1); overlay.style.setSelectedId (1);
        overlay.start.onClick = [this] { startListening(); };
        overlay.cancel.onClick = [this] { p.listenState = 0; overlay.setVisible (false); };
        mic.onClick = [this] {
            overlay.message = String::fromUTF8 ("\xec\x8a\xa4\xed\x83\x80\xec\x9d\xbc\xec\x9d\x84\x20\xea\xb3\xa0\xeb\xa5\xb4\xea\xb3\xa0\x20\xec\x8b\x9c\xec\x9e\x91\xec\x9d\x84\x20\xeb\x88\x84\xeb\xa5\xb8\x20\xeb\x92\xa4\x2c\x20\x31\x30\xec\xb4\x88\xea\xb0\x84\x20\xeb\x85\xb8\xeb\x9e\x98\x20\xed\x98\xb9\xec\x9d\x80\x20\xeb\x8c\x80\xec\x82\xac\xeb\xa5\xbc\x20\xed\x95\xb4\xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94");
            overlay.progress = 0; overlay.start.setEnabled (true); overlay.setVisible (true); overlay.toFront (false);
        };
        addAndMakeVisible (mic);
        slope.addItemList ({ "12 dB/oct", "18 dB/oct", "24 dB/oct" }, 1);
        slopeLink = std::make_unique<ComboBoxParameterAttachment> (param ("hpS"), slope);
        addChildComponent (slope);
        back.onClick = [this] { show (-1); }; addChildComponent (back);
        hp.setClickingTogglesState (true); lp.setClickingTogglesState (true); link.setClickingTogglesState (true);
        ba.push_back (std::make_unique<ButtonParameterAttachment> (param ("hpOn"), hp));
        ba.push_back (std::make_unique<ButtonParameterAttachment> (param ("lpOn"), lp));
        ba.push_back (std::make_unique<ButtonParameterAttachment> (param ("airLink"), link));
        addChildComponent (hp); addChildComponent (lp); addChildComponent (link); addAndMakeVisible (undo);
        undo.onClick = [this] { undoEq(); };
        for (auto pair : { std::pair<int, int> { airMid, airHigh }, std::pair<int, int> { airHigh, airMid } })
            knob[pair.first].onValueChange = [this, pair] {
                if (link.getToggleState() && knob[pair.first].isMouseOverOrDragging (true))
                    setP (pair.second, (float) knob[pair.first].getValue());
            };
        committed = pending = snapshot();
        addChildComponent (overlay);
        setSize (1000, 580); startTimerHz (30);
    }
    ~Editor() override { setLookAndFeel (nullptr); }
    static StringArray styles() {
        return { String::fromUTF8 ("\x31\x2e\x20\xeb\x82\xa8\xec\x9e\x90\x20\xed\x86\xa0\xed\x81\xac"), String::fromUTF8 ("\x32\x2e\x20\xec\x97\xac\xec\x9e\x90\x20\xed\x86\xa0\xed\x81\xac"), String::fromUTF8 ("\x33\x2e\x20\xeb\x82\xa8\xec\x9e\x90\x20\xeb\xb0\x9c\xeb\x9d\xbc\xeb\x93\x9c"), String::fromUTF8 ("\x34\x2e\x20\xec\x97\xac\xec\x9e\x90\x20\xeb\xb0\x9c\xeb\x9d\xbc\xeb\x93\x9c"), String::fromUTF8 ("\x35\x2e\x20\x52\x26\x42"), String::fromUTF8 ("\x36\x2e\x20\xed\x9e\x99\xed\x95\xa9") };
    }
    void setP (int i, float val) { auto* q = p.state.getParameter (params[i].id); q->setValueNotifyingHost (q->convertTo0to1 (val)); }
    void setupPreset (ComboBox& box, const char* key, int kind) {
        box.addItem ("Default", 7); box.addItemList (styles(), 1); box.setTextWhenNothingSelected ("Preset");
        box.setSelectedId ((int) p.state.state.getProperty (key, 0), dontSendNotification);
        box.onChange = [this, &box, kind] { applyPreset (kind, box.getSelectedId()); };
        addAndMakeVisible (box);
    }
    void applyPreset (int kind, int id) { // kind: 0 EQ, 1 Comp, 2 AF-2A
        if (id < 1 || id > 7) return;
        if (id == 7) { // back to "nothing applied"
            const int first[] { hpf, cThr, oPeak }, last[] { lpOn, cMix, oCol };
            for (int i = first[kind]; i <= last[kind]; ++i) {
                float val = params[i].def;
                if (i == hpOn || i == lpOn || i == cThr || i == cMake || i == oPeak || i == oCol) val = 0;
                if (i == cRat) val = 1;
                if (i == cKnee) val = 0.1f;
                setP (i, val);
            }
            if (kind == 2) setP (oLim, 0);
        }
        if (id < 7 && kind == 0) {
            const float* v = presets[id - 1];
            setP (hpOn, 1); setP (lpOn, 1); setP (hpf, v[0]); setP (hpS, v[1]); setP (lpf, v[2]);
            for (int i = 0; i < 12; ++i) setP (f1 + i, v[3 + i]);
        }
        if (id < 7 && kind == 1) for (int i = 0; i < 7; ++i) setP (cThr + i, compSet[id - 1][i]);
        if (id < 7 && kind == 2) { const float* v = optoSet[id - 1]; setP (oPeak, v[0]); setP (oGain, v[1]); setP (oCol, v[2]); setP (oSc, v[3]); setP (oLim, 0); }
        const char* keys[] { "preset", "compPreset", "optoPreset" };
        p.state.state.setProperty (keys[kind], id, nullptr);
        (kind == 0 ? preset : kind == 1 ? cPre : oPre).setSelectedId (id, dontSendNotification);
    }
    void startListening() {
        const int id = overlay.style.getSelectedId();
        if (id < 1) return;
        for (int i = 0; i < 4; ++i) p.lisFreq[i] = presets[id - 1][3 + 3 * i];
        p.heard = 0; p.listenState = 1; overlay.start.setEnabled (false);
        overlay.message = String::fromUTF8 ("\x31\x30\xec\xb4\x88\xea\xb0\x84\x20\xeb\x85\xb8\xeb\x9e\x98\x20\xed\x98\xb9\xec\x9d\x80\x20\xeb\x8c\x80\xec\x82\xac\xeb\xa5\xbc\x20\xed\x95\xb4\xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94");
    }
    void finishListening() { // rule-based: style preset, then fit to the measured voice
        p.listenState = 0; overlay.start.setEnabled (true);
        const auto& a = p.lis;
        if (a.frames < 40) { overlay.message = String::fromUTF8 ("\xeb\xaa\xa9\xec\x86\x8c\xeb\xa6\xac\xea\xb0\x80\x20\xec\x9e\x91\xea\xb1\xb0\xeb\x82\x98\x20\xec\xa7\xa7\xec\x95\x84\xec\x9a\x94\x2e\x20\xec\x9e\x85\xeb\xa0\xa5\x20\xeb\xa0\x88\xeb\xb2\xa8\xec\x9d\x84\x20\xed\x99\x95\xec\x9d\xb8\xed\x95\x98\xea\xb3\xa0\x20\xeb\x8b\xa4\xec\x8b\x9c\x20\xed\x95\xb4\xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94"); return; }
        const int id = overlay.style.getSelectedId();
        for (int k = 0; k < 3; ++k) applyPreset (k, id);
        for (int i = 0; i < 4; ++i) { // nudge each EQ band by at most 2 dB
            const float f = presets[id - 1][3 + 3 * i], target = f < 500 ? 3.f : -6 * std::log2 (f / 1000);
            const float diff = a.bandDb (i) - a.bandDb (4) - target;
            setP (g1 + 3 * i, presets[id - 1][4 + 3 * i] + jlimit (-2.f, 2.f, -0.25f * diff));
        }
        const float peak = a.loud (a.hist), ratio = compSet[id - 1][1], thr = jlimit (-45.f, -6.f, peak - 8);
        setP (cThr, thr);
        setP (cMake, jlimit (0.f, 8.f, (peak - thr) * (1 - 1 / ratio) * 0.6f));
        setP (oPeak, jlimit (10.f, 75.f, (7 - peak) / 0.4f));
        setP (dsF, id % 2 == 0 ? 7000.f : 6000.f);
        setP (dsThr, jlimit (-50.f, -10.f, a.loud (a.shist) - 5));
        for (int m = 1; m <= 4; ++m) p.state.getParameter ("on" + String (m))->setValueNotifyingHost (1);
        overlay.message = String::fromUTF8 ("\xec\x99\x84\xeb\xa3\x8c\x21\x20\xeb\xaa\xa9\xec\x86\x8c\xeb\xa6\xac\xec\x97\x90\x20\xeb\xa7\x9e\xec\xb6\xb0\x20\xec\x84\xb8\xed\x8c\x85\xed\x96\x88\xec\x96\xb4\xec\x9a\x94");
    }
    void show (int m) {
        open = m;
        for (int i = 0; i < on0; ++i) { knob[i].setVisible (params[i].mod == m && ! noKnob (i)); label[i].setVisible (knob[i].isVisible()); }
        for (int k = 0; k < numMods; ++k) { expand[k]->setVisible (m < 0); power[k].setVisible (m < 0 || m == k); }
        limit.setVisible (m == 4); learn.setVisible (m <= 0); preset.setVisible (m < 0 || m == 1); cPre.setVisible (m < 0 || m == 2); oPre.setVisible (m < 0 || m == 4); mic.setVisible (m < 0); hp.setVisible (m == 1); lp.setVisible (m == 1); undo.setVisible (m < 0 || m == 1); link.setVisible (m == 5); slope.setVisible (m == 1); back.setVisible (m >= 0);
        resized(); repaint();
    }
    Rectangle<int> column (int m) const { return { 8 + m * 141, 60, 138, 510 }; }
    void resized() override {
        for (int m = 0; m < numMods; ++m) {
            auto c = column (m);
            expand[m]->setBounds (c.getRight() - 24, c.getY() + 10, 16, 16);
            power[m].setBounds (open < 0 ? Rectangle<int> (c.getRight() - 68, c.getY() + 8, 38, 20) : Rectangle<int> (920, 14, 60, 24));
        }
        learn.setBounds (open < 0 ? Rectangle<int> (column (0).getX() + 6, 536, 126, 26) : Rectangle<int> (700, 455, 170, 32));
        preset.setBounds (open < 0 ? Rectangle<int> (column (1).getX() + 6, 536, 126, 26) : Rectangle<int> (330, 14, 220, 28));
        slope.setBounds (570, 14, 130, 28);
        cPre.setBounds (open < 0 ? Rectangle<int> (column (2).getX() + 6, 536, 126, 26) : Rectangle<int> (330, 14, 220, 28));
        oPre.setBounds (open < 0 ? Rectangle<int> (column (4).getX() + 6, 536, 126, 26) : Rectangle<int> (330, 14, 220, 28));
        mic.setBounds (952, 10, 34, 34); overlay.setBounds (getLocalBounds());
        hp.setBounds (124, 340, 34, 18); lp.setBounds (124, 455, 34, 18); link.setBounds (700, 385, 110, 30);
        undo.setBounds (open < 0 ? Rectangle<int> (column (1).getX() + 92, 492, 42, 22) : Rectangle<int> (712, 14, 60, 28));
        back.setBounds (780, 12, 120, 28); limit.setBounds (850, 440, 120, 24);
        int k = 0;
        for (int i = 0; i < on0; ++i) {
            if (params[i].mod != open || noKnob (i)) continue;
            int x, y, w = 110;
            if (open == 1) { // EQ: cuts on the left, one column per band
                if (i < f1) { x = 20; y = 340 + (i - hpf) * 115; }
                else { w = 100; x = 160 + ((i - f1) / 3) * 208 + ((i - f1) % 3 == 1 ? 100 : 0); y = 340 + ((i - f1) % 3 == 2 ? 115 : 0); }
            } else { x = 90 + (k % 4) * 200; y = 340 + (k / 4) * 115; ++k; }
            label[i].setBounds (x, y, w, 18); knob[i].setBounds (x, y + 18, w, 92);
        }
    }
    void timerCallback() override {
        for (int m = 0; m < numMods; ++m) {
            std::move (hist[m] + 1, hist[m] + 120, hist[m]);
            hist[m][119] = p.grPk[m];
            inM[m] = jmax (af::db (p.inPk[m]), inM[m] - 2); outM[m] = jmax (af::db (p.outPk[m]), outM[m] - 2);
        }
        trackUndo(); analyse();
        if (p.listenState == 2) { overlay.progress = p.heard; overlay.message = String::fromUTF8 ("\x31\x30\xec\xb4\x88\xea\xb0\x84\x20\xeb\x85\xb8\xeb\x9e\x98\x20\xed\x98\xb9\xec\x9d\x80\x20\xeb\x8c\x80\xec\x82\xac\xeb\xa5\xbc\x20\xed\x95\xb4\xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94") + "  (" + String (jmax (0, 10 - (int) (p.heard * 10))) + String::fromUTF8 ("\xec\xb4\x88") + ")"; }
        if (p.listenState == 3) { overlay.progress = 1; finishListening(); }
        if (overlay.isVisible()) overlay.repaint();
        compGr = jmax ((float) p.grPk[2], compGr * 0.85f);
        for (int m = 0; m < numMods; ++m) power[m].setButtonText (power[m].getToggleState() ? "ON" : "BYP");
        learn.setButtonText (p.learning ? "Listening..." : p.noise[0] > -900.f ? "Learned (redo)" : "Learn noise");
        repaint();
    }
    void grMeter (Graphics& g, Rectangle<float> r) {
        g.setColour (line); g.fillRect (r);
        g.setColour (Colour (0xffff9f43)); g.fillRect (r.withHeight (r.getHeight() * jlimit (0.f, 1.f, compGr / 24)));
        g.setColour (text); g.setFont (12.f);
        g.drawText ("GR", Rectangle<float> (r.getCentreX() - 30, r.getY() - 17, 60, 14), Justification::centred);
        g.drawText (String (-compGr, 1) + " dB", Rectangle<float> (r.getCentreX() - 32, r.getBottom() + 3, 64, 14), Justification::centred);
    }
    void meter (Graphics& g, Rectangle<float> r, float d, int side = 0) {
        g.setColour (line); g.fillRect (r);
        if (side != 0) {
            Graphics::ScopedSaveState ss (g); g.setFont (10.f); g.setColour (text);
            for (int v : { 0, -6, -12, -18, -24, -36, -48, -60 }) {
                float y = r.getY() - v / 60.f * r.getHeight();
                g.drawText (String (v), Rectangle<float> (side < 0 ? r.getX() - 27 : r.getRight() + 2, y - 6, 24, 12),
                            side < 0 ? Justification::centredRight : Justification::centredLeft);
            }
        }
        g.setColour (blue); g.fillRect (r.removeFromBottom (r.getHeight() * jlimit (0.f, 1.f, (d + 60) / 60)));
    }
    void vu (Graphics& g, Rectangle<float> r, float red) {
        float fw = jmin (r.getWidth() - 12, (r.getHeight() - 12) * 1.8f), fh = jmin (r.getHeight() - 12, fw * 0.6f);
        auto face = r.withSizeKeepingCentre (fw, fh);
        g.setColour (Colour (0xffe6d5b8)); g.fillRoundedRectangle (face, 4);
        Point<float> c (face.getCentreX(), face.getBottom() - 6);
        float R = jmin (fh * 0.72f, (fw / 2 - 12) / 0.75f);
        const float val[] { -20, -10, -7, -5, -3, -1, 0 }, pos[] { 0, .18f, .32f, .45f, .62f, .83f, 1 };
        auto angle = [] (float fr) { return -0.85f + fr * 1.7f; };
        Path arc, hot;
        arc.addCentredArc (c.x, c.y, R, R, 0, angle (0), angle (.72f), true);
        hot.addCentredArc (c.x, c.y, R, R, 0, angle (.72f), angle (1), true);
        g.setColour (Colours::black); g.strokePath (arc, PathStrokeType (1.5f));
        g.setColour (Colours::darkred); g.strokePath (hot, PathStrokeType (4));
        g.setFont (jlimit (9.f, 16.f, R * 0.12f));
        for (int i = 0; i < 7; ++i) {
            float a = angle (pos[i]);
            g.setColour (val[i] > -3 ? Colours::darkred : Colours::black);
            g.drawLine ({ c.getPointOnCircumference (R - 2, a), c.getPointOnCircumference (R + 5, a) }, 1.5f);
            auto t = c.getPointOnCircumference (R + 12, a);
            g.drawText (String ((int) val[i]), Rectangle<float> (24, 14).withCentre (t), Justification::centred);
        }
        g.setColour (Colours::black); g.drawText ("VU  (GR)", face.withTrimmedTop (fh * 0.5f), Justification::centred);
        float v = -jlimit (0.f, 20.f, red), fr = 0;
        for (int i = 0; i < 6; ++i) if (v >= val[i]) fr = jmap (jmin (v, val[i + 1]), val[i], val[i + 1], pos[i], pos[i + 1]);
        g.drawLine ({ c, c.getPointOnCircumference (R + 2, angle (fr)) }, 2);
    }
    void graph (Graphics& g, int m, Rectangle<float> box) {
        Graphics::ScopedSaveState ss (g);
        g.setColour (bg); g.fillRoundedRectangle (box, 6);
        if (m == 5) { // Air: loudness before / after, for matching Trim
            const float a = p.airIn, b = p.airOut;
            auto r = box.reduced (8);
            g.setFont (12.f);
            for (int k = 0; k < 2; ++k) {
                const float v = k == 0 ? a : b;
                auto bar = Rectangle<float> (r.getCentreX() - 34 + k * 44, r.getY() + 20, 24, r.getHeight() - 70);
                g.setColour (line); g.fillRect (bar);
                g.setColour (k == 0 ? text : blue); g.fillRect (bar.withTrimmedTop (bar.getHeight() * jlimit (0.f, 1.f, -v / 60)));
                g.setColour (text);
                g.drawText (k == 0 ? "Before" : "After", bar.withY (r.getY()).withHeight (16).expanded (10, 0), Justification::centred);
                g.drawText (String (v, 1), bar.withY (bar.getBottom() + 3).withHeight (15).expanded (10, 0), Justification::centred);
            }
            g.setColour (std::abs (b - a) < 0.5f ? Colours::lightgreen : Colours::orange);
            g.drawText ("Diff " + String (b - a, 1) + " dB", r.withTrimmedTop (r.getHeight() - 18), Justification::centred);
            return;
        }
        if (m == 4) { vu (g, box, hist[m][119]); return; }
        if (m == 3 || m == 6) { // gain reduction bar only
            auto bar = box.withSizeKeepingCentre (26, box.getHeight() - 44).translated (8, 8);
            g.setColour (line); g.fillRect (bar);
            g.setColour (blue); g.fillRect (bar.withHeight (bar.getHeight() * jlimit (0.f, 1.f, hist[m][119] / 24)));
            g.setColour (text); g.setFont (11.f);
            g.drawText ("GR (dB)", box.withHeight (20), Justification::centred);
            for (int d : { 0, 6, 12, 18, 24 })
                g.drawText (String (-d), Rectangle<float> (bar.getX() - 30, bar.getY() + d / 24.f * bar.getHeight() - 7, 26, 14), Justification::centredRight);
            return;
        }
        bool small = box.getWidth() < 300;
        auto r = box.withTrimmedLeft (30).withTrimmedBottom (18).withTrimmedTop (8).withTrimmedRight (12);
        g.setFont (small ? 9.f : 12.f);
        auto yTick = [&] (float y, const String& s) {
            g.setColour (line); g.drawHorizontalLine ((int) y, r.getX(), r.getRight());
            g.setColour (text); g.drawText (s, Rectangle<float> (box.getX(), y - 7, 27, 14), Justification::centredRight);
        };
        auto xTick = [&] (float x, const String& s) {
            g.setColour (line); g.drawVerticalLine ((int) x, r.getY(), r.getBottom());
            g.setColour (text); g.drawText (s, Rectangle<float> (x - 18, r.getBottom() + 3, 36, 13), Justification::centred);
        };
        auto fx = [&] (float f) { return r.getX() + r.getWidth() * std::log10 (f / 20) / 3; };
        if (m == 1) {
            for (int d : { 12, 6, 0, -6, -12 }) yTick (r.getCentreY() - d / 20.f * r.getHeight() / 2, String (d));
            for (int f : { 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000 })
                if (! small || f == 100 || f == 1000 || f == 10000) xTick (fx ((float) f), f < 1000 ? String (f) : String (f / 1000) + "k");
        } else if (m == 2) {
            for (int d : { 0, -12, -24, -36, -48, -60 }) {
                yTick (r.getY() - d / 60.f * r.getHeight(), String (d));
                if (! small || d % 24 == 0) xTick (r.getRight() + d / 60.f * r.getWidth(), String (d));
            }
        } else {
            for (int d : { 0, 6, 12, 18, 24 }) yTick (r.getY() + d / 24.f * r.getHeight(), String (-d));
            for (int t : { 4, 3, 2, 1, 0 }) xTick (r.getRight() - t / 4.f * r.getWidth(), String (-t) + "s");
        }
        g.setColour (text); g.drawText (m == 1 ? "Hz" : "dB", Rectangle<float> (box.getX() + 2, box.getBottom() - 15, 24, 13), Justification::centred);
        if (m == 1) {
            Path voice;
            voice.startNewSubPath (r.getX(), r.getBottom());
            for (int i = 0; i <= 150; ++i)
                voice.lineTo (r.getX() + r.getWidth() * i / 150, r.getBottom() - jlimit (0.f, 1.f, (spec[i] + 80) / 80) * r.getHeight());
            voice.lineTo (r.getRight(), r.getBottom()); voice.closeSubPath();
            g.setColour (Colours::white.withAlpha (0.16f)); g.fillPath (voice);
            g.setColour (Colours::white.withAlpha (0.4f)); g.strokePath (voice, PathStrokeType (1));
        }
        Path path;
        auto plot = [&] (int i, float x, float y) { y = jlimit (r.getY(), r.getBottom(), y); if (i == 0) path.startNewSubPath (x, y); else path.lineTo (x, y); };
        if (m == 1) {
            af::Biquad b[7]; p.updateEq (b, p.sr);
            for (int i = 0; i <= 150; ++i) {
                float f = 20 * std::pow (1000.f, i / 150.f), d = 0;
                for (auto& q : b) d += q.magDb (f, p.sr);
                plot (i, fx (f), r.getCentreY() - d / 20 * r.getHeight() / 2);
            }
        } else if (m == 2) {
            for (int i = 0; i <= 60; ++i) {
                float x = i - 60.f, y = x + af::curve (x, p.get (cThr), p.get (cRat), p.get (cKnee)) + p.get (cMake);
                plot (i, r.getX() + r.getWidth() * i / 60, r.getBottom() - (y + 60) / 60 * r.getHeight());
            }
        } else {
            for (int i = 0; i < 120; ++i) plot (i, r.getX() + r.getWidth() * i / 119, r.getY() + hist[m][i] / 24 * r.getHeight());
        }
        g.setColour (blue); g.strokePath (path, PathStrokeType (2.5f));
        if (m != 1) return;
        af::Biquad b[7]; p.updateEq (b, p.sr);
        for (int k = 0; k < 4; ++k) {
            bool active = false;
            for (int j = 0; j < 3; ++j) active = active || knob[f1 + 3 * k + j].isMouseOverOrDragging (true);
            float f = p.get (f1 + 3 * k), d = 0;
            for (auto& q : b) d += q.magDb (f, p.sr);
            Point<float> at (fx (f), jlimit (r.getY(), r.getBottom(), r.getCentreY() - d / 20 * r.getHeight() / 2));
            float size = active ? 22.f : small ? 11.f : 16.f;
            auto dot = Rectangle<float> (size, size).withCentre (at);
            g.setColour (bandCol[k]); g.fillEllipse (dot);
            if (! small) { g.setColour (bg); g.setFont (11.f); g.drawText (String (k + 1), dot, Justification::centred); }
            if (active) {
                g.setColour (Colours::white); g.drawEllipse (dot.expanded (3), 2);
                g.setColour (bandCol[k]); g.setFont (15.f);
                g.drawText ("Band " + String (k + 1) + "   " + String (f, 0) + " Hz   " + String (p.get (g1 + 3 * k), 1) + " dB   Q " + String (p.get (q1 + 3 * k), 1),
                            r.withHeight (22), Justification::centred);
            }
        }
    }
    void paint (Graphics& g) override {
        g.fillAll (bg);
        g.setColour (text); g.setFont (26.f);
        g.drawText (open < 0 ? String ("AF Strip") : String (modNames[open]), 20, 8, 300, 36, Justification::centredLeft);
        g.setFont (15.f);
        if (open < 0) {
            for (int m = 0; m < numMods; ++m) {
                auto c = column (m).toFloat();
                g.setColour (panel); g.fillRoundedRectangle (c, 8);
                g.setColour (text); g.drawText (modNames[m], c.withHeight (36).withTrimmedLeft (10), Justification::centredLeft);
                graph (g, m, { c.getX() + 8, c.getY() + 40, c.getWidth() - 16, 180 });
                float x = c.getX() + (m == 2 ? 30.f : 45.f);
                meter (g, { x, c.getY() + 250, 20, 205 }, inM[m], -1);
                meter (g, { x + 28, c.getY() + 250, 20, 205 }, outM[m]);
                if (m == 2) grMeter (g, { c.getX() + 108, c.getY() + 250, 16, 205 });
            }
        } else {
            g.setColour (panel); g.fillRoundedRectangle (10, 325, 980, 245, 8);
            graph (g, open, { 70, 60, open == 2 ? 790.f : 860.f, 250 });
            if (open == 2) grMeter (g, { 885, 82, 20, 210 });
            g.setColour (text);
            g.drawText ("IN", 20, 60, 30, 18, Justification::centred); meter (g, { 25, 82, 20, 228 }, inM[open], 1);
            g.drawText ("OUT", 945, 60, 40, 18, Justification::centred); meter (g, { 955, 82, 20, 228 }, outM[open], -1);
        }
    }
};
AudioProcessorEditor* Strip::createEditor() { auto* e = new Editor (*this); return e; }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Strip(); }
