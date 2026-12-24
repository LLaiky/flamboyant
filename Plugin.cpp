#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;
using APVTS = AudioProcessorValueTreeState;
using C = dsp::IIR::ArrayCoefficients<float>;
using F = dsp::ProcessorDuplicator<dsp::IIR::Filter<float>, dsp::IIR::Coefficients<float>>;

static APVTS::ParameterLayout layout()
{
    APVTS::ParameterLayout l;
    auto f = [&] (const char* id, float lo, float hi, float def, const char* unit) {
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { id, 1 }, id, NormalisableRange<float> (lo, hi, 0.1f), def,
                                                      AudioParameterFloatAttributes().withLabel (unit))); };
    for (auto id : { "gateOn", "jawOn", "choOn", "ampOn", "cabOn", "mute" })
        l.add (std::make_unique<AudioParameterBool> (ParameterID { id, 1 }, id, String (id) != "jawOn" && String (id) != "mute"));
    f ("threshold", -80, -20, -60, "dB");
    f ("jawDrive", 21.5f, 41.4f, 31, "dB"); f ("jawTone", -12, 12, 0, "dB"); f ("jawLevel", -30, 12, 0, "dB");
    f ("choLevel", -30, 6, -3, "dB"); f ("choEq", -18, 0, -6, "dB"); f ("rate", 0.2f, 6, 0.8f, "Hz"); f ("depth", 0, 100, 50, "%");
    f ("gain", 0, 30, 9, "dB"); f ("bass", -12, 12, 0, "dB"); f ("mid", -12, 12, 0, "dB"); f ("treble", -12, 12, 0, "dB");
    f ("master", -30, 6, -6, "dB"); f ("presence", -9, 9, 0, "dB"); f ("ref", 415, 466, 440, "Hz");
    return l;
}

struct Flamboyant : AudioProcessor
{
    static constexpr int N = 4096;
    Flamboyant() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo())
                                                    .withOutput ("Out", AudioChannelSet::stereo())),
                   params (*this, nullptr, "V2", layout()) { for (auto& s : tune) s = 0.0f; }

    float get (const char* id) const { return params.getRawParameterValue (id)->load(); }
    bool on (const char* id) const   { return get (id) > 0.5f; }

    void prepareToPlay (double r, int block) override
    {
        fs = r;
        dsp::ProcessSpec spec { r, (uint32) block, 2 };
        for (auto* f : { &tone, &low, &mid, &high, &hp, &body, &bite, &lp, &pres })
        {
            *f->state = *dsp::IIR::Coefficients<float>::makeLowPass (r, 1000.0f);
            f->prepare (spec);
        }
        over.initProcessing ((size_t) block);
        setLatencySamples (roundToInt (over.getLatencyInSamples()));
        line.setSize (2, (int) (r * 0.05));
        line.clear();
        env = gateGain = phase = 0.0f;
        write = 0;
        for (auto* s : { hpState, fbState, aaState, rcState, eqState }) s[0] = s[1] = 0.0f;
        step = jmax (1, roundToInt (r / 48000.0));
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        auto o = l.getMainOutputChannelSet();
        return o == l.getMainInputChannelSet() && (o == AudioChannelSet::mono() || o == AudioChannelSet::stereo());
    }

    static float pole (float hz, double rate) { return 1.0f - std::exp (-MathConstants<float>::twoPi * hz / (float) rate); }

    void processBlock (AudioBuffer<float>& b, MidiBuffer&) override
    {
        ScopedNoDenormals nd;
        const int ch = b.getNumChannels(), n = b.getNumSamples();
        auto db = [] (float d) { return Decibels::decibelsToGain (d); };

        int w = pos.load();
        for (int i = 0; i < n; i += step) { tune[(size_t) w] = b.getSample (0, i); w = (w + 1) % N; }
        pos = w;

        if (on ("gateOn"))
        {
            const float open = db (get ("threshold")), fall = std::exp (-1.0f / (0.05f * (float) fs));
            for (int i = 0; i < n; ++i)
            {
                float peak = 0.0f;
                for (int c = 0; c < ch; ++c) peak = jmax (peak, std::abs (b.getSample (c, i)));
                env = jmax (peak, env * fall);
                const float target = env > open ? 1.0f : 0.0f;
                gateGain += (target - gateGain) * pole (target > gateGain ? 200.0f : 8.0f, fs);
                for (int c = 0; c < ch; ++c) b.getWritePointer (c)[i] *= gateGain;
            }
        }

        dsp::AudioBlock<float> block (b);
        dsp::ProcessContextReplacing<float> ctx (block);
        auto run = [&] (F& f, const std::array<float, 6>& k) { *f.state = k; f.process (ctx); };

        if (on ("jawOn")) // TS9 topology: 4.7k + 47nF into the op-amp, 51k + 500k drive, 51pF and two 1N914 in the feedback
        {
            auto up = over.processSamplesUp (block);
            const double ofs = fs * 4.0;
            const float rf = 4700.0f * (db (get ("jawDrive")) - 1.0f), cf = (float) (51.0e-12 * ofs);
            const float is = 2.52e-9f, vt = 0.0453f, a = pole (720.0f, ofs);
            for (int c = 0; c < ch; ++c)
            {
                auto* d = up.getChannelPointer ((size_t) c);
                for (size_t i = 0; i < up.getNumSamples(); ++i)
                {
                    hpState[c] += a * (d[i] - hpState[c]);
                    const float current = (d[i] - hpState[c]) / 4700.0f, last = fbState[c];
                    float v = last;
                    for (int k = 0; k < 12; ++k) // Newton solve for the voltage across the diodes
                    {
                        const float e = std::exp (v / vt), ie = 1.0f / e;
                        const float err  = v / rf + is * (e - ie) + cf * (v - last) - current;
                        const float grad = 1.0f / rf + is / vt * (e + ie) + cf;
                        v = jlimit (-1.0f, 1.0f, v - jlimit (-0.1f, 0.1f, err / grad));
                    }
                    fbState[c] = v;
                    d[i] += v;
                }
            }
            over.processSamplesDown (block);
            run (tone, C::makeLowPass (fs, 723.0f, 0.5f));
            run (pres, C::makeHighShelf (fs, 1500.0f, 0.707f, db (12.0f + get ("jawTone"))));
            b.applyGain (db (get ("jawLevel")));
        }

        if (on ("choOn")) // CH-1 style: short swept delay, filtered, mixed with the dry signal
        {
            const float level = db (get ("choLevel")), eqCut = db (get ("choEq"));
            const float aa = pole (7000.0f, fs), eq = pole (2500.0f, fs);
            const float inc = get ("rate") / (float) fs, sweep = get ("depth") * 0.01f * 0.003f * (float) fs;
            const int len = line.getNumSamples();
            for (int i = 0; i < n; ++i)
            {
                const float tri = 4.0f * std::abs (phase - 0.5f) - 1.0f;
                const float delay = 0.006f * (float) fs + tri * sweep;
                for (int c = 0; c < ch; ++c)
                {
                    auto* d = b.getWritePointer (c);
                    aaState[c] += aa * (d[i] - aaState[c]);
                    line.setSample (c, write, aaState[c]);
                    float at = (float) write - delay;
                    if (at < 0) at += (float) len;
                    const int k = (int) at;
                    const float x = line.getSample (c, k % len), y = line.getSample (c, (k + 1) % len);
                    rcState[c] += aa * (x + (at - (float) k) * (y - x) - rcState[c]);
                    eqState[c] += eq * (rcState[c] - eqState[c]);
                    d[i] += level * (eqState[c] + eqCut * (rcState[c] - eqState[c]));
                }
                write = (write + 1) % len;
                phase += inc;
                if (phase >= 1.0f) phase -= 1.0f;
            }
        }

        if (on ("ampOn"))
        {
            const float g = db (get ("gain")), trim = 1.0f / std::sqrt (g), bias = std::tanh (0.2f);
            for (int c = 0; c < ch; ++c)
                for (int i = 0; i < n; ++i)
                    b.setSample (c, i, (std::tanh (b.getSample (c, i) * g + 0.2f) - bias) * trim);
            run (low,  C::makeLowShelf (fs, 150.0f, 0.707f, db (get ("bass"))));
            run (mid,  C::makePeakFilter (fs, 700.0f, 0.8f, db (get ("mid"))));
            run (high, C::makeHighShelf (fs, 2500.0f, 0.707f, db (get ("treble"))));
            b.applyGain (db (get ("master")));
        }

        if (on ("cabOn"))
        {
            run (hp,   C::makeHighPass (fs, 80.0f));
            run (body, C::makePeakFilter (fs, 120.0f, 1.0f, db (3.0f)));
            run (bite, C::makePeakFilter (fs, 2500.0f, 1.0f, db (4.0f + get ("presence"))));
            run (lp,   C::makeLowPass (fs, 5000.0f));
        }
        if (on ("mute")) b.clear();
    }

    float pitch() const // YIN
    {
        std::array<float, N> x;
        const int start = pos.load();
        float energy = 0;
        for (int i = 0; i < N; ++i) { x[(size_t) i] = tune[(size_t) ((start + i) % N)].load(); energy += x[(size_t) i] * x[(size_t) i]; }
        if (energy / N < 1.0e-5f) return 0;
        const double rate = fs / step;
        const int maxLag = jmin (N / 2, (int) (rate / 55.0)), minLag = (int) (rate / 1200.0);
        std::vector<float> d ((size_t) maxLag + 1, 1.0f);
        float sum = 0;
        for (int lag = 1; lag <= maxLag; ++lag)
        {
            float diff = 0;
            for (int i = 0; i < N / 2; ++i) { const float e = x[(size_t) i] - x[(size_t) (i + lag)]; diff += e * e; }
            sum += diff;
            d[(size_t) lag] = sum > 0 ? diff * (float) lag / sum : 1.0f;
        }
        for (int lag = jmax (2, minLag); lag < maxLag; ++lag)
        {
            if (d[(size_t) lag] > 0.15f) continue;
            while (lag + 1 < maxLag && d[(size_t) lag + 1] < d[(size_t) lag]) ++lag;
            const float a = d[(size_t) lag - 1], m = d[(size_t) lag], c = d[(size_t) lag + 1], bend = a - 2 * m + c;
            return (float) (rate / (lag + (std::abs (bend) > 1.0e-9f ? 0.5f * (a - c) / bend : 0.0f)));
        }
        return 0;
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "Flamboyant"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.1; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    void getStateInformation (MemoryBlock& m) override { if (auto x = params.copyState().createXml()) copyXmlToBinary (*x, m); }
    void setStateInformation (const void* p, int s) override
    { if (auto x = getXmlFromBinary (p, s)) params.replaceState (ValueTree::fromXml (*x)); }

    APVTS params;
    dsp::Oversampling<float> over { 2, 2, dsp::Oversampling<float>::filterHalfBandPolyphaseIIR, true, true };
    F tone, low, mid, high, hp, body, bite, lp, pres;
    AudioBuffer<float> line;
    std::array<std::atomic<float>, N> tune;
    std::atomic<int> pos { 0 };
    float hpState[2] {}, fbState[2] {}, aaState[2] {}, rcState[2] {}, eqState[2] {}, env = 0, gateGain = 0, phase = 0;
    int write = 0, step = 1;
    double fs = 44100;
};

static void screws (Graphics& g, Rectangle<float> r)
{
    for (auto p : { r.getTopLeft(), r.getTopRight().translated (-10, 0), r.getBottomLeft().translated (0, -10), r.getBottomRight().translated (-10, -10) })
    {
        g.setGradientFill (ColourGradient (Colours::white, p.x, p.y, Colour (0xff555555), p.x + 10, p.y + 10, false));
        g.fillEllipse (p.x, p.y, 10, 10);
        g.setColour (Colour (0xff333333));
        g.drawLine (p.x + 2, p.y + 5, p.x + 8, p.y + 5, 1.5f);
    }
}

static void box (Graphics& g, Rectangle<float> r, Colour c, float corner)
{
    DropShadow (Colours::black.withAlpha (0.7f), 14, { 0, 7 }).drawForRectangle (g, r.toNearestInt());
    g.setGradientFill (ColourGradient (c.brighter (0.35f), r.getX(), r.getY(), c.darker (0.5f), r.getRight(), r.getBottom(), false));
    g.fillRoundedRectangle (r, corner);
    g.setColour (Colours::white.withAlpha (0.25f));
    g.drawRoundedRectangle (r.reduced (1.5f), corner, 1.5f);
}

struct Look : LookAndFeel_V4
{
    Look()
    {
        setColour (Slider::textBoxTextColourId, Colours::white);
        setColour (Slider::textBoxBackgroundColourId, Colour (0x99000000));
        setColour (Slider::textBoxOutlineColourId, Colours::transparentBlack);
    }
    void drawRotarySlider (Graphics& g, int x, int y, int w, int h, float p, float from, float to, Slider&) override
    {
        auto area = Rectangle<int> (x, y, w, h).toFloat();
        const float r = jmin (area.getWidth(), area.getHeight()) * 0.5f - 3;
        const auto c = area.getCentre();
        g.setColour (Colours::black.withAlpha (0.5f));
        g.fillEllipse (c.x - r, c.y - r + 4, r * 2, r * 2);
        g.setGradientFill (ColourGradient (Colour (0xff4a4a4a), c.x - r, c.y - r, Colour (0xff050505), c.x + r, c.y + r, false));
        g.fillEllipse (c.x - r, c.y - r, r * 2, r * 2);
        g.setGradientFill (ColourGradient (Colour (0xffeeeeee), c.x - r, c.y - r, Colour (0xff777777), c.x + r, c.y + r, false));
        g.fillEllipse (c.x - r * 0.6f, c.y - r * 0.6f, r * 1.2f, r * 1.2f);
        g.setColour (Colours::black);
        const float a = from + p * (to - from);
        g.drawLine ({ c.getPointOnCircumference (r * 0.15f, a), c.getPointOnCircumference (r * 0.95f, a) }, 4);
        g.setColour (Colours::white);
        g.drawLine ({ c.getPointOnCircumference (r * 0.65f, a), c.getPointOnCircumference (r * 0.95f, a) }, 2);
    }
    void drawToggleButton (Graphics& g, ToggleButton& t, bool, bool down) override
    {
        auto r = t.getLocalBounds().toFloat();
        auto led = Rectangle<float> (12, 12).withCentre ({ r.getCentreX(), 9 });
        if (t.getToggleState()) { g.setColour (Colours::red.withAlpha (0.35f)); g.fillEllipse (led.expanded (6)); }
        g.setColour (t.getToggleState() ? Colour (0xffff3b30) : Colour (0xff4a0d0a));
        g.fillEllipse (led);
        auto s = Rectangle<float> (40, 40).withCentre ({ r.getCentreX(), r.getBottom() - 24 }).reduced (down ? 2.0f : 0.0f);
        g.setGradientFill (ColourGradient (Colours::white, s.getX(), s.getY(), Colour (0xff555555), s.getRight(), s.getBottom(), false));
        g.fillEllipse (s);
        g.setColour (Colour (0xff777777));
        g.drawEllipse (s.reduced (8), 2);
    }
};

struct Knob : Component
{
    Slider s; Label name; std::unique_ptr<APVTS::SliderAttachment> a;
    Knob (APVTS& p, const String& id, const String& text)
    {
        s.setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
        s.setTextBoxStyle (Slider::TextBoxBelow, false, 62, 15);
        a = std::make_unique<APVTS::SliderAttachment> (p, id, s);
        s.textFromValueFunction = [u = p.getParameter (id)->getLabel()] (double v) { return String (v, 1) + " " + u; };
        s.updateText();
        name.setText (text, dontSendNotification);
        name.setJustificationType (Justification::centred);
        name.setColour (Label::textColourId, Colours::white);
        addAndMakeVisible (s); addAndMakeVisible (name);
    }
    void resized() override { auto r = getLocalBounds(); name.setBounds (r.removeFromTop (16)); s.setBounds (r); }
};

struct Unit : Component
{
    OwnedArray<Knob> knobs; ToggleButton sw; std::unique_ptr<APVTS::ButtonAttachment> a;
    String title; Colour colour; int kind, cols; // 0 pedal, 1 amp head, 2 cabinet
    Unit (APVTS& p, String t, Colour c, int k, int columns, const String& onId, std::initializer_list<std::pair<const char*, const char*>> list)
        : title (t), colour (c), kind (k), cols (columns)
    {
        for (auto& q : list) addAndMakeVisible (knobs.add (new Knob (p, q.first, q.second)));
        addAndMakeVisible (sw);
        a = std::make_unique<APVTS::ButtonAttachment> (p, onId, sw);
    }
    void paint (Graphics& g) override
    {
        auto r = getLocalBounds().toFloat().reduced (8);
        box (g, r, colour, kind == 0 ? 16.0f : 8.0f);
        g.setFont (Font (FontOptions (kind == 0 ? 23.0f : 26.0f, Font::bold | Font::italic)));
        if (kind == 2)
        {
            auto cloth = r.reduced (16);
            g.setColour (Colour (0xff6b5b43)); g.fillRect (cloth);
            for (int i = 0; i < 2; ++i)
            {
                auto s = Rectangle<float> (104, 104).withCentre ({ cloth.getX() + cloth.getWidth() * (0.28f + 0.44f * i), cloth.getCentreY() + 14 });
                g.setColour (Colours::black.withAlpha (0.45f)); g.fillEllipse (s);
                g.drawEllipse (s.reduced (16), 3); g.fillEllipse (s.reduced (38));
            }
            g.setColour (Colours::black.withAlpha (0.3f));
            for (float x = cloth.getX(); x < cloth.getRight(); x += 4) g.drawVerticalLine ((int) x, cloth.getY(), cloth.getBottom());
            for (float y = cloth.getY(); y < cloth.getBottom(); y += 4) g.drawHorizontalLine ((int) y, cloth.getX(), cloth.getRight());
        }
        else
        {
            screws (g, r.reduced (6));
            if (kind == 1) { g.setColour (Colour (0xffb08d3c)); g.fillRect (r.reduced (14).withTrimmedTop (34)); }
        }
        g.setColour (Colours::white);
        g.drawText (title, r.withHeight (44).translated (0, kind == 0 ? r.getHeight() - 122 : 10), Justification::centred);
    }
    void resized() override
    {
        auto r = getLocalBounds().reduced (22);
        if (kind == 0) { sw.setBounds (r.removeFromBottom (70)); r.removeFromBottom (36); }
        else if (kind == 1) { sw.setBounds (r.getRight() - 50, 12, 50, 26); r.removeFromTop (34); }
        else { sw.setBounds (r.getRight() - 50, 26, 50, 26); r = r.removeFromTop (100).withSizeKeepingCentre (100, 100); }
        const int rows = (knobs.size() + cols - 1) / cols, h = jmin (104, r.getHeight() / rows);
        for (int i = 0; i < knobs.size(); ++i)
            knobs[i]->setBounds (r.getX() + (i % cols) * r.getWidth() / cols, r.getY() + (i / cols) * h, r.getWidth() / cols, h);
        if (kind != 0) // small power switch: click the lamp area
            sw.setBounds (sw.getBounds().withHeight (44));
    }
};

struct Editor : AudioProcessorEditor, Timer
{
    Flamboyant& p; Look look;
    Unit gate, jaw, cho, amp, cab;
    Knob ref; ToggleButton mute; std::unique_ptr<APVTS::ButtonAttachment> ma;
    String note { "-" }, info { "Play a single string" }; float cents = 0;

    Editor (Flamboyant& f) : AudioProcessorEditor (f), p (f),
        gate (f.params, "Noise gate", Colour (0xff8d939b), 0, 1, "gateOn", { { "threshold", "Threshold" } }),
        jaw (f.params, "Kraker Jaw", Colour (0xff2e9e44), 0, 2, "jawOn", { { "jawDrive", "Drive" }, { "jawLevel", "Level" }, { "jawTone", "Tone" } }),
        cho (f.params, "Flamboyant", Colour (0xffc2187a), 0, 2, "choOn", { { "choLevel", "E. level" }, { "choEq", "EQ" }, { "rate", "Rate" }, { "depth", "Depth" } }),
        amp (f.params, "Amp", Colour (0xff1b1b1d), 1, 3, "ampOn", { { "gain", "Gain" }, { "bass", "Bass" }, { "mid", "Mid" }, { "treble", "Treble" }, { "master", "Master" } }),
        cab (f.params, "Cabinet", Colour (0xff1b1b1d), 2, 1, "cabOn", { { "presence", "Presence" } }),
        ref (f.params, "ref", "Reference A4")
    {
        setLookAndFeel (&look);
        for (Component* c : { (Component*) &gate, (Component*) &jaw, (Component*) &cho, (Component*) &amp, (Component*) &cab, (Component*) &ref, (Component*) &mute })
            addAndMakeVisible (c);
        mute.setButtonText ("");
        ma = std::make_unique<APVTS::ButtonAttachment> (f.params, "mute", mute);
        setSize (1000, 680);
        startTimerHz (15);
    }
    ~Editor() override { setLookAndFeel (nullptr); }

    void paint (Graphics& g) override
    {
        for (int y = 0; y < getHeight(); y += 68) // floorboards
        {
            g.setColour (Colour (0xff4a2f1c).darker ((y / 68 % 3) * 0.15f)); g.fillRect (0, y, getWidth(), 68);
            g.setColour (Colours::black.withAlpha (0.5f)); g.fillRect (0, y, getWidth(), 2);
        }
        auto rack = Rectangle<float> (10, 10, 980, 140);
        box (g, rack, Colour (0xff2c2e31), 6); screws (g, rack.reduced (8));
        g.setColour (Colour (0xff031008)); g.fillRoundedRectangle (40, 24, 700, 112, 8);
        g.setColour (Colour (0xff5dff9b));
        g.setFont (46.0f); g.drawText (note, 50, 30, 120, 90, Justification::centred);
        g.setFont (15.0f); g.drawText (info, 190, 104, 530, 24, Justification::centred);
        for (int i = -10; i <= 10; ++i) // LED strip, 5 cents per lamp
        {
            const bool lit = note != "-" && std::abs (cents - i * 5.0f) < 2.6f;
            g.setColour ((i == 0 ? Colour (0xff4ade80) : std::abs (i) < 4 ? Colour (0xffffd166) : Colour (0xffff4d4d)).withAlpha (lit ? 1.0f : 0.18f));
            g.fillRoundedRectangle (450.0f + i * 24.0f, i == 0 ? 42.0f : 52.0f, 14, i == 0 ? 52.0f : 32.0f, 3);
        }
        g.setColour (Colours::white); g.drawText ("Mute", 880, 98, 90, 24, Justification::centred);
    }
    void resized() override
    {
        ref.setBounds (770, 24, 90, 112);
        mute.setBounds (900, 50, 50, 50);
        gate.setBounds (10, 232, 170, 430);
        jaw.setBounds (185, 232, 220, 430);
        cho.setBounds (410, 232, 220, 430);
        amp.setBounds (640, 165, 350, 280);
        cab.setBounds (640, 445, 350, 225);
    }
    void timerCallback() override
    {
        const float hz = p.pitch();
        note = "-"; info = "Play a single string";
        if (hz > 0)
        {
            static const char* names[] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
            const float midi = 69 + 12 * std::log2 (hz / p.get ("ref"));
            const int k = roundToInt (midi);
            cents = (midi - (float) k) * 100;
            note = names[((k % 12) + 12) % 12] + String (k / 12 - 1);
            info = std::abs (cents) < 4 ? "In tune" : cents < 0 ? "Flat, tune up" : "Sharp, tune down";
        }
        repaint (0, 0, 1000, 150);
    }
};

AudioProcessorEditor* Flamboyant::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Flamboyant(); }
