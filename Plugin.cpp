#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

using Coeffs  = juce::dsp::IIR::Coefficients<float>;
using Shaper  = juce::dsp::IIR::ArrayCoefficients<float>;
using Filter  = juce::dsp::ProcessorDuplicator<juce::dsp::IIR::Filter<float>, Coeffs>;
using APVTS   = juce::AudioProcessorValueTreeState;

static APVTS::ParameterLayout makeLayout()
{
    APVTS::ParameterLayout layout;
    auto knob = [&] (const char* id, const char* name, float start)
    {
        layout.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { id, 1 }, name, 0.0f, 1.0f, start));
    };
    auto toggle = [&] (const char* id, const char* name, bool start)
    {
        layout.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { id, 1 }, name, start));
    };

    toggle ("gritOn", "Grit on", false);
    knob ("grit", "Grit", 0.5f);       knob ("gritTone", "Grit tone", 0.5f);  knob ("gritLevel", "Grit level", 0.6f);
    toggle ("flamOn", "Flamboyance on", true);
    knob ("flair", "Flamboyance", 0.6f); knob ("drive", "Drive", 0.35f);      knob ("level", "Level", 0.7f);
    toggle ("ampOn", "Amp on", true);
    knob ("gain", "Amp gain", 0.3f);   knob ("bass", "Bass", 0.5f);           knob ("mid", "Mid", 0.5f);
    knob ("treble", "Treble", 0.5f);   knob ("master", "Master", 0.6f);
    toggle ("cabOn", "Cab on", true);
    knob ("bright", "Cab brightness", 0.5f);
    toggle ("mute", "Mute while tuning", false);
    layout.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { "ref", 1 }, "Reference A4",
                juce::NormalisableRange<float> (415.0f, 466.0f, 1.0f), 440.0f));
    return layout;
}

class Flamboyant : public juce::AudioProcessor
{
public:
    static constexpr int tunerSize = 4096;

    Flamboyant()
        : AudioProcessor (BusesProperties()
              .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
              .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
          params (*this, nullptr, "PARAMS", makeLayout())
    {
        for (auto& s : tunerData) s = 0.0f;
    }

    void prepareToPlay (double newRate, int maxBlock) override
    {
        rate = newRate;
        juce::dsp::ProcessSpec spec { rate, (juce::uint32) maxBlock, (juce::uint32) getTotalNumOutputChannels() };

        chorus.prepare (spec);
        chorus.setRate (0.9f);
        chorus.setDepth (0.25f);
        chorus.setCentreDelay (8.0f);
        chorus.setFeedback (0.1f);

        for (auto* f : { &gritTone, &sparkle, &low, &mid, &high, &cabHp, &cabBody, &cabBite, &cabLp1, &cabLp2 })
        {
            *f->state = *Coeffs::makeLowPass (rate, 1000.0f);   // sets up a second-order filter
            f->prepare (spec);
        }

        echo.setSize (2, (int) (rate * 0.35));
        echo.clear();
        echoPos = 0;
        step = juce::jmax (1, juce::roundToInt (rate / 48000.0));
        tunerRate = rate / step;
    }

    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        const auto out = l.getMainOutputChannelSet();
        return out == l.getMainInputChannelSet()
            && (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo());
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        const int channels = buffer.getNumChannels();
        const int samples  = buffer.getNumSamples();

        // Tuner listens to the dry guitar (first input)
        int w = writePos.load();
        for (int i = 0; i < samples; i += step)
        {
            tunerData[(size_t) w] = buffer.getSample (0, i);
            w = (w + 1) % tunerSize;
        }
        writePos = w;

        juce::dsp::AudioBlock<float> block (buffer);
        juce::dsp::ProcessContextReplacing<float> context (block);
        auto run = [&] (Filter& f, const std::array<float, 6>& c) { *f.state = c; f.process (context); };
        auto db  = [] (float d) { return juce::Decibels::decibelsToGain (d); };

        if (on ("gritOn"))
        {
            const float g = 3.0f + get ("grit") * 60.0f, out = get ("gritLevel") * 0.6f;
            shape (buffer, [=] (float x) { return juce::jlimit (-0.7f, 0.9f, x * g) * out; });
            run (gritTone, Shaper::makeLowPass (rate, 1200.0f + get ("gritTone") * 6000.0f));
        }

        if (on ("flamOn"))
        {
            const float flair = get ("flair"), level = get ("level");
            const float g = 1.0f + get ("drive") * 15.0f, trim = 1.0f / std::sqrt (g);
            shape (buffer, [=] (float x) { return std::tanh (x * g) * trim; });
            run (sparkle, Shaper::makeHighShelf (rate, 3000.0f, 0.707f, db (flair * 9.0f)));
            chorus.setMix (flair * 0.5f);
            chorus.process (context);

            const int length = echo.getNumSamples();
            for (int i = 0; i < samples; ++i)
            {
                for (int ch = 0; ch < channels; ++ch)
                {
                    auto* d = buffer.getWritePointer (ch);
                    const float repeat = echo.getSample (ch, echoPos);
                    echo.setSample (ch, echoPos, d[i] + repeat * 0.35f);
                    d[i] = (d[i] + repeat * flair * 0.45f) * level;
                }
                echoPos = (echoPos + 1) % length;
            }
        }

        if (on ("ampOn"))
        {
            const float g = 1.0f + get ("gain") * 20.0f, trim = 1.0f / std::sqrt (g);
            const float bias = std::tanh (0.2f);   // slight asymmetry, like a tube stage
            shape (buffer, [=] (float x) { return (std::tanh (x * g + 0.2f) - bias) * trim; });
            run (low,  Shaper::makeLowShelf   (rate, 150.0f,  0.707f, db ((get ("bass")   - 0.5f) * 24.0f)));
            run (mid,  Shaper::makePeakFilter (rate, 700.0f,  0.8f,   db ((get ("mid")    - 0.5f) * 24.0f)));
            run (high, Shaper::makeHighShelf  (rate, 2500.0f, 0.707f, db ((get ("treble") - 0.5f) * 24.0f)));
            buffer.applyGain (get ("master") * 1.5f);
        }

        if (on ("cabOn"))
        {
            run (cabHp,   Shaper::makeHighPass (rate, 80.0f));
            run (cabBody, Shaper::makePeakFilter (rate, 120.0f, 1.0f, db (3.0f)));
            run (cabBite, Shaper::makePeakFilter (rate, 2500.0f, 1.0f, db (4.0f)));
            const float cut = 3500.0f + get ("bright") * 3000.0f;
            run (cabLp1, Shaper::makeLowPass (rate, cut));
            run (cabLp2, Shaper::makeLowPass (rate, cut));
        }

        if (on ("mute")) buffer.clear();
    }

    // Returns the pitch in Hz, or 0 when there is no clear note (YIN method)
    float detectPitch() const
    {
        std::array<float, tunerSize> x;
        const int start = writePos.load();
        float energy = 0.0f;
        for (int i = 0; i < tunerSize; ++i)
        {
            x[(size_t) i] = tunerData[(size_t) ((start + i) % tunerSize)].load();
            energy += x[(size_t) i] * x[(size_t) i];
        }
        if (energy / tunerSize < 1.0e-5f) return 0.0f;

        const int maxLag = juce::jmin (tunerSize / 2, (int) (tunerRate / 55.0));
        const int minLag = juce::jmax (2, (int) (tunerRate / 1200.0));
        std::vector<float> d ((size_t) maxLag + 1, 1.0f);
        float sum = 0.0f;
        for (int lag = 1; lag <= maxLag; ++lag)
        {
            float diff = 0.0f;
            for (int i = 0; i < tunerSize / 2; ++i)
            {
                const float e = x[(size_t) i] - x[(size_t) (i + lag)];
                diff += e * e;
            }
            sum += diff;
            d[(size_t) lag] = sum > 0.0f ? diff * (float) lag / sum : 1.0f;
        }
        for (int lag = minLag; lag < maxLag; ++lag)
        {
            if (d[(size_t) lag] > 0.15f) continue;
            while (lag + 1 < maxLag && d[(size_t) lag + 1] < d[(size_t) lag]) ++lag;
            const float a = d[(size_t) lag - 1], b = d[(size_t) lag], c = d[(size_t) lag + 1];
            const float bend = a - 2.0f * b + c;
            const float offset = bend != 0.0f ? 0.5f * (a - c) / bend : 0.0f;
            return (float) (tunerRate / (lag + offset));
        }
        return 0.0f;
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override                     { return true; }
    const juce::String getName() const override         { return "Flamboyant"; }
    bool acceptsMidi() const override                   { return false; }
    bool producesMidi() const override                  { return false; }
    double getTailLengthSeconds() const override        { return 2.0; }
    int getNumPrograms() override                       { return 1; }
    int getCurrentProgram() override                    { return 0; }
    void setCurrentProgram (int) override               {}
    const juce::String getProgramName (int) override    { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& data) override
    {
        if (auto xml = params.copyState().createXml())
            copyXmlToBinary (*xml, data);
    }
    void setStateInformation (const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary (data, size))
            params.replaceState (juce::ValueTree::fromXml (*xml));
    }

    float get (const char* id) const { return params.getRawParameterValue (id)->load(); }
    bool on (const char* id) const   { return get (id) > 0.5f; }

    APVTS params;

private:
    template <typename Fn>
    static void shape (juce::AudioBuffer<float>& b, Fn fn)
    {
        for (int ch = 0; ch < b.getNumChannels(); ++ch)
        {
            auto* d = b.getWritePointer (ch);
            for (int i = 0; i < b.getNumSamples(); ++i) d[i] = fn (d[i]);
        }
    }

    juce::dsp::Chorus<float> chorus;
    Filter gritTone, sparkle, low, mid, high, cabHp, cabBody, cabBite, cabLp1, cabLp2;
    juce::AudioBuffer<float> echo;
    std::array<std::atomic<float>, tunerSize> tunerData;
    std::atomic<int> writePos { 0 };
    int echoPos = 0, step = 1;
    double rate = 44100.0, tunerRate = 44100.0;
};

//==============================================================================
struct Look : juce::LookAndFeel_V4
{
    Look()
    {
        setColour (juce::Slider::textBoxTextColourId, juce::Colours::white);
        setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
    }
    void drawRotarySlider (juce::Graphics& g, int x, int y, int w, int h, float pos,
                           float from, float to, juce::Slider&) override
    {
        auto area = juce::Rectangle<int> (x, y, w, h).toFloat();
        const float r = juce::jmin (area.getWidth(), area.getHeight()) * 0.5f - 3.0f;
        const auto c = area.getCentre();
        g.setColour (juce::Colour (0xff17121f));
        g.fillEllipse (c.x - r, c.y - r, r * 2, r * 2);
        g.setColour (juce::Colour (0xffffd166));
        const float angle = from + pos * (to - from);
        g.drawLine ({ c, c.getPointOnCircumference (r - 2.0f, angle) }, 3.0f);
        juce::Path arc;
        arc.addCentredArc (c.x, c.y, r + 2.0f, r + 2.0f, 0.0f, from, angle, true);
        g.strokePath (arc, juce::PathStrokeType (2.5f));
    }
};

struct Knob : juce::Component
{
    Knob (APVTS& state, const juce::String& id, const juce::String& text)
    {
        slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
        slider.setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
        slider.setPopupDisplayEnabled (true, false, nullptr);
        label.setText (text, juce::dontSendNotification);
        label.setJustificationType (juce::Justification::centred);
        label.setColour (juce::Label::textColourId, juce::Colours::white);
        addAndMakeVisible (slider);
        addAndMakeVisible (label);
        attach = std::make_unique<APVTS::SliderAttachment> (state, id, slider);
    }
    void resized() override
    {
        auto r = getLocalBounds();
        label.setBounds (r.removeFromBottom (18));
        slider.setBounds (r);
    }
    juce::Slider slider;
    juce::Label label;
    std::unique_ptr<APVTS::SliderAttachment> attach;
};

struct Pedal : juce::Component
{
    Pedal (APVTS& state, const juce::String& title, const juce::String& onId, juce::Colour paintColour,
           std::initializer_list<std::pair<const char*, const char*>> controls)
        : name (title), colour (paintColour)
    {
        for (auto& c : controls)
            addAndMakeVisible (knobs.add (new Knob (state, c.first, c.second)));
        foot.setClickingTogglesState (true);
        foot.setColour (juce::TextButton::buttonColourId, juce::Colour (0xff4a4454));
        foot.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xfffff3b0));
        foot.setColour (juce::TextButton::textColourOnId, juce::Colours::black);
        foot.onStateChange = [this] { foot.setButtonText (foot.getToggleState() ? "On" : "Off"); };
        addAndMakeVisible (foot);
        attach = std::make_unique<APVTS::ButtonAttachment> (state, onId, foot);
        foot.setButtonText (foot.getToggleState() ? "On" : "Off");
    }
    void paint (juce::Graphics& g) override
    {
        auto r = getLocalBounds().toFloat();
        g.setColour (colour);
        g.fillRoundedRectangle (r, 14.0f);
        g.setColour (juce::Colours::white);
        g.setFont (juce::Font (juce::FontOptions (21.0f, juce::Font::bold | juce::Font::italic)));
        g.drawText (name, getLocalBounds().removeFromTop (40), juce::Justification::centred);
    }
    void resized() override
    {
        auto r = getLocalBounds().reduced (10);
        r.removeFromTop (34);
        foot.setBounds (r.removeFromBottom (44).reduced (20, 4));
        const int cols = knobs.size() > 3 ? 2 : 1;
        const int rows = (knobs.size() + cols - 1) / cols;
        for (int i = 0; i < knobs.size(); ++i)
            knobs[i]->setBounds (r.getX() + (i % cols) * r.getWidth() / cols,
                                 r.getY() + (i / cols) * r.getHeight() / rows,
                                 r.getWidth() / cols, r.getHeight() / rows);
    }
    juce::String name;
    juce::Colour colour;
    juce::OwnedArray<Knob> knobs;
    juce::TextButton foot;
    std::unique_ptr<APVTS::ButtonAttachment> attach;
};

class Editor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit Editor (Flamboyant& p)
        : AudioProcessorEditor (p), proc (p),
          grit (p.params, "Grit", "gritOn", juce::Colour (0xffb3261e), { { "grit", "Grit" }, { "gritTone", "Tone" }, { "gritLevel", "Level" } }),
          flam (p.params, "Flamboyant", "flamOn", juce::Colour (0xffc2187a), { { "flair", "Flair" }, { "drive", "Drive" }, { "level", "Level" } }),
          amp (p.params, "Amp", "ampOn", juce::Colour (0xff1f6f78), { { "gain", "Gain" }, { "bass", "Bass" }, { "mid", "Mid" }, { "treble", "Treble" }, { "master", "Master" } }),
          cab (p.params, "Cab", "cabOn", juce::Colour (0xff7a4b21), { { "bright", "Brightness" } })
    {
        setLookAndFeel (&look);
        for (auto* c : { &grit, &flam, &amp, &cab }) addAndMakeVisible (c);

        ref.setSliderStyle (juce::Slider::IncDecButtons);
        ref.setTextBoxStyle (juce::Slider::TextBoxLeft, false, 80, 26);
        ref.setTextValueSuffix (" Hz");
        addAndMakeVisible (ref);
        refAttach = std::make_unique<APVTS::SliderAttachment> (p.params, "ref", ref);
        mute.setButtonText ("Mute while tuning");
        addAndMakeVisible (mute);
        muteAttach = std::make_unique<APVTS::ButtonAttachment> (p.params, "mute", mute);

        setSize (920, 520);
        startTimerHz (15);
    }
    ~Editor() override { setLookAndFeel (nullptr); }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff2b1a47));
        g.setColour (juce::Colour (0xff120c1c));
        g.fillRoundedRectangle (screen.toFloat(), 12.0f);

        auto r = screen.reduced (20, 10);
        g.setColour (juce::Colours::white);
        g.setFont (44.0f);
        g.drawText (note, r.removeFromLeft (110), juce::Justification::centred);

        // needle scale: -50 to +50 cents
        auto scale = r.reduced (20, 0).toFloat();
        g.setFont (15.0f);
        g.drawText (status, scale.removeFromBottom (24.0f), juce::Justification::centred);
        for (int c = -50; c <= 50; c += 10)
        {
            const float x = scale.getX() + (c + 50) / 100.0f * scale.getWidth();
            g.fillRect (x, scale.getCentreY() - (c == 0 ? 20.0f : 8.0f), 2.0f, c == 0 ? 40.0f : 16.0f);
        }
        if (note != "-")
        {
            g.setColour (std::abs (cents) < 4.0f ? juce::Colour (0xff4ade80) : juce::Colour (0xffffd166));
            g.fillRoundedRectangle (scale.getX() + (cents + 50.0f) / 100.0f * scale.getWidth() - 4.0f,
                                    scale.getCentreY() - 24.0f, 9.0f, 48.0f, 4.0f);
        }
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (14);
        auto top = r.removeFromTop (110);
        auto side = top.removeFromRight (190);
        screen = top.withTrimmedRight (12);
        ref.setBounds (side.removeFromTop (55).reduced (4, 12));
        mute.setBounds (side.reduced (4, 10));
        r.removeFromTop (14);
        const int w = (r.getWidth() - 36) / 4;
        for (auto* c : { &grit, &flam, &amp, &cab })
        {
            c->setBounds (r.removeFromLeft (w));
            r.removeFromLeft (12);
        }
    }

private:
    void timerCallback() override
    {
        const float hz = proc.detectPitch();
        if (hz > 0.0f)
        {
            static const char* names[] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
            const float midi = 69.0f + 12.0f * std::log2 (hz / proc.get ("ref"));
            const int nearest = juce::roundToInt (midi);
            cents = (midi - (float) nearest) * 100.0f;
            note = names[((nearest % 12) + 12) % 12] + juce::String (nearest / 12 - 1);
            status = std::abs (cents) < 4.0f ? "In tune" : (cents < 0 ? "Flat, tune up" : "Sharp, tune down");
        }
        else
        {
            note = "-";
            status = "Play a single string";
        }
        repaint (screen);
    }

    Flamboyant& proc;
    Look look;
    Pedal grit, flam, amp, cab;
    juce::Slider ref;
    juce::ToggleButton mute;
    std::unique_ptr<APVTS::SliderAttachment> refAttach;
    std::unique_ptr<APVTS::ButtonAttachment> muteAttach;
    juce::Rectangle<int> screen;
    juce::String note { "-" }, status { "Play a single string" };
    float cents = 0.0f;
};

juce::AudioProcessorEditor* Flamboyant::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Flamboyant(); }
