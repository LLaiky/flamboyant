#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

using Filter = juce::dsp::ProcessorDuplicator<juce::dsp::IIR::Filter<float>,
                                              juce::dsp::IIR::Coefficients<float>>;

class Flamboyant : public juce::AudioProcessor
{
public:
    Flamboyant()
        : AudioProcessor (BusesProperties()
              .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
              .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
          params (*this, nullptr, "PARAMS", {
              knob ("flair", "Flamboyance", 0.6f),
              knob ("drive", "Drive",       0.35f),
              knob ("level", "Level",       0.7f) })
    {}

    void prepareToPlay (double rate, int blockSize) override
    {
        sampleRate = rate;
        juce::dsp::ProcessSpec spec { rate, (juce::uint32) blockSize,
                                      (juce::uint32) getTotalNumOutputChannels() };
        chorus.prepare (spec);
        chorus.setRate (0.9f);
        chorus.setDepth (0.25f);
        chorus.setCentreDelay (8.0f);
        chorus.setFeedback (0.1f);
        sparkle.prepare (spec);
        *sparkle.state = *juce::dsp::IIR::Coefficients<float>::makeHighShelf (rate, 3000.0, 0.707f, 1.0f);
        echo.setSize (2, (int) (rate * 0.35));   // 350 ms echo
        echo.clear();
        echoPos = 0;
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
        const float flair = *params.getRawParameterValue ("flair");
        const float drive = *params.getRawParameterValue ("drive");
        const float level = *params.getRawParameterValue ("level");

        const int channels = buffer.getNumChannels();
        const int samples  = buffer.getNumSamples();

        // 1. Grit: soft clipping
        const float gain = 1.0f + drive * 15.0f;
        const float trim = 1.0f / std::sqrt (gain);
        for (int ch = 0; ch < channels; ++ch)
        {
            auto* d = buffer.getWritePointer (ch);
            for (int i = 0; i < samples; ++i)
                d[i] = std::tanh (d[i] * gain) * trim;
        }

        juce::dsp::AudioBlock<float> block (buffer);
        juce::dsp::ProcessContextReplacing<float> context (block);

        // 2. Sparkle: up to +9 dB of treble (no allocation on the audio thread)
        *sparkle.state = juce::dsp::IIR::ArrayCoefficients<float>::makeHighShelf (
            sampleRate, 3000.0f, 0.707f, juce::Decibels::decibelsToGain (flair * 9.0f));
        sparkle.process (context);

        // 3. Swirl: chorus
        chorus.setMix (flair * 0.5f);
        chorus.process (context);

        // 4. Strut: echo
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

    juce::AudioProcessorEditor* createEditor() override { return new juce::GenericAudioProcessorEditor (*this); }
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

private:
    static std::unique_ptr<juce::AudioParameterFloat> knob (const char* id, const char* name, float start)
    {
        return std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { id, 1 }, name, 0.0f, 1.0f, start);
    }

    juce::AudioProcessorValueTreeState params;
    juce::dsp::Chorus<float> chorus;
    Filter sparkle;
    juce::AudioBuffer<float> echo;
    int echoPos = 0;
    double sampleRate = 44100.0;
};

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Flamboyant(); }
