use synthphone_e_vocal_dsp::{
    MusicalSettings, ProcessingMode, VocalEffectsConfig, VocalStreamState,
    dsp::{Fft1024, FftOps},
    process_vocal_effects_1024_stream,
};

fn frame(mix: f32, carrier: bool) -> [f32; 1024] {
    let mut input =
        core::array::from_fn(|i| 0.2 * (core::f32::consts::TAU * 200.0 * i as f32 / 48000.0).sin());
    let mut carrier = core::array::from_fn(|i| {
        if carrier {
            2.0 * ((330.0 * i as f32 / 48000.0) % 1.0) - 1.0
        } else {
            0.0
        }
    });
    process_vocal_effects_1024_stream(
        &mut input,
        Some(&mut carrier),
        &mut [0.0; 1024],
        &mut [0.0; 1024],
        &mut [1.0; 512],
        &mut [1.0; 512],
        &mut VocalStreamState::new(),
        &VocalEffectsConfig { vocoder_mix: mix, ..Default::default() },
        &MusicalSettings { mode: ProcessingMode::Vocode, ..Default::default() },
    )
}

#[test]
fn zero_amount_keeps_the_original_voice_even_without_a_carrier() {
    let output = frame(0.0, false);
    let window = Fft1024::get_hann_window();
    for (i, &sample) in output.iter().enumerate() {
        let original = 0.2 * (core::f32::consts::TAU * 200.0 * i as f32 / 48000.0).sin();
        assert!((sample - original * window[i] * window[i]).abs() < 1e-6);
    }
}

#[test]
fn middle_amount_is_a_time_aligned_blend_of_dry_and_full_vocoder() {
    let dry = frame(0.0, true);
    let wet = frame(1.0, true);
    let middle = frame(0.5, true);
    assert!(dry.iter().zip(wet).any(|(&a, b)| (a - b).abs() > 0.01));
    for ((&a, b), actual) in dry.iter().zip(wet).zip(middle) {
        assert!((actual - (a + b) * 0.5).abs() < 1e-6);
    }
}

#[test]
fn sparse_carriers_preserve_fricatives_and_mute_with_the_note() {
    use synthphone_e_vocal_dsp::audio::{Oscillator, Waveform};
    for waveform in [Waveform::Triangle, Waveform::Sine, Waveform::Saw] {
        let mut oscillator = Oscillator::new(220.0, 48_000.0, waveform);
        let excitation: [f32; 1024] = core::array::from_fn(|_| oscillator.next_carrier());
        // Incommensurate with the carrier, with most power above 3 kHz.
        let burst: [f32; 1024] = core::array::from_fn(|i| {
            let t = core::f32::consts::TAU * i as f32 / 48_000.0;
            0.1 * ((t * 5173.0).sin() + (t * 6719.0).sin())
        });
        let run = |gain, consonants, polarity| {
            let mut state = VocalStreamState::new();
            let mut input = [0.; 1024];
            let mut carrier = [0.; 1024];
            let mut output = [0.; 1024];
            for start in (0..1024).step_by(256) {
                input.copy_within(256.., 0);
                carrier.copy_within(256.., 0);
                for i in 0..256 {
                    input[768 + i] = burst[start + i] * polarity;
                    carrier[768 + i] = excitation[start + i] * gain;
                }
                output = process_vocal_effects_1024_stream(
                    &mut input,
                    Some(&mut carrier),
                    &mut [0.; 1024],
                    &mut [0.; 1024],
                    &mut [1.; 512],
                    &mut [1.; 512],
                    &mut state,
                    &VocalEffectsConfig { vocoder_consonants: consonants, ..Default::default() },
                    &MusicalSettings { mode: ProcessingMode::Vocode, ..Default::default() },
                );
            }
            output
        };
        let full = run(1., 1., 1.);
        let quiet = run(0.125, 1., 1.);
        // Envelope detection is polarity independent. A dry mic bypass would invert.
        assert_eq!(full, run(1., 1., -1.));
        let energy = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
        assert!(energy(&full) > 0.01, "lost fricatives");
        assert!(quiet.iter().zip(full).all(|(&q, f)| (q - f * 0.125).abs() < 1e-6));
        assert!(run(0., 1., 1.).iter().all(|&x| x == 0.));
        if matches!(waveform, Waveform::Sine) {
            assert!(energy(&full) > 100. * energy(&run(1., 0., 1.)));
        }
    }
}

#[test]
fn only_the_new_hop_advances_the_bank_and_reset_drops_all_history() {
    let run = |state: &mut VocalStreamState, history: f32, signal: f32| {
        let mut mic = core::array::from_fn(|i| {
            if i < 768 {
                history
            } else {
                signal * (0.1 * i as f32).sin()
            }
        });
        let mut synth = mic;
        process_vocal_effects_1024_stream(
            &mut mic,
            Some(&mut synth),
            &mut [0.; 1024],
            &mut [0.; 1024],
            &mut [1.; 512],
            &mut [1.; 512],
            state,
            &VocalEffectsConfig::default(),
            &MusicalSettings { mode: ProcessingMode::Vocode, ..Default::default() },
        )
    };
    let mut a = VocalStreamState::new();
    let mut b = VocalStreamState::new();
    let first = run(&mut a, 0., 1.);
    assert!(first[768..].iter().any(|x| x.abs() > 1e-4));
    assert_eq!(first, run(&mut b, 0., 1.));
    assert_eq!(run(&mut a, 0., 1.), run(&mut b, -0.8, 1.));
    a.reset();
    assert_eq!(run(&mut a, 0., 0.), [0.; 1024]);
    a.reset();
    assert_eq!(first, run(&mut a, 0., 1.));
}
