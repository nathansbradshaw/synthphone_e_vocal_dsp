use libm::{expf, floorf, sqrtf};
pub mod harmony_stream;
pub(crate) mod vocoder;

use crate::{
    MusicalSettings, VocalEffectsConfig,
    dsp::{
        FftOps, calculate_pitch_shift, calculate_pitch_shift_with_state, extract_cepstral_envelope,
        frequency_analysis, smooth_magnitudes,
    },
};

// Shared by dry and corrected formants to keep the embedded image bounded.
#[inline(never)]
fn sample_envelope(envelope: &[f32], position: f32) -> f32 {
    let position = position.clamp(0.0, (envelope.len() - 1) as f32);
    let bin = position as usize;
    let fraction = position - bin as f32;
    envelope[bin] * (1.0 - fraction) + envelope[(bin + 1).min(envelope.len() - 1)] * fraction
}

/// Generic pitch correction processing (pitch correction)
pub fn process_pitch_correction_generic<const N: usize, const HALF_N: usize, F>(
    unwrapped_buffer: &mut [f32; N],
    last_input_phases: &mut [f32; N],
    last_output_phases: &mut [f32; N],
    previous_pitch_shift_ratio: f32,
    config: &VocalEffectsConfig,
    settings: &MusicalSettings,
) -> [f32; N]
where
    F: FftOps<N, HALF_N>,
{
    pitch_correction::<N, HALF_N, F>(
        unwrapped_buffer,
        last_input_phases,
        last_output_phases,
        previous_pitch_shift_ratio,
        None,
        None,
        config,
        settings,
    )
}

/// Like the legacy entry point, but retains correction and uses configured speed/strength.
pub fn process_pitch_correction_generic_with_state<const N: usize, const HALF_N: usize, F>(
    unwrapped_buffer: &mut [f32; N],
    last_input_phases: &mut [f32; N],
    last_output_phases: &mut [f32; N],
    ratio: &mut f32,
    config: &VocalEffectsConfig,
    settings: &MusicalSettings,
) -> [f32; N]
where
    F: FftOps<N, HALF_N>,
{
    pitch_correction::<N, HALF_N, F>(
        unwrapped_buffer,
        last_input_phases,
        last_output_phases,
        *ratio,
        Some(ratio),
        None,
        config,
        settings,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pitch_correction<const N: usize, const HALF_N: usize, F>(
    unwrapped_buffer: &mut [f32; N],
    last_input_phases: &mut [f32; N],
    last_output_phases: &mut [f32; N],
    previous_pitch_shift_ratio: f32,
    correction_state: Option<&mut f32>,
    source_pitch: Option<f32>,
    config: &VocalEffectsConfig,
    settings: &MusicalSettings,
) -> [f32; N]
where
    F: FftOps<N, HALF_N>,
{
    let hop_size = (N as f32 * config.hop_ratio) as usize;
    let bin_width = config.sample_rate / N as f32;
    let period_pitch = source_pitch
        .unwrap_or_else(|| frequency_analysis::find_pitch_harmony(unwrapped_buffer, config));

    let analysis_window_buffer = F::get_hann_window();
    // A rejected period is unvoiced, not an invitation to invent a spectral
    // pitch. Preserve consonants and breath with the same two Hann windows as
    // voiced overlap-add, and release correction before the next phrase.
    if !period_pitch.is_finite() || period_pitch <= 0.0 {
        if let Some(ratio) = correction_state {
            *ratio = 1.0;
        }
        last_input_phases.fill(0.0);
        last_output_phases.fill(0.0);
        return core::array::from_fn(|i| {
            unwrapped_buffer[i] * analysis_window_buffer[i] * analysis_window_buffer[i]
        });
    }
    let mut full_spectrum = [microfft::Complex32 { re: 0.0, im: 0.0 }; N];
    let mut analysis_magnitudes = [0.0; HALF_N];
    let mut analysis_frequencies = [0.0; HALF_N];
    let mut envelope = [1.0f32; HALF_N];

    let formant = settings.formant;

    // Apply windowing
    for i in 0..N {
        unwrapped_buffer[i] *= analysis_window_buffer[i];
    }

    // Forward FFT
    let fft_result = F::forward_fft(unwrapped_buffer);

    // Process frequency bins - limit to the actual number of bins we have arrays for
    frequency_analysis::perform_phase_vocoder_analysis::<N, HALF_N>(
        fft_result,
        last_input_phases,
        &mut analysis_magnitudes,
        &mut analysis_frequencies,
        hop_size,
    );

    let octave_factor = settings.octave_ratio;

    // Extract formant envelope if needed
    if formant != 0 {
        extract_cepstral_envelope::<N, HALF_N, F>(&analysis_magnitudes, &mut envelope);
    }

    let period_pitch = frequency_analysis::resolve_pitch_octave(
        period_pitch,
        &analysis_magnitudes,
        bin_width,
        config.max_frequency.min(config.sample_rate * 0.5),
        0.0,
    );
    // Refine the period estimate with a nearby spectral phase only when they
    // agree within half a percent. Low-bin phase leakage can otherwise bias
    // an apparently steady note by tens of cents.
    let fundamental_index = (floorf(period_pitch / bin_width + 0.5) as usize).clamp(1, HALF_N - 1);
    let mut phase_bin = fundamental_index;
    for bin in fundamental_index.saturating_sub(1).max(1)..=(fundamental_index + 1).min(HALF_N - 1)
    {
        if analysis_magnitudes[bin] > analysis_magnitudes[phase_bin] {
            phase_bin = bin;
        }
    }
    let refined_pitch = analysis_frequencies[phase_bin] * bin_width;
    let fundamental_frequency = if (refined_pitch / period_pitch - 1.0).abs() > 0.005 {
        period_pitch
    } else {
        refined_pitch
    };

    // Calculate pitch shift
    let pitch_shift_ratio = if let Some(ratio) = correction_state {
        let voiced = analysis_magnitudes.iter().any(|&m| m > config.magnitude_threshold);
        calculate_pitch_shift_with_state(
            ratio,
            settings,
            config,
            if voiced { fundamental_frequency } else { 0.0 },
        )
    } else {
        calculate_pitch_shift(
            &analysis_magnitudes,
            &analysis_frequencies,
            previous_pitch_shift_ratio,
            settings,
            bin_width,
            fundamental_frequency,
        )
    };

    let formant_ratio = match formant {
        1 => settings.formant_male_ratio,
        2 => settings.formant_female_ratio,
        _ => 1.0,
    };
    let use_formants = formant != 0;

    let total_ratio = pitch_shift_ratio * octave_factor;

    {
        // Move complete harmonic lobes together, preserving their input phase
        // relationships. The same center correction is used by Harmony.
        let difference = fundamental_frequency * (total_ratio - 1.0);
        last_output_phases[0] = crate::dsp::wrap_phase(
            last_output_phases[0]
                + core::f32::consts::TAU * difference * hop_size as f32 / config.sample_rate,
        );
        let center = core::f32::consts::PI * (N as f32 - 1.0) / N as f32;
        let mut previous_harmonic = 0;
        let (mut shift, mut fraction) = (0_isize, 0.0);
        let (mut low, mut high) = ((0.0, 0.0), (0.0, 0.0));
        for i in 1..HALF_N {
            if analysis_magnitudes[i] <= config.magnitude_threshold {
                continue;
            }
            let harmonic =
                (floorf(i as f32 * bin_width / fundamental_frequency + 0.5) as usize).max(1);
            if harmonic != previous_harmonic {
                let delta = harmonic as f32 * difference / bin_width;
                shift = floorf(delta) as isize;
                fraction = delta - shift as f32;
                let phase = harmonic as f32 * last_output_phases[0] - shift as f32 * center;
                low = harmony_stream::sin_cos(crate::dsp::wrap_phase(phase));
                high = harmony_stream::sin_cos(crate::dsp::wrap_phase(phase - center));
                previous_harmonic = harmonic;
            }
            let formant_gain = if use_formants && harmonic > 1 {
                let shifted = sample_envelope(&envelope, i as f32 / formant_ratio);
                (shifted / envelope[i].max(1e-6)).clamp(0.125, 8.0)
            } else {
                1.0
            };
            for (offset, weight, (sin, cos)) in [(0, 1.0 - fraction, low), (1, fraction, high)] {
                let destination = i as isize + shift + offset;
                let bin = destination.unsigned_abs();
                if bin >= HALF_N || weight <= 0.0 {
                    continue;
                }
                let gain = weight * formant_gain;
                let re = (fft_result[i].re * cos - fft_result[i].im * sin) * gain;
                let im = (fft_result[i].re * sin + fft_result[i].im * cos) * gain;
                full_spectrum[bin].re += re;
                full_spectrum[bin].im += if destination < 0 { -im } else { im };
            }
        }
        full_spectrum[0].im = 0.0;
        for i in 1..HALF_N {
            full_spectrum[N - i] = full_spectrum[i].conj();
        }
    }

    // Inverse FFT
    let time_domain_result = F::inverse_fft(&mut full_spectrum);
    let mut output_samples = [0.0f32; N];

    for i in 0..N {
        let mut sample = time_domain_result[i].re;
        sample *= analysis_window_buffer[i];
        if sample.abs() > 0.95 {
            let sign = if sample >= 0.0 { 1.0 } else { -1.0 };
            let compressed = 0.95 - 0.05 * expf(-sample.abs());
            sample = sign * compressed;
        }
        output_samples[i] = sample;
    }

    output_samples
}

/// Transfer a smoothed vocal envelope onto the original carrier spectrum.
/// Apply per-note gains while constructing a polyphonic carrier; this function
/// preserves those gains rather than normalizing them away bin by bin.
#[inline(never)]
pub fn process_vocode_generic<const N: usize, const HALF_N: usize, F>(
    input_buffer: &mut [f32; N],
    carrier_buffer: &mut [f32; N],
    _last_input_phases: &mut [f32; N],
    _last_output_phases: &mut [f32; N],
    config: &VocalEffectsConfig,
    settings: &MusicalSettings,
) -> [f32; N]
where
    F: FftOps<N, HALF_N>,
{
    let analysis_window_buffer = F::get_hann_window();
    let mix = if config.vocoder_mix.is_finite() {
        config.vocoder_mix.clamp(0.0, 1.0)
    } else {
        1.0
    };
    // Capture the original voice before the in-place FFT. Match the wet path's
    // analysis/synthesis windows so blending adds no extra delay or dry echo.
    let mut output_samples = core::array::from_fn(|i| {
        input_buffer[i] * analysis_window_buffer[i] * analysis_window_buffer[i] * (1.0 - mix)
    });
    if mix == 0.0 {
        return output_samples;
    }
    let mut full_spectrum = [microfft::Complex32 { re: 0.0, im: 0.0 }; N];

    // Apply windowing to both inputs
    for i in 0..N {
        input_buffer[i] *= analysis_window_buffer[i];
        carrier_buffer[i] *= analysis_window_buffer[i];
    }

    // Forward FFT on both signals
    let modulator_fft = F::forward_fft(input_buffer);
    let carrier_fft = F::forward_fft(carrier_buffer);
    // microfft packs Nyquist into DC.im. It is not a complex DC component.
    modulator_fft[0].im = 0.0;
    carrier_fft[0].im = 0.0;
    let mut magnitudes: [f32; HALF_N] = core::array::from_fn(|i| {
        sqrtf(modulator_fft[i].re * modulator_fft[i].re + modulator_fft[i].im * modulator_fft[i].im)
    });
    // Unvoiced detector: sibilants and plosive bursts put most of their energy
    // above ~3 kHz, sung vowels well under 10%. Fully unvoiced at >= 35%.
    let split = ((3000.0 * N as f32 / config.sample_rate) as usize).clamp(1, HALF_N - 1);
    let (mut total_power, mut high_power) = (0.0, 0.0);
    for (i, &m) in magnitudes.iter().enumerate().skip(1) {
        total_power += m * m;
        if i >= split {
            high_power += m * m;
        }
    }
    let unvoiced = if total_power > 0.0 {
        ((high_power / total_power - 0.10) * 4.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Two bounded moving averages remove the sung harmonic comb. Multiplying
    // the original carrier (rather than replacing its bin magnitudes) preserves
    // its excitation, per-note faders and exact zero when all carriers are muted.
    let mut first = [0.0; HALF_N];
    let mut envelope = [0.0; HALF_N];
    smooth_magnitudes::<HALF_N, 4>(&magnitudes, &mut first);
    smooth_magnitudes::<HALF_N, 4>(&first, &mut envelope);
    // The carrier's own smoothed envelope flattens its spectral tilt: a
    // triangle or chord otherwise has almost nothing above its fundamentals
    // for the vocal formants to shape. The correction is scale invariant, so
    // output stays linear in carrier level; the boost is capped at about +42 dB.
    for (slot, bin) in magnitudes.iter_mut().zip(carrier_fft.iter()) {
        *slot = sqrtf(bin.re * bin.re + bin.im * bin.im);
    }
    smooth_magnitudes::<HALF_N, 4>(&magnitudes, &mut first);
    let carrier_envelope = &mut magnitudes;
    smooth_magnitudes::<HALF_N, 4>(&first, carrier_envelope);
    let carrier_peak = carrier_envelope[1..].iter().fold(0.0f32, |a, &b| a.max(b));
    let carrier_floor = (carrier_peak * 0.008).max(f32::MIN_POSITIVE);
    let ratio = match settings.formant {
        1 => settings.formant_male_ratio,
        2 => settings.formant_female_ratio,
        _ => 1.0,
    };
    let ratio = if ratio.is_finite() {
        ratio.clamp(0.1, 4.0)
    } else {
        1.0
    };
    // A Hann-windowed sinusoid occupies ~N/2 summed magnitude. The smoother
    // spans 9 bins; this fixed calibration keeps gain linear in the carrier.
    let calibration = 18.0 / N as f32;
    // Restore high-frequency articulation even in mixed vowel/consonant
    // frames. Both paths follow carrier level, including an exact mute.
    for i in 1..HALF_N {
        let freq = i as f32 * config.sample_rate / N as f32;
        let blend = unvoiced.max(((freq - 2300.) / 1300.).clamp(0., 1.));
        let passthrough = blend * carrier_peak * calibration * 0.74;
        let magnitude = sample_envelope(&envelope, i as f32 / ratio);
        let gain = if magnitude > config.magnitude_threshold {
            magnitude * calibration * carrier_peak / carrier_envelope[i].max(carrier_floor)
        } else {
            0.0
        } * (1.0 - blend)
            / (1.0 + 0.00010 * freq);
        full_spectrum[i].re = carrier_fft[i].re * gain + modulator_fft[i].re * passthrough;
        full_spectrum[i].im = carrier_fft[i].im * gain + modulator_fft[i].im * passthrough;
        full_spectrum[N - i] = full_spectrum[i].conj();
    }

    // Inverse FFT
    let time_domain_result = F::inverse_fft(&mut full_spectrum);

    for i in 0..N {
        output_samples[i] += time_domain_result[i].re * analysis_window_buffer[i] * mix;
    }

    output_samples
}

/// Generic dry processing (pitch shifting with formant preservation but no correction)
#[inline(never)]
pub fn process_dry_generic<const N: usize, const HALF_N: usize, F>(
    unwrapped_buffer: &mut [f32; N],
    synth_buffer: Option<&mut [f32; N]>,
    last_input_phases: &mut [f32; N],
    last_output_phases: &mut [f32; N],
    config: &VocalEffectsConfig,
    settings: &MusicalSettings,
) -> [f32; N]
where
    F: FftOps<N, HALF_N>,
{
    let hop_size = (N as f32 * config.hop_ratio) as usize;
    let analysis_window_buffer = F::get_hann_window();
    let mut full_spectrum = [microfft::Complex32 { re: 0.0, im: 0.0 }; N];
    let mut analysis_magnitudes = [0.0; HALF_N];
    let mut analysis_frequencies = [0.0; HALF_N];
    let mut synthesis_magnitudes = [0.0; N];
    let mut synthesis_frequencies = [0.0; N];
    let mut envelope = [1.0f32; HALF_N];

    let formant = settings.formant;
    let note = settings.note;

    // Apply windowing
    for i in 0..N {
        unwrapped_buffer[i] *= analysis_window_buffer[i];
    }

    // Forward FFT
    let fft_result = F::forward_fft(unwrapped_buffer);

    // Dry mode has no pitch correction, so the octave ratio is the whole shift.
    let pitch_shift_ratio = settings.octave_ratio;

    // If no effects, just pass through
    if formant == 0 && (pitch_shift_ratio > 0.99 && pitch_shift_ratio < 1.01) {
        // Direct pass-through - just copy spectrum
        full_spectrum[..HALF_N].copy_from_slice(&fft_result[..HALF_N]);
        for i in 1..HALF_N {
            if N - i < full_spectrum.len() {
                full_spectrum[N - i] = fft_result[i].conj();
            }
        }
    } else {
        // Analysis phase
        frequency_analysis::perform_phase_vocoder_analysis::<N, HALF_N>(
            fft_result,
            last_input_phases,
            &mut analysis_magnitudes,
            &mut analysis_frequencies,
            hop_size,
        );

        // Extract formant envelope if needed
        if formant != 0 {
            extract_cepstral_envelope::<N, HALF_N, F>(&analysis_magnitudes, &mut envelope);
        }

        // Zero synthesis arrays
        synthesis_magnitudes.fill(0.0);
        synthesis_frequencies.fill(0.0);

        let formant_ratio = match formant {
            1 => settings.formant_male_ratio,
            2 => settings.formant_female_ratio,
            _ => 1.0,
        };

        // Pitch and formant shifting
        for i in 0..HALF_N {
            let residual = if formant != 0 {
                analysis_magnitudes[i] / envelope[i].max(1e-6)
            } else {
                analysis_magnitudes[i]
            };

            let new_bin = floorf(i as f32 * pitch_shift_ratio + 0.5) as usize;

            if new_bin < HALF_N {
                let shifted_envelope = if formant != 0 {
                    sample_envelope(&envelope, i as f32 / formant_ratio)
                } else {
                    1.0
                };

                let final_magnitude = residual * shifted_envelope;
                synthesis_magnitudes[new_bin] += final_magnitude;
                synthesis_frequencies[new_bin] = analysis_frequencies[i] * pitch_shift_ratio;
            }
        }

        // Synthesis phase reconstruction
        frequency_analysis::perform_phase_vocoder_synthesis::<N>(
            &mut synthesis_magnitudes,
            &mut synthesis_frequencies,
            last_output_phases,
            &mut full_spectrum,
            hop_size,
        );
    }

    // Inverse FFT
    let time_domain_result = F::inverse_fft(&mut full_spectrum);
    let mut output_samples = [0.0f32; N];

    let playing_note = note != 0;
    for i in 0..N {
        let vocals = time_domain_result[i].re;
        let synth = if let Some(ref synth_buf) = synth_buffer {
            synth_buf[i]
        } else {
            0.0
        };
        let mixed = if playing_note {
            vocals * 0.96 + synth * 0.04
        } else {
            vocals
        };
        output_samples[i] = mixed * analysis_window_buffer[i];
    }

    output_samples
}

/// Generic harmony generation based on notes provided
pub fn process_harmony_generic<const N: usize, const HALF_N: usize, F>(
    unwrapped_buffer: &mut [f32; N],
    last_input_phases: &mut [f32; N],
    last_output_phases: &mut [f32; N],
    config: &VocalEffectsConfig,
    settings: &MusicalSettings,
) -> [f32; N]
where
    F: FftOps<N, HALF_N>,
{
    let hop_size = (N as f32 * config.hop_ratio) as usize;

    let analysis_window_buffer = F::get_hann_window();
    let mut full_spectrum: [microfft::Complex32; N] = [microfft::Complex32 { re: 0.0, im: 0.0 }; N];
    let mut analysis_magnitudes = [0.0; HALF_N];
    let mut analysis_frequencies = [0.0; HALF_N];
    let mut synthesis_magnitudes = [0.0; N];
    let mut synthesis_frequencies = [0.0; N];

    // ── YIN pitch detection (must run before windowing modifies the buffer) ──
    // last_input_phases[HALF_N + 1] lies beyond the rfft output length
    // (HALF_N + 1 values at 0..=HALF_N) and is never touched by
    // perform_phase_vocoder_analysis.  We repurpose it as one f32 of persistent
    // state — the previous frame's detected frequency — for the octave-snap below.
    let prev_input_freq = last_input_phases[HALF_N + 1];
    let raw_input_freq = frequency_analysis::find_pitch_yin(unwrapped_buffer, config);

    // Octave-snap: YIN occasionally finds the half-period (2× the true
    // fundamental) on frames with a very prominent 2nd harmonic.  Guard against
    // this by folding back any jump of approximately one octave relative to the
    // previous stable estimate.
    let input_freq = if prev_input_freq > 0.0 && raw_input_freq > 0.0 {
        let ratio = raw_input_freq / prev_input_freq;
        if ratio > 1.65 && ratio < 2.5 {
            raw_input_freq * 0.5 // half-period error — fold down
        } else if ratio > 0.38 && ratio < 0.6 {
            raw_input_freq * 2.0 // double-period error — fold up
        } else {
            raw_input_freq
        }
    } else {
        raw_input_freq
    };
    last_input_phases[HALF_N + 1] = if input_freq > 0.0 {
        input_freq
    } else {
        prev_input_freq
    };

    // Apply windowing
    for i in 0..N {
        unwrapped_buffer[i] *= analysis_window_buffer[i];
    }

    // Forward FFT
    let fft_result = F::forward_fft(unwrapped_buffer);

    // Analysis phase
    frequency_analysis::perform_phase_vocoder_analysis::<N, HALF_N>(
        fft_result,
        last_input_phases,
        &mut analysis_magnitudes,
        &mut analysis_frequencies,
        hop_size,
    );

    // Zero synthesis arrays
    synthesis_magnitudes.fill(0.0);
    synthesis_frequencies.fill(0.0);

    let mut voices = 0;

    // Add original voice (maps every bin i → i, so frequencies are copied directly)
    for (s, &a) in synthesis_magnitudes[..HALF_N].iter_mut().zip(analysis_magnitudes.iter()) {
        *s += a;
    }
    synthesis_frequencies[..HALF_N].copy_from_slice(&analysis_frequencies[..HALF_N]);
    voices += 1;

    // Only add harmonies when the fundamental is detectable
    if input_freq > 0.001 {
        for &frequency in settings.midi_frequencies.iter() {
            if frequency == 0.0 {
                continue;
            }

            voices += 1;
            let shift_ratio = frequency / input_freq;

            for i in 0..HALF_N {
                if analysis_magnitudes[i] <= config.magnitude_threshold {
                    continue;
                }

                // Linearly interpolate energy across two adjacent bins to avoid comb-filter
                // holes that occur with nearest-neighbor rounding at high shift ratios.
                let new_bin_f = i as f32 * shift_ratio;
                let bin_lo = floorf(new_bin_f) as usize;
                let frac = new_bin_f - bin_lo as f32;

                if bin_lo < HALF_N {
                    let harmony_mag = analysis_magnitudes[i] * (1.0 - frac);
                    // Harmony owns the synthesis frequency only when it contributes
                    // more energy than the original voice at this bin, preventing
                    // harmony writes from corrupting the original's phase accumulation.
                    if harmony_mag > analysis_magnitudes[bin_lo] {
                        synthesis_frequencies[bin_lo] = analysis_frequencies[i] * shift_ratio;
                    }
                    synthesis_magnitudes[bin_lo] += harmony_mag;
                }

                let bin_hi = bin_lo + 1;
                if bin_hi < HALF_N {
                    let harmony_mag = analysis_magnitudes[i] * frac;
                    if harmony_mag > analysis_magnitudes[bin_hi] {
                        synthesis_frequencies[bin_hi] = analysis_frequencies[i] * shift_ratio;
                    }
                    synthesis_magnitudes[bin_hi] += harmony_mag;
                }
            }
        }
    }

    // Normalize by voice count to prevent clipping
    let normalization = 1.0 / voices as f32;
    for s in synthesis_magnitudes[..HALF_N].iter_mut() {
        *s *= normalization;
    }

    // Synthesis phase reconstruction
    frequency_analysis::perform_phase_vocoder_synthesis::<N>(
        &mut synthesis_magnitudes,
        &mut synthesis_frequencies,
        last_output_phases,
        &mut full_spectrum,
        hop_size,
    );

    let time_domain_result = F::inverse_fft(&mut full_spectrum);

    let mut output_samples = [0.0f32; N];

    for i in 0..N {
        let mut sample = time_domain_result[i].re;
        sample *= analysis_window_buffer[i];

        if sample.abs() > 0.95 {
            let sign = if sample >= 0.0 { 1.0 } else { -1.0 };
            let compressed = 0.95 - 0.05 * expf(-sample.abs());
            sample = sign * compressed;
        }

        output_samples[i] = sample;
    }

    output_samples
}

/// Harmony generation with formant preservation via a cached spectral envelope.
///
/// `cached_envelope` and `cached_inv_envelope` are RTIC local resources that
/// persist across hops.  The envelope is recomputed every ENVELOPE_UPDATE_PERIOD
/// hops (~85 ms at the 187 Hz hop rate) so the per-hop overhead is bounded to
/// the harmony-loop multiplies rather than a full envelope recompute each frame.
///
/// The hop counter is stashed in `last_input_phases[HALF_N + 2]`, which lies
/// beyond both the rfft output range (0..=HALF_N) and the YIN slot (HALF_N + 1).
pub fn process_harmony_generic_with_formant<const N: usize, const HALF_N: usize, F>(
    unwrapped_buffer: &mut [f32; N],
    last_input_phases: &mut [f32; N],
    last_output_phases: &mut [f32; N],
    cached_envelope: &mut [f32; HALF_N],
    cached_inv_envelope: &mut [f32; HALF_N],
    config: &VocalEffectsConfig,
    settings: &MusicalSettings,
) -> [f32; N]
where
    F: FftOps<N, HALF_N>,
{
    let hop_size = (N as f32 * config.hop_ratio) as usize;

    let analysis_window_buffer = F::get_hann_window();
    let mut full_spectrum: [microfft::Complex32; N] = [microfft::Complex32 { re: 0.0, im: 0.0 }; N];
    let mut analysis_magnitudes = [0.0; HALF_N];
    let mut analysis_frequencies = [0.0; HALF_N];
    let mut synthesis_magnitudes = [0.0; N];
    let mut synthesis_frequencies = [0.0; N];

    // YIN pitch detection — must run before windowing modifies the buffer.
    let prev_input_freq = last_input_phases[HALF_N + 1];
    let raw_input_freq = frequency_analysis::find_pitch_yin(unwrapped_buffer, config);

    let input_freq = if prev_input_freq > 0.0 && raw_input_freq > 0.0 {
        let ratio = raw_input_freq / prev_input_freq;
        if ratio > 1.65 && ratio < 2.5 {
            raw_input_freq * 0.5
        } else if ratio > 0.38 && ratio < 0.6 {
            raw_input_freq * 2.0
        } else {
            raw_input_freq
        }
    } else {
        raw_input_freq
    };
    last_input_phases[HALF_N + 1] = if input_freq > 0.0 {
        input_freq
    } else {
        prev_input_freq
    };

    for i in 0..N {
        unwrapped_buffer[i] *= analysis_window_buffer[i];
    }

    let fft_result = F::forward_fft(unwrapped_buffer);
    frequency_analysis::perform_phase_vocoder_analysis::<N, HALF_N>(
        fft_result,
        last_input_phases,
        &mut analysis_magnitudes,
        &mut analysis_frequencies,
        hop_size,
    );

    synthesis_magnitudes.fill(0.0);
    synthesis_frequencies.fill(0.0);

    // Refresh the cached envelope every ENVELOPE_UPDATE_PERIOD hops (~85 ms).
    // The counter lives at last_input_phases[HALF_N + 2] — unused by everything else.
    const ENVELOPE_UPDATE_PERIOD: u8 = 16;
    {
        let hop_count = last_input_phases[HALF_N + 2] as u8;
        last_input_phases[HALF_N + 2] = ((hop_count + 1) % ENVELOPE_UPDATE_PERIOD) as f32;

        if hop_count == 0 {
            const ENV_W: usize = 16;
            let init_hi = ENV_W.min(HALF_N - 1);
            let mut sum: f32 = analysis_magnitudes[..=init_hi].iter().copied().sum();
            let mut lo = 0usize;
            let mut hi = init_hi;
            #[allow(clippy::needless_range_loop)]
            for i in 0..HALF_N {
                cached_envelope[i] = sum / (hi - lo + 1) as f32;
                if hi + 1 < HALF_N {
                    hi += 1;
                    sum += analysis_magnitudes[hi];
                }
                if lo + ENV_W < i + 1 {
                    sum -= analysis_magnitudes[lo];
                    lo += 1;
                }
            }
            for i in 0..HALF_N {
                cached_inv_envelope[i] = 1.0 / cached_envelope[i].max(1e-6_f32);
            }
        }
    }

    let mut voices = 0;

    for (s, &a) in synthesis_magnitudes[..HALF_N].iter_mut().zip(analysis_magnitudes.iter()) {
        *s += a;
    }
    synthesis_frequencies[..HALF_N].copy_from_slice(&analysis_frequencies[..HALF_N]);
    voices += 1;

    if input_freq > 0.001 {
        for &frequency in settings.midi_frequencies.iter() {
            if frequency == 0.0 {
                continue;
            }

            voices += 1;
            let shift_ratio = frequency / input_freq;

            for i in 0..HALF_N {
                if analysis_magnitudes[i] <= config.magnitude_threshold {
                    continue;
                }

                // Source-filter decomposition: strip the formant at the source bin,
                // reapply it at the destination bin so vowel resonances stay fixed
                // while the harmonic skeleton shifts to the target pitch.
                let residual = analysis_magnitudes[i] * cached_inv_envelope[i];

                let new_bin_f = i as f32 * shift_ratio;
                let bin_lo = floorf(new_bin_f) as usize;
                let frac = new_bin_f - bin_lo as f32;

                if bin_lo < HALF_N {
                    let harmony_mag = residual * cached_envelope[bin_lo] * (1.0 - frac);
                    if harmony_mag > analysis_magnitudes[bin_lo] {
                        synthesis_frequencies[bin_lo] = analysis_frequencies[i] * shift_ratio;
                    }
                    synthesis_magnitudes[bin_lo] += harmony_mag;
                }

                let bin_hi = bin_lo + 1;
                if bin_hi < HALF_N {
                    let harmony_mag = residual * cached_envelope[bin_hi] * frac;
                    if harmony_mag > analysis_magnitudes[bin_hi] {
                        synthesis_frequencies[bin_hi] = analysis_frequencies[i] * shift_ratio;
                    }
                    synthesis_magnitudes[bin_hi] += harmony_mag;
                }
            }
        }
    }

    let normalization = 1.0 / voices as f32;
    for s in synthesis_magnitudes[..HALF_N].iter_mut() {
        *s *= normalization;
    }

    frequency_analysis::perform_phase_vocoder_synthesis::<N>(
        &mut synthesis_magnitudes,
        &mut synthesis_frequencies,
        last_output_phases,
        &mut full_spectrum,
        hop_size,
    );

    let time_domain_result = F::inverse_fft(&mut full_spectrum);
    let mut output_samples_f = [0.0f32; N];

    for i in 0..N {
        let mut sample = time_domain_result[i].re;
        sample *= analysis_window_buffer[i];
        if sample.abs() > 0.95 {
            let sign = if sample >= 0.0 { 1.0 } else { -1.0 };
            let compressed = 0.95 - 0.05 * expf(-sample.abs());
            sample = sign * compressed;
        }
        output_samples_f[i] = sample;
    }

    output_samples_f
}

#[cfg(test)]
mod tests {
    use crate::{MusicalSettings, ProcessingMode, VocalEffectsConfig, process_vocal_effects_512};

    fn sine_wave_512(freq_hz: f32, sample_rate: f32) -> [f32; 512] {
        let mut buf = [0.0f32; 512];
        for (i, s) in buf.iter_mut().enumerate() {
            *s = (2.0 * core::f32::consts::PI * freq_hz * i as f32 / sample_rate).sin() * 0.5;
        }
        buf
    }

    #[test]
    fn test_male_formant_ratio_affects_output() {
        let config = VocalEffectsConfig::default();

        let settings_default = MusicalSettings {
            formant: 1,
            formant_male_ratio: 0.5,
            mode: ProcessingMode::PitchControl,
            ..MusicalSettings::default()
        };
        let settings_custom = MusicalSettings {
            formant: 1,
            formant_male_ratio: 0.25,
            mode: ProcessingMode::PitchControl,
            ..MusicalSettings::default()
        };

        let mut input_a = sine_wave_512(220.0, 48000.0);
        let mut input_b = sine_wave_512(220.0, 48000.0);
        let mut phases_in_a = [0.0f32; 512];
        let mut phases_out_a = [0.0f32; 512];
        let mut phases_in_b = [0.0f32; 512];
        let mut phases_out_b = [0.0f32; 512];

        let out_a = process_vocal_effects_512(
            &mut input_a,
            None,
            &mut phases_in_a,
            &mut phases_out_a,
            1.0,
            &config,
            &settings_default,
        );
        let out_b = process_vocal_effects_512(
            &mut input_b,
            None,
            &mut phases_in_b,
            &mut phases_out_b,
            1.0,
            &config,
            &settings_custom,
        );

        let differs = out_a.iter().zip(out_b.iter()).any(|(a, b)| (a - b).abs() > 1e-6);
        assert!(differs, "different formant_male_ratio values must produce different output");
    }

    #[test]
    fn test_female_formant_ratio_affects_output() {
        let config = VocalEffectsConfig::default();

        let settings_default = MusicalSettings {
            formant: 2,
            formant_female_ratio: 2.0,
            mode: ProcessingMode::PitchControl,
            ..MusicalSettings::default()
        };
        let settings_custom = MusicalSettings {
            formant: 2,
            formant_female_ratio: 3.5,
            mode: ProcessingMode::PitchControl,
            ..MusicalSettings::default()
        };

        let mut input_a = sine_wave_512(220.0, 48000.0);
        let mut input_b = sine_wave_512(220.0, 48000.0);
        let mut phases_in_a = [0.0f32; 512];
        let mut phases_out_a = [0.0f32; 512];
        let mut phases_in_b = [0.0f32; 512];
        let mut phases_out_b = [0.0f32; 512];

        let out_a = process_vocal_effects_512(
            &mut input_a,
            None,
            &mut phases_in_a,
            &mut phases_out_a,
            1.0,
            &config,
            &settings_default,
        );
        let out_b = process_vocal_effects_512(
            &mut input_b,
            None,
            &mut phases_in_b,
            &mut phases_out_b,
            1.0,
            &config,
            &settings_custom,
        );

        let differs = out_a.iter().zip(out_b.iter()).any(|(a, b)| (a - b).abs() > 1e-6);
        assert!(differs, "different formant_female_ratio values must produce different output");
    }

    #[test]
    fn test_no_formant_ratio_has_no_effect() {
        let config = VocalEffectsConfig::default();

        let settings_a = MusicalSettings {
            formant: 0,
            formant_male_ratio: 0.1,
            formant_female_ratio: 5.0,
            mode: ProcessingMode::PitchControl,
            ..MusicalSettings::default()
        };
        let settings_b = MusicalSettings {
            formant: 0,
            formant_male_ratio: 0.9,
            formant_female_ratio: 0.5,
            mode: ProcessingMode::PitchControl,
            ..MusicalSettings::default()
        };

        let mut input_a = sine_wave_512(220.0, 48000.0);
        let mut input_b = sine_wave_512(220.0, 48000.0);
        let mut phases_in_a = [0.0f32; 512];
        let mut phases_out_a = [0.0f32; 512];
        let mut phases_in_b = [0.0f32; 512];
        let mut phases_out_b = [0.0f32; 512];

        let out_a = process_vocal_effects_512(
            &mut input_a,
            None,
            &mut phases_in_a,
            &mut phases_out_a,
            1.0,
            &config,
            &settings_a,
        );
        let out_b = process_vocal_effects_512(
            &mut input_b,
            None,
            &mut phases_in_b,
            &mut phases_out_b,
            1.0,
            &config,
            &settings_b,
        );

        let differs = out_a.iter().zip(out_b.iter()).any(|(a, b)| (a - b).abs() > 1e-6);
        assert!(!differs, "formant=0 should ignore ratio fields entirely");
    }
}
