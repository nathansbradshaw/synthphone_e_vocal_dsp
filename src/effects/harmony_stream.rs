//! Polyphonic harmonic resynthesis with one shared inverse FFT.
//!
//! Pool the singer's spectral power around the requested harmonics. Their
//! phases advance at MIDI pitch, independent of the detected source period.
//! A low background tone can therefore no longer multiply every pitch shift.
use crate::{
    MusicalSettings, VocalEffectsConfig,
    dsp::{Fft1024, FftOps, frequency_analysis, wrap_phase},
};
use core::f32::consts::TAU;
pub const HARMONY_VOICES: usize = 8;

// A quarter-wave table gives 256 samples per turn using 260 bytes of flash.
// Curvature-corrected interpolation has <5e-6 absolute error; its cost is
// bounded and small enough for independent voices at every FFT hop on M7.
const fn quarter_wave() -> [f32; 65] {
    let mut table = [0.0; 65];
    let mut i = 0;
    while i <= 64 {
        let x = i as f64 * core::f64::consts::FRAC_PI_2 / 64.0;
        let x2 = x * x;
        table[i] = (x
            * (1.0
                + x2 * (-1.0 / 6.0
                    + x2 * (1.0 / 120.0
                        + x2 * (-1.0 / 5040.0
                            + x2 * (1.0 / 362880.0
                                + x2 * (-1.0 / 39916800.0 + x2 / 6227020800.0)))))))
            as f32;
        i += 1;
    }
    table
}
static QUARTER: [f32; 65] = quarter_wave();

#[inline(never)]
fn table_sin(index: usize) -> f32 {
    let index = index & 255;
    let offset = index & 63;
    match index >> 6 {
        0 => QUARTER[offset],
        1 => QUARTER[64 - offset],
        2 => -QUARTER[offset],
        _ => -QUARTER[64 - offset],
    }
}

/// Input is the sum of two phases in [-pi,pi], hence in [-tau,tau].
#[inline(always)]
pub(super) fn sin_cos(phase: f32) -> (f32, f32) {
    let positive = if phase < 0.0 { phase + TAU } else { phase };
    let position = positive * (256.0 / TAU);
    let index = position as usize;
    let fraction = position - index as f32;
    let s = table_sin(index);
    let c = table_sin(index + 64);
    // Correct the leading chord-interpolation error using sin'' = -sin.
    let curvature = 1.0 + 0.000_301_196_4 * fraction * (1.0 - fraction);
    (
        (s + fraction * (table_sin(index + 1) - s)) * curvature,
        (c + fraction * (table_sin(index + 65) - c)) * curvature,
    )
}

pub struct HarmonyState {
    phases: [f32; HARMONY_VOICES],
    targets: [f32; HARMONY_VOICES],
    initialized: [bool; HARMONY_VOICES],
    active: bool,
    pitch_history: [f32; 2048],
}

impl Default for HarmonyState {
    fn default() -> Self {
        Self::new()
    }
}

impl HarmonyState {
    pub const fn new() -> Self {
        Self {
            phases: [0.0; HARMONY_VOICES],
            targets: [0.0; HARMONY_VOICES],
            initialized: [false; HARMONY_VOICES],
            active: false,
            pitch_history: [0.0; 2048],
        }
    }
    pub fn reset(&mut self) {
        if self.active {
            self.phases.fill(0.0);
            self.targets.fill(0.0);
            self.initialized.fill(false);
            self.active = false;
            self.pitch_history.fill(0.0);
        }
    }

    // Pitch Control reuses the input period history without retaining Harmony
    // voice assignments. `active` also marks that history as needing reset.
    pub(crate) fn clear_voices(&mut self) {
        self.phases.fill(0.0);
        self.targets.fill(0.0);
        self.initialized.fill(false);
    }

    pub(crate) fn track_pitch(&mut self, input: &[f32], config: &VocalEffectsConfig) -> f32 {
        let hop = (input.len() as f32 * config.hop_ratio) as usize;
        self.pitch_history.copy_within(hop.., 0);
        self.pitch_history[2048 - hop..].copy_from_slice(&input[input.len() - hop..]);
        self.active = true;
        frequency_analysis::find_pitch_harmony(&self.pitch_history, config)
    }

    fn assign(&mut self, frequencies: &[f32; 8]) -> ([usize; 8], [bool; 8], usize) {
        let mut wanted = [0.0; 8];
        let mut count = 0;
        for &f in frequencies {
            if f.is_finite() && f > 0.0 && !wanted[..count].contains(&f) {
                wanted[count] = f;
                count += 1;
            }
        }
        wanted[..count].sort_unstable_by(f32::total_cmp);
        let mut slots = [usize::MAX; 8];
        let mut used = [false; 8];

        // Keep held notes in their own phase bank when other notes change.
        for i in 0..count {
            if let Some(slot) = (0..8).find(|&s| !used[s] && self.targets[s] == wanted[i]) {
                slots[i] = slot;
                used[slot] = true;
            }
        }
        for i in 0..count {
            if slots[i] != usize::MAX {
                continue;
            }
            let slot = (0..8).find(|&s| !used[s]).unwrap();
            if self.targets[slot] == 0.0 {
                self.initialized[slot] = false;
            }
            self.targets[slot] = wanted[i];
            slots[i] = slot;
            used[slot] = true;
        }
        for (slot, &is_used) in used.iter().enumerate() {
            if !is_used {
                self.targets[slot] = 0.0;
                self.initialized[slot] = false;
            }
        }
        self.active = true;
        (slots, self.initialized.map(|ready| !ready), count)
    }
}

#[allow(clippy::too_many_arguments)]
// Keep harmony scratch out of the caller's stack frame in other effect modes.
#[inline(never)]
pub fn process(
    input: &mut [f32; 1024],
    input_phases: &mut [f32; 1024],
    envelope: &mut [f32; 512],
    inv_envelope: &mut [f32; 512],
    state: &mut HarmonyState,
    config: &VocalEffectsConfig,
    settings: &MusicalSettings,
) -> [f32; 1024] {
    process_with_fft::<1024, 512, Fft1024>(
        input,
        input_phases,
        envelope,
        inv_envelope,
        state,
        config,
        settings,
    )
}

/// The same harmonizer with a selectable analysis window. Callers must supply
/// overlap-add normalization for their chosen window/hop and retain all state.
/// The device entry point above continues to use 1024 samples.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn process_with_fft<const N: usize, const HALF: usize, F: FftOps<N, HALF>>(
    input: &mut [f32; N],
    _input_phases: &mut [f32; N],
    envelope: &mut [f32; HALF],
    _inv_envelope: &mut [f32; HALF],
    state: &mut HarmonyState,
    config: &VocalEffectsConfig,
    settings: &MusicalSettings,
) -> [f32; N] {
    let hop = (N as f32 * config.hop_ratio) as usize;
    let period_pitch = state.track_pitch(input, config);
    let window = F::get_hann_window();
    for (sample, &w) in input.iter_mut().zip(window) {
        *sample *= w;
    }
    let fft = F::forward_fft(input);
    let mut spectrum = [microfft::Complex32 { re: 0.0, im: 0.0 }; N];
    // The packed Nyquist coefficient is not DC. The public scratch
    // arguments remain compatible with the other streaming kernels.
    fft[0].im = 0.;
    envelope[0] = 0.;
    let bin_hz = config.sample_rate / N as f32;
    let mut peak = 1;
    let mut total = 0.0;
    let mut air = 0.;
    for i in 1..HALF {
        let p = fft[i].re * fft[i].re + fft[i].im * fft[i].im;
        total += p;
        if i as f32 * bin_hz > 3000. {
            air += p;
        }
        envelope[i] = p;
        if p > envelope[peak] {
            peak = i;
        }
    }
    // A slide can lose period correlation while retaining a clear spectral
    // peak. Do not synthesize pitched harmonics from hiss or breath.
    let peak_hz = peak as f32 * bin_hz;
    let voiced = total > 1e-9
        && envelope[peak] > total * 0.06
        && air < 0.24 * total
        && (period_pitch > 0. || (peak_hz > config.min_frequency && peak_hz < 1900.));
    // A single Hann lobe should transpose to one tone even across octaves.
    let single_tone =
        envelope[peak - 1] + envelope[peak] + envelope[(peak + 1).min(HALF - 1)] > total * 0.975;
    let (slots, initialize, count) = state.assign(&settings.midi_frequencies);
    let mut voice_gains = [0.0_f32; 8];
    for &slot in &slots[..count] {
        for i in 0..8 {
            let gain = settings.midi_gains[i];
            if settings.midi_frequencies[i] == state.targets[slot] && gain.is_finite() {
                voice_gains[slot] = voice_gains[slot].max(gain.clamp(0.0, 8.0));
            }
        }
    }
    let voice_count = if voiced { count } else { 0 };
    let lead = if config.harmony_lead_gain.is_finite() {
        config.harmony_lead_gain.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let normalization = 1.0 / (lead + voice_count as f32).max(1.0);
    let dry_gain = if !voiced && count > 0 {
        // Noise/consonants are shared once. Match the RMS scale of the averaged
        // independent voiced parts instead of jumping to unity at every dropout.
        let power = slots[..count]
            .iter()
            .map(|&slot| voice_gains[slot] * voice_gains[slot])
            .sum::<f32>();
        libm::sqrtf(lead * lead + power) / (lead + count as f32)
    } else {
        lead * normalization
    };
    for i in 0..HALF {
        spectrum[i].re = fft[i].re * dry_gain;
        spectrum[i].im = if i == 0 { 0.0 } else { fft[i].im * dry_gain };
    }

    if voiced {
        let mut breath_gain = 0.0;
        for &slot in &slots[..count] {
            let target = state.targets[slot];
            if initialize[slot] {
                state.phases[slot] = 0.;
            }
            state.phases[slot] =
                wrap_phase(state.phases[slot] + TAU * target * hop as f32 / config.sample_rate);
            state.initialized[slot] = true;
            let gain = voice_gains[slot] * normalization;
            if gain == 0.0 {
                continue;
            }
            // Preserve phase for a sustained unison with the original lead.
            if single_tone && (target - period_pitch).abs() < 0.002 * target {
                for i in 1..HALF {
                    spectrum[i] += fft[i] * gain;
                }
                continue;
            }
            breath_gain += gain;
            let step = target / bin_hz;
            let mut previous = 1;
            let mut carry = 0.;
            // Bound work even for sub-audio MIDI notes. Split each bin's
            // power between adjacent harmonics rather than switching bins
            // abruptly as a formant crosses a band edge.
            for h in 1..=96 {
                let pos = step * h as f32;
                let bin = pos as usize;
                if pos + 3.0 >= HALF as f32 || (pos * bin_hz > 3100. && h > 1) {
                    break;
                }

                let end = ((pos + step) as usize + 1).min(HALF);
                let mut power = carry;
                carry = 0.;
                for (i, &energy) in envelope.iter().enumerate().take(end).skip(previous) {
                    let f = ((i as f32 - pos) / step).max(0.);
                    power += energy * (1. - f);
                    carry += energy * f;
                }
                // Maintain the requested fundamental even when a vowel has
                // a weak first partial or the source is above the target.
                if single_tone {
                    power = total;
                } else if h == 1 {
                    power += 0.10 * total;
                }
                previous = end;
                // Hann power is 1.5 times the energy at the central bin.
                let amplitude =
                    libm::sqrtf(power.max(0.) * (2. / 3.)) * gain / (1.0 + pos * bin_hz * 0.00020);
                // A quadratic phase offset spreads high crests across a cycle.
                let phase = h as f32 * (state.phases[slot] + 0.28 * h as f32);
                let (s, c) = sin_cos(wrap_phase(phase));
                // Alternating signs centre the lobe in the Hann window.
                // Four taps interpolate between adjacent bin centres.
                let z = microfft::Complex32::new(c, s)
                    * amplitude
                    * if bin.is_multiple_of(2) { 1. } else { -1. };
                let f = pos - bin as f32;
                let g = 1. - f;
                let left = z * (0.5 * g * g);
                if bin == 0 {
                    // Reflect the negative-frequency tap of sub-bin bass notes.
                    spectrum[1] -= left.conj();
                } else {
                    spectrum[bin - 1] -= left;
                }
                spectrum[bin] += z * (1. - f * f * (1.5 - 0.5 * f));
                spectrum[bin + 1] -= z * (1. - g * g * (1.5 - 0.5 * g));
                spectrum[bin + 2] += z * (0.5 * f * f);
                if single_tone {
                    break;
                }
            }
        }
        // Keep consonants in their original band once per frame.
        for i in 1..HALF {
            let hz = i as f32 * bin_hz;
            let breath = ((hz - 2100.) / 1150.).clamp(0., 1.);
            spectrum[i] += fft[i] * (breath_gain * breath * 0.85);
        }
    }
    // IFFT is linear, so adding independently phased complex voices first
    // preserves their separate pitches without one IFFT per harmony voice.
    for bin in 1..HALF {
        spectrum[N - bin] = spectrum[bin].conj();
    }
    spectrum[0].im = 0.0;
    let time = F::inverse_fft(&mut spectrum);
    let mut output = [0.0; N];
    for i in 0..N {
        output[i] = time[i].re * window[i];
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interpolated_phases_stay_below_five_millionths_error() {
        for i in -16384..=16384 {
            let phase = i as f32 * TAU / 16384.0;
            let (s, c) = sin_cos(phase);
            assert!((s - libm::sinf(phase)).abs() < 5e-6, "sin({phase})");
            assert!((c - libm::cosf(phase)).abs() < 5e-6, "cos({phase})");
        }
    }
}
